/*
 * Catch-arm hoisting: a PRE-pass for `--asyncify`.
 *
 * Asyncify cannot suspend from inside a wasm exception-handling `catch` arm — the
 * AsyncifyFlow walker skips catchBodies, because rewind cannot "fall into" a catch
 * handler (Binaryen #4470). KiCad hits this: error dialogs (Asyncify suspensions)
 * opened from C++ catch blocks. See docs/features/wasm-exceptions/05-asyncify-fork-design.md.
 *
 * This pass OUTLINES a C++ catch arm that contains a suspending call to ordinary
 * straight-line code AFTER the try, so stock `--asyncify` (run afterwards) instruments
 * it for free:
 *
 *   (try $L (do BODY) (catch $cpp HANDLER))
 * becomes
 *   (block $done
 *     (local.set $inCatch (i32.const 0))
 *     (try $L (do BODY)
 *          (catch $cpp (local.set $exn (pop i32))      ;; capture payload
 *                      (local.set $inCatch (i32.const 1))))
 *     (br_if $done (i32.eqz (local.get $inCatch)))      ;; no exception → skip handler
 *     HANDLER')                                          ;; hoisted, plain code
 *
 * HANDLER' = HANDLER with the payload `pop` replaced by `(local.get $exn)`, and any
 * `rethrow $L` (the personality no-match path) translated to `(throw $cpp (local.get $exn))`
 * (sound for the C++ tag: the i32 payload IS the exception identity).
 *
 * Scope (MVP — matches the suspend-in-catch sites the spike targets): a Try with exactly
 * one catch arm whose tag has a single i32 param (the C++ exception tag), no catch_all,
 * void result type, and a directly-reachable suspending import call in the arm. Anything
 * else is left untouched (Asyncify's asserts tripwire still guards genuine catch_all /
 * cleanup-pad suspends, which KiCad does not do).
 */

#include <cstdlib>
#include <iostream>
#include <string>

#include <pass.h>
#include <wasm-builder.h>
#include <wasm.h>

namespace wasm {

namespace {

static bool hoistDebug() {
  static bool on = getenv("HOIST_DEBUG") != nullptr;
  return on;
}

// True if a subtree directly calls an import that suspends under Asyncify
// (EM_ASYNC_JS `__asyncjs__*`, fibers, or JS-EH `invoke_*` trampolines).
struct SuspendCallFinder : public PostWalker<SuspendCallFinder> {
  Module* module = nullptr;
  bool found = false;
  void visitCall(Call* curr) {
    auto* target = module->getFunction(curr->target);
    if (!target->imported()) {
      return;
    }
    std::string base = target->base.toString();
    if (base.rfind("__asyncjs__", 0) == 0 || base == "emscripten_fiber_swap" ||
        base.rfind("invoke_", 0) == 0) {
      found = true;
    }
  }
};

// In a hoisted handler: THIS arm's payload `pop` → `local.get $exn`; `rethrow $L` (no-match
// path of the hoisted-from try) → `throw $cpp (local.get $exn)`. Pops belonging to NESTED
// catches inside the handler must be left alone (they are still valid catch contexts), so we
// skip any pop that has a Try ancestor within the arm.
struct ArmRewriter : public ExpressionStackWalker<ArmRewriter> {
  Module* module = nullptr;
  Index exnLocal = 0;
  Name tryName;
  Name cppTag;
  bool insideNestedTry() {
    for (auto* e : expressionStack) {
      if (e->is<Try>()) {
        return true;
      }
    }
    return false;
  }
  void visitPop(Pop* curr) {
    if (insideNestedTry()) {
      return; // belongs to a nested catch — not this arm's payload
    }
    replaceCurrent(Builder(*module).makeLocalGet(exnLocal, Type::i32));
  }
  void visitRethrow(Rethrow* curr) {
    if (curr->target == tryName) {
      Builder b(*module);
      replaceCurrent(
        b.makeThrow(cppTag, std::vector<Expression*>{b.makeLocalGet(exnLocal, Type::i32)}));
    }
  }
};

} // anonymous namespace

struct HoistCppCatches : public WalkerPass<PostWalker<HoistCppCatches>> {
  bool isFunctionParallel() override { return true; }

  std::unique_ptr<Pass> create() override {
    return std::make_unique<HoistCppCatches>();
  }

  int labelCounter = 0;

  void visitTry(Try* curr) {
    if (hoistDebug() && curr->isCatch()) {
      bool susp = false;
      for (Index i = 0; i < curr->catchBodies.size(); i++) {
        SuspendCallFinder f;
        f.module = getModule();
        f.walk(curr->catchBodies[i]);
        if (f.found) {
          susp = true;
          break;
        }
      }
      if (susp) {
        std::cerr << "[hoist] DIAG suspend-in-catch try=" << curr->name
                  << " type=" << curr->type.toString()
                  << " nTags=" << curr->catchTags.size()
                  << " catchAll=" << curr->hasCatchAll() << " fn="
                  << getFunction()->name.toString() << "\n";
      }
    }
    if (curr->isDelegate() || curr->catchTags.size() != 1 || curr->hasCatchAll()) {
      return;
    }
    // none (void) and unreachable (always throws/returns) need no result routing.
    // A concrete result type would require routing the body value through a temp local
    // (the design's "fiddly-but-tractable" case) — unhandled for now.
    if (curr->type != Type::none && curr->type != Type::unreachable) {
      if (hoistDebug()) {
        std::cerr << "[hoist] skip " << curr->name << ": concrete result type "
                  << curr->type.toString() << " (unhandled)\n";
      }
      return;
    }

    Name cppTag = curr->catchTags[0];
    if (getModule()->getTag(cppTag)->params() != Type::i32) {
      return;
    }

    Expression* arm = curr->catchBodies[0];

    // hoist-all by default: a transitive or virtual suspend in the arm (KiCad's real shape,
    // catch -> DisplayErrorMessage -> ShowModal [vtable call_indirect] -> startModal) cannot be
    // seen by direct-call detection. -O2 prunes the hoists that did not need it. Set
    // HOIST_ONLY_SUSPEND to restrict to arms with a directly-reachable suspending import.
    if (getenv("HOIST_ONLY_SUSPEND")) {
      SuspendCallFinder finder;
      finder.module = getModule();
      finder.walk(arm);
      if (!finder.found) {
        return;
      }
    }

    if (hoistDebug()) {
      std::cerr << "[hoist] hoisting catch arm of try " << curr->name << " in "
                << getFunction()->name << "\n";
    }

    Builder builder(*getModule());
    Index exnLocal = Builder::addVar(getFunction(), Type::i32);
    Index inCatchLocal = Builder::addVar(getFunction(), Type::i32);

    // Rewrite the arm into the hoisted handler (pop → exn; rethrow $L → throw).
    ArmRewriter rw;
    rw.module = getModule();
    rw.exnLocal = exnLocal;
    rw.tryName = curr->name;
    rw.cppTag = cppTag;
    rw.walk(arm);

    // Minimal catch arm: capture payload + set the flag (nothing suspendable left).
    Expression* newArm = builder.makeBlock(std::vector<Expression*>{
      builder.makeLocalSet(exnLocal, builder.makePop(Type::i32)),
      builder.makeLocalSet(inCatchLocal, builder.makeConst(Literal(int32_t(1))))});

    Try* newTry = builder.makeTry(curr->name,
                                  curr->body,
                                  std::vector<Name>{cppTag},
                                  std::vector<Expression*>{newArm},
                                  Type::none);

    Name doneLabel(std::string("__hoist_done_") + std::to_string(labelCounter++));
    Expression* block = builder.makeBlock(
      doneLabel,
      std::vector<Expression*>{
        builder.makeLocalSet(inCatchLocal, builder.makeConst(Literal(int32_t(0)))),
        newTry,
        builder.makeBreak(
          doneLabel, nullptr,
          builder.makeUnary(EqZInt32, builder.makeLocalGet(inCatchLocal, Type::i32))),
        arm},
      Type::none);

    replaceCurrent(block);
  }
};

Pass* createHoistCppCatchesPass() { return new HoistCppCatches(); }

} // namespace wasm
