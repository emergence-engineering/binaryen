/*
 * Catch-arm hoisting: a PRE-pass for `--asyncify`.
 *
 * Asyncify cannot suspend from inside a wasm exception-handling `catch` arm — the AsyncifyFlow
 * walker skips catchBodies, because rewind cannot "fall into" a catch handler (Binaryen #4470).
 * KiCad hits this: error dialogs (Asyncify suspensions) opened from C++ catch blocks. See
 * docs/features/wasm-exceptions/05-asyncify-fork-design.md and 07-spike-results-and-opinion.md.
 *
 * This pass OUTLINES C++ catch handlers to ordinary straight-line code after the try, so stock
 * `--asyncify` (run afterwards) instruments them for free. It works per ESCAPE TARGET: a try that
 * is not itself inside another try's catch body (i.e. it sits in instrumentable code). For each
 * escape target it hoists every cpp-tag catch arm in its catch region — the target's own arms AND
 * arms of tries NESTED inside its catch bodies — past the target. The latter is what handles the
 * common shape where the try body has a local with a destructor: LLVM nests the C++ catch inside
 * the cleanup `catch_all` (`catch_all { ~g; try { rethrow } catch $cpp { ... } }`).
 *
 *   becomes, for an escape target $T with cpp arms collected as 1..N:
 *
 *   (block $done
 *     (local.set $flag (i32.const 0))
 *     (block $esc $T)    ;; each cpp arm rewritten to capture the payload, set the flag, and br:
 *                        ;;   (local.set $exn_i (pop)) (local.set $flag i) (br $esc)
 *     (br_if $done (i32.eqz (local.get $flag)))   ;; no exception → skip handlers
 *     HANDLER1' ...)     ;; one bare handler, or per-arm br_if-skip guards for >1 arm
 *
 * A caught arm br's out of $esc (past $T) and falls through to its handler. The br is essential for
 * the catch_all case: there the cpp catch is nested inside the cleanup catch_all, whose body has
 * trailing code (e.g. (unreachable)) that assumed the original handler diverged — completing into
 * it would trap, so we branch straight past the whole try. The handler is reached by FALL-THROUGH
 * after $esc (never inside an `if`, whose body Asyncify skips on rewind), so stock Asyncify rewinds
 * it. Each HANDLERi' has the payload `pop` replaced by `(local.get $exn_i)` and any `rethrow` of
 * its owning try replaced by `(throw $cpp (local.get $exn_i))`.
 *
 * Deferral: a cpp catch is hoisted on its OWN try unless it sits in an ancestor's cleanup
 * `catch_all` (the destructor case above), where it is instead deferred to and hoisted past that
 * ancestor escape target. Deferring a cpp catch in a REGULAR catch body would drop it (nothing
 * would then hoist it) — that was a bug; deferral is gated to catch_all cleanup pads only.
 *
 * Scope: cpp tag = a tag with a single i32 param. Escape targets with a concrete result type are
 * skipped (LLVM keeps catch values in locals, so void/unreachable covers the C++ cases). hoist-all
 * by default; HOIST_ONLY_SUSPEND restricts to arms with a directly-reachable suspending import.
 */

#include <cstdlib>
#include <iostream>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <ir/utils.h>
#include <pass.h>
#include <shared-constants.h>
#include <wasm-builder.h>
#include <wasm.h>

namespace wasm {

namespace {

static bool hoistDebug() {
  static bool on = getenv("HOIST_DEBUG") != nullptr;
  return on;
}

// The C++ exception tag: a tag whose payload is a single i32 (the exception pointer).
static bool isCppTag(Module* module, Name tag) {
  return module->getTag(tag)->params() == Type::i32;
}

// True if a subtree directly calls an import that suspends under Asyncify.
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

// Collects (owningTry, armIndex) for every cpp-tag catch arm reachable in the walked subtree.
struct CppArmCollector : public PostWalker<CppArmCollector> {
  Module* module = nullptr;
  std::vector<std::pair<Try*, Index>> sites;
  void visitTry(Try* curr) {
    for (Index i = 0; i < curr->catchTags.size(); i++) {
      if (isCppTag(module, curr->catchTags[i])) {
        sites.push_back({curr, i});
      }
    }
  }
};

// In a hoisted handler: THIS arm's payload pop -> local.get $exn (pops belonging to nested
// catches are left alone); rethrow of the arm's owning try -> throw $cpp (local.get $exn).
struct ArmRewriter : public ExpressionStackWalker<ArmRewriter> {
  Module* module = nullptr;
  Index exnLocal = 0;
  Name owningTry;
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
      return;
    }
    replaceCurrent(Builder(*module).makeLocalGet(exnLocal, Type::i32));
  }
  void visitRethrow(Rethrow* curr) {
    if (curr->target == owningTry) {
      Builder b(*module);
      replaceCurrent(
        b.makeThrow(cppTag, std::vector<Expression*>{b.makeLocalGet(exnLocal, Type::i32)}));
    }
  }
};

// Is a specific Try expression contained in a subtree?
struct TryFinder : public PostWalker<TryFinder> {
  Try* target = nullptr;
  bool found = false;
  void visitTry(Try* curr) {
    if (curr == target) {
      found = true;
    }
  }
};

static bool tryWithin(Try* needle, Expression* haystack) {
  TryFinder f;
  f.target = needle;
  Expression* e = haystack;
  f.walk(e);
  return f.found;
}

// Collects the names of every labeled scope (block/loop/try) defined in a subtree.
struct LabelCollector : public PostWalker<LabelCollector> {
  std::set<Name> labels;
  void visitBlock(Block* curr) {
    if (curr->name.is()) {
      labels.insert(curr->name);
    }
  }
  void visitLoop(Loop* curr) {
    if (curr->name.is()) {
      labels.insert(curr->name);
    }
  }
  void visitTry(Try* curr) {
    if (curr->name.is()) {
      labels.insert(curr->name);
    }
  }
};

// Retargets edges orphaned when a cpp catch arm is hoisted out of its escape target — those whose
// label is in `orphans` (labels in the escape target's subtree but not internal to the arm):
//  - br / br_if / br_table to such a label (a block sitting BETWEEN the escape target and the arm,
//    an LLVM cleanup-pad exit, e.g. the case-6 shape's $block6 the matched arm br's to when "done")
//    -> `dest` ($done): the exit meant "catch region handled, complete the try", which after
//    hoisting is exactly exiting the new $done block.
//  - a (try (do …) (delegate $L)) whose $L is orphaned (an LLVM __cxa_end_catch cleanup whose
//    delegate targeted an enclosing try now hoisted away) -> DELEGATE_CALLER_TARGET. A delegate can
//    only target a try or the caller (NOT a block, so not $done); re-throwing the cleanup exception
//    to the caller is the C++ "throw during cleanup -> std::terminate" path, never taken in normal
//    flow. (DuplicateSymbol shape — "all delegate targets must be valid".)
struct OrphanRetargeter : public PostWalker<OrphanRetargeter> {
  const std::set<Name>* orphans = nullptr;
  Name dest;
  void visitBreak(Break* curr) {
    if (orphans->count(curr->name)) {
      curr->name = dest;
    }
  }
  void visitSwitch(Switch* curr) {
    for (auto& t : curr->targets) {
      if (orphans->count(t)) {
        t = dest;
      }
    }
    if (orphans->count(curr->default_)) {
      curr->default_ = dest;
    }
  }
  void visitTry(Try* curr) {
    if (curr->isDelegate() && orphans->count(curr->delegateTarget)) {
      curr->delegateTarget = DELEGATE_CALLER_TARGET;
    }
  }
};

} // anonymous namespace

struct HoistCppCatches : public WalkerPass<ExpressionStackWalker<HoistCppCatches>> {
  bool isFunctionParallel() override { return true; }

  std::unique_ptr<Pass> create() override {
    return std::make_unique<HoistCppCatches>();
  }

  int labelCounter = 0;
  bool changed = false;

  // Reusing/mutating Try nodes in place leaves their cached `type` stale (e.g. an arm that
  // returned made the try `unreachable`, but the rewritten arm completes, making it `none`).
  // Asyncify keys off types, so re-finalize the whole function bottom-up after transforming.
  void doWalkFunction(Function* func) {
    changed = false;
    WalkerPass<ExpressionStackWalker<HoistCppCatches>>::doWalkFunction(func);
    if (changed) {
      ReFinalize().walkFunctionInModule(func, getModule());
    }
  }

  // Is the current expression reached through an ancestor try's catch body? Such tries are
  // hoisted past their escape-target ancestor, not on their own.
  // Defer to an ancestor escape target ONLY when curr sits in that ancestor's cleanup catch_all
  // (the case-6 shape: LLVM nests the C++ catch inside the catch_all of a try whose body holds a
  // destructible local). A cpp catch in a REGULAR catch body is hoisted on its own try — deferring
  // those was the bug: nothing then hoisted them, so their suspends were dropped and rewind trapped.
  bool insideAncestorCatch() {
    for (Index i = 0; i + 1 < expressionStack.size(); i++) {
      auto* anc = expressionStack[i]->dynCast<Try>();
      if (!anc || !anc->hasCatchAll()) {
        continue;
      }
      if (anc->catchBodies.back() == expressionStack[i + 1]) {
        return true; // curr is inside the ancestor's catch_all cleanup pad
      }
    }
    return false;
  }

  void visitTry(Try* curr) {
    if (curr->isDelegate() || insideAncestorCatch()) {
      return;
    }
    // A concrete-result-typed escape target is handled by routing the body/handler value through a
    // $result local (below). LLVM usually keeps C++ catch values in locals (→ void/unreachable
    // try), but an optimized try can yield a value directly. Only a non-defaultable result type
    // (which cannot be a plain local) is skipped.
    bool valueTyped = curr->type != Type::none && curr->type != Type::unreachable;
    if (valueTyped && !curr->type.isDefaultable()) {
      if (hoistDebug()) {
        std::cerr << "[hoist] skip escape-target " << curr->name
                  << ": non-defaultable result type " << curr->type.toString() << "\n";
      }
      return;
    }

    // Collect cpp-catch arms in curr's CATCH region: curr's own arms + arms of nested tries.
    std::vector<std::pair<Try*, Index>> sites;
    for (Index i = 0; i < curr->catchTags.size(); i++) {
      if (isCppTag(getModule(), curr->catchTags[i])) {
        sites.push_back({curr, i});
      }
    }
    for (auto* cb : curr->catchBodies) {
      CppArmCollector collector;
      collector.module = getModule();
      Expression* e = cb;
      collector.walk(e);
      for (auto& s : collector.sites) {
        sites.push_back(s);
      }
    }
    if (sites.empty()) {
      return;
    }

    // Keep only the OUTERMOST cpp arms; a cpp arm nested inside another collected arm is carried
    // along when that arm is hoisted, so it must not be processed separately.
    {
      std::vector<std::pair<Try*, Index>> outer;
      for (auto& s : sites) {
        bool nested = false;
        for (auto& o : sites) {
          if (o.first == s.first && o.second == s.second) {
            continue;
          }
          if (tryWithin(s.first, o.first->catchBodies[o.second])) {
            nested = true;
            break;
          }
        }
        if (!nested) {
          outer.push_back(s);
        }
      }
      sites.swap(outer);
    }

    if (getenv("HOIST_ONLY_SUSPEND")) {
      bool any = false;
      for (auto& [owner, idx] : sites) {
        SuspendCallFinder finder;
        finder.module = getModule();
        finder.walk(owner->catchBodies[idx]);
        if (finder.found) {
          any = true;
          break;
        }
      }
      if (!any) {
        return;
      }
    }

    if (hoistDebug()) {
      std::cerr << "[hoist] escape-target try=" << curr->name << " sites=" << sites.size()
                << " type=" << curr->type.toString()
                << " fn=" << getFunction()->name.toString() << "\n";
    }

    Builder builder(*getModule());
    Type blockType = valueTyped ? curr->type : Type::none;
    Index flag = Builder::addVar(getFunction(), Type::i32);
    Index resultLocal = valueTyped ? Builder::addVar(getFunction(), curr->type) : Index(0);
    Name doneLabel(std::string("__hoist_done_") + std::to_string(labelCounter++));
    Name escLabel(std::string("__hoist_esc_") + std::to_string(labelCounter++));

    // Labels defined anywhere in the escape target's subtree. A branch a hoisted arm makes to one of
    // these (but not to a label internal to the arm itself) lands BETWEEN the escape target and the
    // arm — e.g. the case-6 cleanup-pad block $block6 the matched arm br's to. After hoisting that is
    // out of scope, so retarget it to $done (its meaning: "catch handled, complete the try").
    LabelCollector escScope;
    Expression* escScopeRoot = curr;
    escScope.walk(escScopeRoot);

    std::vector<Expression*> dispatch;
    // The void single-arm case uses a bare trailing handler. A value-typed target always routes
    // every handler's value into $result through per-arm br_if-skip blocks (the value must flow to
    // the block result), so it never uses the bare form.
    bool bareSingle = sites.size() == 1 && !valueTyped;
    int n = 0;
    for (auto& [owner, idx] : sites) {
      ++n;
      Index exnLocal = Builder::addVar(getFunction(), Type::i32);
      Name cppTag = owner->catchTags[idx];
      Expression* handler = owner->catchBodies[idx];

      ArmRewriter rw;
      rw.module = getModule();
      rw.exnLocal = exnLocal;
      rw.owningTry = owner->name;
      rw.cppTag = cppTag;
      rw.walk(handler);

      // Retarget branches that escape the arm to a label in the escape target's subtree (orphaned by
      // hoisting) -> $done. Labels internal to the arm move with it and stay valid, so they are
      // excluded; labels enclosing the escape target are not in escScope, so they are left intact.
      LabelCollector armScope;
      armScope.walk(handler);
      std::set<Name> orphans;
      for (auto& l : escScope.labels) {
        if (!armScope.labels.count(l)) {
          orphans.insert(l);
        }
      }
      if (!orphans.empty()) {
        OrphanRetargeter retarget;
        retarget.orphans = &orphans;
        retarget.dest = doneLabel;
        retarget.walk(handler);
      }

      // For a value-typed target the handler's value is what the whole expression yields, so route
      // it through $result.
      Expression* h = valueTyped ? builder.makeLocalSet(resultLocal, handler) : handler;

      // The handler must be reachable by FALL-THROUGH for Asyncify's rewind to fast-forward into
      // it. A bare handler (void single arm) or a `br_if`-skip guard works — but NOT an
      // `if (flag==n) …`, because Asyncify wraps the `if` in `if (state==Normal)` and skips its
      // body on rewind, so the suspend inside it is never re-entered.
      if (bareSingle) {
        dispatch.push_back(h);
      } else {
        Name skip(std::string("__hoist_skip_") + std::to_string(labelCounter++));
        dispatch.push_back(builder.makeBlock(
          skip,
          std::vector<Expression*>{
            builder.makeBreak(skip, nullptr,
                              builder.makeBinary(NeInt32,
                                                 builder.makeLocalGet(flag, Type::i32),
                                                 builder.makeConst(Literal(int32_t(n))))),
            h},
          Type::none));
      }

      // The arm captures the payload, sets the flag, and br's out of the escape target (the
      // block $esc below). The branch is essential for the catch_all case: there the cpp catch is
      // nested inside the cleanup catch_all, whose body has trailing code (e.g. (unreachable),
      // emitted because the original handler diverged). Completing into that traps, so we branch
      // straight past the whole try to the dispatch. For the simple case it is equivalent to
      // falling through (nothing follows the catch), and the handler stays fall-through-reachable
      // after block $esc, so Asyncify still rewinds it.
      owner->catchBodies[idx] = builder.makeBlock(std::vector<Expression*>{
        builder.makeLocalSet(exnLocal, builder.makePop(Type::i32)),
        builder.makeLocalSet(flag, builder.makeConst(Literal(int32_t(n)))),
        builder.makeBreak(escLabel)});
    }

    // block $done { $flag = 0; (block $esc <escape target>); skip handlers if no exception; ... }
    std::vector<Expression*> stmts;
    stmts.push_back(builder.makeLocalSet(flag, builder.makeConst(Literal(int32_t(0)))));
    // Build a FRESH Try (like the per-try pass) rather than reusing curr: a reused node carries
    // stale cached state, and per-try (which makeTry's a fresh node) is the form proven to work.
    std::vector<Name> escTags(curr->catchTags.begin(), curr->catchTags.end());
    std::vector<Expression*> escBodies(curr->catchBodies.begin(), curr->catchBodies.end());
    Expression* escTry = builder.makeTry(curr->name, curr->body, escTags, escBodies, blockType);
    // Wrap in block $esc: a caught arm br's here to land just before the dispatch, past any trailing
    // catch_all code. The normal (no-exception) path falls through the same way. For a value-typed
    // target the no-exception body value is captured into $result here; a caught arm br's out
    // (skipping this set) and the dispatch writes $result instead.
    Expression* escContent =
      valueTyped ? (Expression*)builder.makeLocalSet(resultLocal, escTry) : escTry;
    stmts.push_back(builder.makeBlock(escLabel, std::vector<Expression*>{escContent}, Type::none));
    if (!valueTyped) {
      // void: no exception (flag == 0) → skip all handlers.
      stmts.push_back(builder.makeBreak(
        doneLabel, nullptr,
        builder.makeUnary(EqZInt32, builder.makeLocalGet(flag, Type::i32))));
    }
    for (auto* d : dispatch) {
      stmts.push_back(d);
    }
    if (valueTyped) {
      // The routed value is the block's result; each per-arm skip-block self-guards on $flag, so no
      // global skip is needed (with no exception every guard skips and $result keeps the body value).
      stmts.push_back(builder.makeLocalGet(resultLocal, curr->type));
    }

    changed = true;
    replaceCurrent(builder.makeBlock(doneLabel, stmts, blockType));
  }
};

Pass* createHoistCppCatchesPass() { return new HoistCppCatches(); }

} // namespace wasm
