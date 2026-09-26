//! Which single-use call results inline at their use instead of binding a `let`.

use crate::analysis::{ExprClass, FnEffects, PointerRoot, resolve_pointer_root};
use crate::handle_set::{HandleMap, HandleSet};
use crate::ir::visit::visit_expression_children;
use crate::passes::expr_util::{RefCount, root_local_var, short_circuit_rhs};

/// A single-use pure call result still eligible to inline at a later use.
struct PendingCall {
    result: naga::Handle<naga::Expression>,
    /// The outermost expression carrying the call: `result` until an `Emit` wraps it
    /// (`f() + 1`), then the wrapper, the clearing rules guarding the call all along.
    carrier: naga::Handle<naga::Expression>,
    /// The locals its arguments read: a `Store` to one drops the call.
    reads_locals: HandleSet<naga::LocalVariable>,
}

/// Every local whose value evaluating the argument `expr` reads, so a `Store` to it drops the
/// pending call: a `Load` rooted at one, and a pointer rooted at one (`&d`, `&d.f`), which the
/// callee reads through at call time.  A `CallResult` operand adds its call's recorded reads
/// (`call_reads`): relocating this call re-evaluates the inner call's text too.
fn collect_loaded_locals(
    expr: naga::Handle<naga::Expression>,
    expressions: &naga::Arena<naga::Expression>,
    call_reads: &CallReads,
    out: &mut HandleSet<naga::LocalVariable>,
    visited: &mut HandleSet<naga::Expression>,
) {
    if !visited.insert(expr) {
        return;
    }
    if let Some(inner) = call_reads.get(expr) {
        out.extend(inner.iter().copied());
    }
    match &expressions[expr] {
        naga::Expression::Load { pointer } => {
            if let Some(local) = root_local_var(*pointer, expressions) {
                out.insert(local);
            }
        }
        naga::Expression::LocalVariable(_)
        | naga::Expression::Access { .. }
        | naga::Expression::AccessIndex { .. } => {
            if let Some(local) = root_local_var(expr, expressions) {
                out.insert(local);
            }
        }
        _ => {}
    }
    visit_expression_children(&expressions[expr], |child| {
        collect_loaded_locals(child, expressions, call_reads, out, visited)
    });
}

/// The argument locals of every pure call made pending so far, by `CallResult`.  Never pruned: a
/// bound call's entry only over-approximates a later read set, which drops a pending call
/// sooner, the safe direction.
type CallReads = HandleMap<naga::Expression, HandleSet<naga::LocalVariable>>;

/// `Call` results that inline at their single use (`ref_count == 1`) instead of binding: a pure
/// call whose consumer is reached without crossing an interfering statement (any but an `Emit`, a
/// `return`, a pure single-use call, or a `Store` to a local its arguments do not read), or an
/// impure call whose consuming statement makes no other memory access, operand order being
/// invisible here.
pub(super) fn find_inlineable_calls(
    block: &naga::Block,
    ref_counts: &[RefCount],
    expressions: &naga::Arena<naga::Expression>,
    fn_effects: &[FnEffects],
) -> HandleSet<naga::Expression> {
    // Function-wide: an inner call's text re-evaluates wherever the outer call consuming it lands.
    let mut call_reads = CallReads::default();
    find_inlineable_calls_in_block(block, ref_counts, expressions, fn_effects, &mut call_reads)
}

fn find_inlineable_calls_in_block(
    block: &naga::Block,
    ref_counts: &[RefCount],
    expressions: &naga::Arena<naga::Expression>,
    fn_effects: &[FnEffects],
    call_reads: &mut CallReads,
) -> HandleSet<naga::Expression> {
    let mut result = HandleSet::default();
    let mut pending: Vec<PendingCall> = Vec::new();
    // An impure call result awaiting its consumer: `Emit`s between only build the consuming
    // expression, and the first non-`Emit` decides (`impure_call_inlines_safely`).
    let mut last_impure: Option<naga::Handle<naga::Expression>> = None;

    for stmt in block.iter() {
        if let Some(h) = last_impure {
            let survives_emit = if let naga::Statement::Emit(range) = stmt {
                // Only an `Emit` reading no memory: a materialised `Load` (`let x = W;` of a
                // global the call writes) would hoist above the write, and a wrapper spelled at
                // every use (`shared_pointer_chain`) would run the call once per use.
                let mut memo = Default::default();
                range.clone().all(|root| {
                    let mut found = false;
                    expr_is_memory_free(root, h, expressions, &mut found, &mut memo)
                        && !(found && shared_pointer_chain(root, ref_counts, expressions))
                })
            } else {
                false
            };
            if survives_emit {
                // Still assembling the consumer; keep `h`.
            } else if matches!(stmt, naga::Statement::Emit(_)) {
                // A memory-reading `Emit`: the call stays bound at its own statement.
                last_impure = None;
            } else {
                last_impure = None;
                if impure_call_inlines_safely(stmt, h, expressions) {
                    result.insert(h);
                }
            }
        }

        // Consumption before the clearing rules: a statement cannot drop a call it uses.
        if !pending.is_empty() {
            consume_pending_for_statement(stmt, expressions, ref_counts, &mut pending, &mut result);
        }

        match stmt {
            naga::Statement::Call {
                result: Some(h),
                function,
                arguments,
                ..
            } if ref_counts[h.index()] == 1 => {
                if fn_effects[function.index()].inline_pure() {
                    // No reordering barrier: earlier pending calls survive it (those its
                    // arguments consumed are in `result` already).
                    let mut reads_locals = Default::default();
                    let mut visited = Default::default();
                    for &arg in arguments {
                        collect_loaded_locals(
                            arg,
                            expressions,
                            call_reads,
                            &mut reads_locals,
                            &mut visited,
                        );
                    }
                    call_reads.insert(*h, reads_locals.clone());
                    pending.push(PendingCall {
                        result: *h,
                        carrier: *h,
                        reads_locals,
                    });
                } else {
                    // An earlier pending call inlined past this write would reorder against it
                    // (those its arguments consumed are in `result` already).
                    pending.clear();
                    last_impure = Some(*h);
                }
            }
            naga::Statement::Emit(_) | naga::Statement::Return { .. } => {
                // No effect: pending calls survive.
            }
            naga::Statement::Store { pointer, .. } => {
                // A local store stales only the calls reading that local; any callee may read
                // what a non-local store wrote.
                if let Some(stored) = root_local_var(*pointer, expressions) {
                    pending.retain(|p| !p.reads_locals.contains(stored));
                } else {
                    pending.clear();
                }
            }
            // Any other statement may have effects; nested blocks start with nothing pending.
            _ => {
                pending.clear();
                for nested in crate::ir::visit::nested_blocks(stmt) {
                    result.extend(find_inlineable_calls_in_block(
                        nested,
                        ref_counts,
                        expressions,
                        fn_effects,
                        call_reads,
                    ));
                }
            }
        }
    }

    // A call still pending has its consumer outside the block (a loop's `continuing` or
    // `break if`, a `Block`'s parent), past statements this walk never saw: it stays bound.
    result
}

/// Whether the impure single-use `call_result` inlines into `stmt`, the first non-`Emit` after
/// it: exactly when everything else `stmt` evaluates is memory-free, so the call is its only
/// memory access besides the terminal store and no operand order can observe a reorder.
fn impure_call_inlines_safely(
    stmt: &naga::Statement,
    call_result: naga::Handle<naga::Expression>,
    expressions: &naga::Arena<naga::Expression>,
) -> bool {
    use naga::Statement as S;
    let mut found = false;
    let mut memo = Default::default();
    let mut memfree =
        |root| expr_is_memory_free(root, call_result, expressions, &mut found, &mut memo);
    let all_memfree = match stmt {
        // Both evaluated, not short-circuited: `found` must see whichever side holds the call.
        S::Store { pointer, value } => {
            let p = memfree(*pointer);
            let v = memfree(*value);
            p && v
        }
        S::Return { value: Some(v) } => memfree(*v),
        // The arms are later statements, free to access memory.
        S::If { condition, .. } => memfree(*condition),
        S::Switch { selector, .. } => memfree(*selector),
        _ => return false,
    };
    found && all_memfree
}

/// Whether evaluating `root` reads no memory and has no effect, `call_result` being a
/// transparent hole that sets `*found`; conservative, only [`ExprClass::MEMORY_FREE_NODE`] nodes
/// qualifying.  A call under a short-circuit right operand fails too: its write would be skipped
/// on the lanes that never reach it.  Memoised per node as (memory-free, holds the call).
fn expr_is_memory_free(
    root: naga::Handle<naga::Expression>,
    call_result: naga::Handle<naga::Expression>,
    expressions: &naga::Arena<naga::Expression>,
    found: &mut bool,
    memo: &mut HandleMap<naga::Expression, (bool, bool)>,
) -> bool {
    if root == call_result {
        // Reached on a unique path (`ref_count == 1`), so never memoised.
        *found = true;
        return true;
    }
    if let Some(&(memory_free, holds_call)) = memo.get(root) {
        *found |= holds_call;
        return memory_free;
    }
    let mut holds_call = false;
    // A leaf has no children, so the walk below is its `true`.
    let memory_free = ExprClass::node(&expressions[root]).any(ExprClass::MEMORY_FREE_NODE) && {
        let conditional = short_circuit_rhs(&expressions[root]);
        let mut ok = true;
        visit_expression_children(&expressions[root], |child| {
            let mut under_child = false;
            if !expr_is_memory_free(child, call_result, expressions, &mut under_child, memo) {
                ok = false;
            }
            if under_child {
                holds_call = true;
                if Some(child) == conditional {
                    ok = false;
                }
            }
        });
        ok
    };
    *found |= holds_call;
    memo.insert(root, (memory_free, holds_call));
    memory_free
}

/// A multi-use `Access` / `AccessIndex` chain rooted at a variable or parameter: the emitter
/// never binds a pointer, so it spells the chain at every use (`let p = &a[f()]; *p = 1; x = *p;`
/// renders `a[f()]` twice) and a call inside must stay bound.  A by-value parameter's chain (its
/// type is out of reach here) is declined too, which only loses bytes.
fn shared_pointer_chain(
    h: naga::Handle<naga::Expression>,
    ref_counts: &[RefCount],
    expressions: &naga::Arena<naga::Expression>,
) -> bool {
    ref_counts[h.index()] > 1
        && matches!(
            expressions[h],
            naga::Expression::Access { .. } | naga::Expression::AccessIndex { .. }
        )
        && !matches!(resolve_pointer_root(h, expressions), PointerRoot::Other)
}

/// A non-`Emit` statement is a use: every pending call whose carrier it references moves into
/// `result`.  An `Emit` only wraps a carrier, which advances to the wrapper, still guarded.
fn consume_pending_for_statement(
    stmt: &naga::Statement,
    expressions: &naga::Arena<naga::Expression>,
    ref_counts: &[RefCount],
    pending: &mut Vec<PendingCall>,
    result: &mut HandleSet<naga::Expression>,
) {
    // Drains every pending call sharing the carrier: sibling calls (`if a()==b()`) merge onto one.
    let check = |h: naga::Handle<naga::Expression>,
                 pending: &mut Vec<PendingCall>,
                 result: &mut HandleSet<naga::Expression>| {
        while let Some(pos) = pending.iter().position(|p| p.carrier == h) {
            result.insert(pending.swap_remove(pos).result);
        }
    };

    match stmt {
        naga::Statement::Emit(range) => {
            // Range order is topological, so the carrier bubbles up to the outermost wrapper.
            for h in range.clone() {
                // A wrapper evaluating the carrier conditionally cannot take it: the call would
                // run on fewer lanes, and even a pure callee's derivative or sample under
                // non-uniform control flow is a Dawn error.
                if let Some(rhs) = short_circuit_rhs(&expressions[h]) {
                    pending.retain(|p| p.carrier != rhs);
                }
                let shared = shared_pointer_chain(h, ref_counts, expressions);
                visit_expression_children(&expressions[h], |child| {
                    if shared {
                        pending.retain(|p| p.carrier != child);
                    } else {
                        for p in pending.iter_mut() {
                            if p.carrier == child {
                                p.carrier = h;
                            }
                        }
                    }
                });
            }
        }
        // Not a use: a `break_if` re-evaluates each iteration and the `Store` guard cannot see
        // the loop's writes, so a pending call clears at the `Loop` arm and binds before it.
        naga::Statement::Loop { .. } => {}
        other => crate::ir::visit::visit_statement_operands(other, false, &mut |h| {
            check(h, pending, result)
        }),
    }
}
