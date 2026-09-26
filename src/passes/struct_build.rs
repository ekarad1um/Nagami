//! Struct build coalescing: a struct local declared empty and filled one member at a time
//! (`var t: T; t.pos = ...; t.scale = ...;`), completely built before any read, becomes one
//! constructor (`var t = T(..., ...);`).
//!
//! Value-safe because every stored value is materialised in an `Emit` before its `Store`, so the
//! constructor reads the same values at their original positions whatever side effects they
//! carry. The gates exclude the real hazards (a member value reading `t`, a read of `t` before
//! the build finishes, a pointer to `t` escaping, incomplete coverage), and they alone: a wrongly
//! admitted build is valid IR computing the wrong value, which validation cannot catch.

use crate::error::Error;
use crate::handle_set::HandleMap;
use crate::ir::visit::for_each_function_mut;
use crate::passes::expr_util::root_local_var;
use crate::pipeline::{Pass, PassContext};

/// Collapses member-wise struct builds into one constructor store.
pub struct StructBuildPass;

/// A `Load` rooting at `g` anywhere under `h`, as in `t.b = t.a + 1`. `memo` records both answers,
/// so one memo serves every query about `g`; unmemoised, shared sub-expressions make the walk
/// exponential.
fn expr_loads_local(
    h: naga::Handle<naga::Expression>,
    g: naga::Handle<naga::LocalVariable>,
    arena: &naga::Arena<naga::Expression>,
    memo: &mut HandleMap<naga::Expression, bool>,
) -> bool {
    if let Some(&known) = memo.get(h) {
        return known;
    }
    let mut found = match arena[h] {
        naga::Expression::Load { pointer } => root_local_var(pointer, arena) == Some(g),
        // A cooperative read goes through its pointer like a `Load`.
        naga::Expression::CooperativeLoad { ref data, .. } => {
            root_local_var(data.pointer, arena) == Some(g)
        }
        _ => false,
    };
    if !found {
        crate::ir::visit::visit_expression_children(&arena[h], |child| {
            if !found {
                found = expr_loads_local(child, g, arena, memo);
            }
        });
    }
    memo.insert(h, found);
    found
}

struct BuildPlan {
    local: naga::Handle<naga::LocalVariable>,
    /// The stored values in member order.
    components: Vec<naga::Handle<naga::Expression>>,
    /// A `LocalVariable(local)` pointer handle to reuse for the whole-store.
    ptr: naga::Handle<naga::Expression>,
    /// Top-level indices of the member stores to drop; the constructor lands at the highest.
    store_indices: Vec<usize>,
}

impl Pass for StructBuildPass {
    fn name(&self) -> &'static str {
        "struct-build"
    }

    fn run(&mut self, module: &mut naga::Module, _ctx: &PassContext<'_>) -> Result<bool, Error> {
        let mut changed = false;
        let types = &module.types;
        for_each_function_mut(&mut module.functions, &mut module.entry_points, &mut |f| {
            changed |= collapse_in_function(f, types);
        });
        Ok(changed)
    }
}

fn collapse_in_function(func: &mut naga::Function, types: &naga::UniqueArena<naga::Type>) -> bool {
    let candidates: Vec<(naga::Handle<naga::LocalVariable>, usize)> = func
        .local_variables
        .iter()
        .filter_map(|(h, lv)| {
            if lv.init.is_some() {
                return None;
            }
            match &types[lv.ty].inner {
                naga::TypeInner::Struct { members, .. } => Some((h, members.len())),
                _ => None,
            }
        })
        .collect();
    if candidates.is_empty() {
        return false;
    }

    let mut plans: Vec<BuildPlan> = Vec::new();
    // Both memos answer about one `g`: cleared per candidate, their capacity kept.
    let mut loads: HandleMap<naga::Expression, bool> = Default::default();
    let mut mentions: HandleMap<naga::Expression, bool> = Default::default();
    for (g, member_count) in candidates {
        loads.clear();
        mentions.clear();
        if let Some(plan) = plan_local(func, g, member_count, &mut loads, &mut mentions) {
            plans.push(plan);
        }
    }
    if plans.is_empty() {
        return false;
    }

    apply_plans(func, types, plans);
    true
}

/// A plan when `g` is built member by member in the top-level body and only read afterwards;
/// `None` on anything else: this is the whole safety surface.
fn plan_local(
    func: &naga::Function,
    g: naga::Handle<naga::LocalVariable>,
    member_count: usize,
    loads: &mut HandleMap<naga::Expression, bool>,
    mentions: &mut HandleMap<naga::Expression, bool>,
) -> Option<BuildPlan> {
    use naga::Statement as S;
    let arena = &func.expressions;

    // Per member: the index of its store and the value stored.
    let mut members: Vec<Option<(usize, naga::Handle<naga::Expression>)>> =
        vec![None; member_count];
    let mut ptr: Option<naga::Handle<naga::Expression>> = None;
    let mut last_store_idx: Option<usize> = None;
    let mut first_read_idx: Option<usize> = None;

    for (idx, stmt) in func.body.iter().enumerate() {
        if let S::Store { pointer, value } = stmt
            && let Some((local, spec)) =
                crate::passes::coalescing::resolve_local_and_element(*pointer, arena)
            && local == g
        {
            match spec {
                crate::passes::coalescing::ElementSpec::Index(i) => {
                    let slot = members.get_mut(i as usize)?;
                    if slot.is_some() || expr_loads_local(*value, g, arena, loads) {
                        return None;
                    }
                    *slot = Some((idx, *value));
                    last_store_idx = Some(idx);
                    if let naga::Expression::AccessIndex { base, .. } = arena[*pointer] {
                        ptr = Some(base);
                    }
                    continue;
                }
                _ => return None,
            }
        }
        if statement_escapes_local(stmt, g, arena) {
            return None;
        }
        if statement_value_reads_local(stmt, g, arena, loads) {
            first_read_idx = Some(first_read_idx.map_or(idx, |p| p.min(idx)));
        }
    }

    if members.iter().any(Option::is_none) {
        return None;
    }
    let last = last_store_idx?;
    if let Some(read) = first_read_idx
        && read <= last
    {
        return None;
    }

    // The positional reasoning covers only the top-level body, so any reference to `g` in a
    // nested block is unsafe; the one whole-tree walk, last so only survivors pay for it.
    let nested_ref = func.body.iter().any(|stmt| {
        crate::ir::visit::nested_blocks(stmt).any(|block| {
            crate::ir::visit::any_statement(block, &mut |s| {
                statement_references_local(s, g, arena, mentions)
            })
        })
    });
    if nested_ref {
        return None;
    }

    let mut components = Vec::with_capacity(member_count);
    let mut store_indices = Vec::with_capacity(member_count);
    for (sidx, val) in members.into_iter().flatten() {
        components.push(val);
        store_indices.push(sidx);
    }
    Some(BuildPlan {
        local: g,
        components,
        ptr: ptr?,
        store_indices,
    })
}

/// One rebuild of the body for every plan, since `store_indices` index the pre-mutation body.
/// Plans are independent: each targets a distinct local, so their index sets are disjoint, and
/// the gates guarantee no rewrite changes another plan's observed values.
fn apply_plans(
    func: &mut naga::Function,
    types: &naga::UniqueArena<naga::Type>,
    plans: Vec<BuildPlan>,
) {
    // Per top-level statement: drop it, and the `(compose, ptr)` store to put in its place.
    let mut drop = vec![false; func.body.len()];
    let mut splice: Vec<
        Option<(
            naga::Handle<naga::Expression>,
            naga::Handle<naga::Expression>,
        )>,
    > = vec![None; func.body.len()];
    for plan in plans {
        let struct_ty = func.local_variables[plan.local].ty;
        debug_assert!(matches!(
            types[struct_ty].inner,
            naga::TypeInner::Struct { .. }
        ));
        // Appended: it references only lower-handle member values, and naga permits a
        // high-handle `Emit` range before later lower-handle ones.
        let compose = func.expressions.append(
            naga::Expression::Compose {
                ty: struct_ty,
                components: plan.components,
            },
            naga::Span::UNDEFINED,
        );
        let insert_at = *plan.store_indices.iter().max().unwrap();
        for i in plan.store_indices {
            drop[i] = true;
        }
        splice[insert_at] = Some((compose, plan.ptr));
    }

    let mut idx = 0usize;
    crate::ir::rewrite::rewrite_statements(&mut func.body, &mut |stmt, span, out| {
        let here = idx;
        idx += 1;
        if drop[here] {
            // At the last member store every member value is already materialised.
            if let Some((compose, ptr)) = splice[here] {
                out.push(
                    naga::Statement::Emit(naga::Range::new_from_bounds(compose, compose)),
                    naga::Span::UNDEFINED,
                );
                out.push(
                    naga::Statement::Store {
                        pointer: ptr,
                        value: compose,
                    },
                    naga::Span::UNDEFINED,
                );
            }
            return;
        }
        out.push(stmt, span);
    });
}

/// Any reference at all: store target, load, operand, escape.
fn statement_references_local(
    stmt: &naga::Statement,
    local: naga::Handle<naga::LocalVariable>,
    arena: &naga::Arena<naga::Expression>,
    memo: &mut HandleMap<naga::Expression, bool>,
) -> bool {
    let mut found = false;
    let mut check = |h: naga::Handle<naga::Expression>| {
        if !found && expr_mentions_local(h, local, arena, memo) {
            found = true;
        }
    };
    crate::ir::visit::visit_statement_operands(stmt, true, &mut check);
    found
}

/// A `Load` rooting at `local`, the use that must follow the build. A bare pointer (a member
/// store's, emitted up front) is an address, not a read, or no build would ever look complete.
fn statement_value_reads_local(
    stmt: &naga::Statement,
    local: naga::Handle<naga::LocalVariable>,
    arena: &naga::Arena<naga::Expression>,
    memo: &mut HandleMap<naga::Expression, bool>,
) -> bool {
    let mut found = false;
    let mut check = |h: naga::Handle<naga::Expression>| {
        if !found && expr_loads_local(h, local, arena, memo) {
            found = true;
        }
    };
    crate::ir::visit::visit_statement_operands(stmt, true, &mut check);
    found
}

/// A pointer rooting at `local` the statement may write through (`Slot::WritePointer`): a callee
/// argument, an atomic, a cooperative store; member stores to `local` never reach here.
fn statement_escapes_local(
    stmt: &naga::Statement,
    local: naga::Handle<naga::LocalVariable>,
    arena: &naga::Arena<naga::Expression>,
) -> bool {
    let mut escapes = false;
    crate::ir::visit::visit_statement_write_pointers(stmt, &mut |p| {
        escapes |= root_local_var(p, arena) == Some(local);
    });
    escapes
}

/// `LocalVariable(local)` anywhere under `h`, memoised like [`expr_loads_local`].
fn expr_mentions_local(
    h: naga::Handle<naga::Expression>,
    local: naga::Handle<naga::LocalVariable>,
    arena: &naga::Arena<naga::Expression>,
    memo: &mut HandleMap<naga::Expression, bool>,
) -> bool {
    if let Some(&known) = memo.get(h) {
        return known;
    }
    let mut found = matches!(arena[h], naga::Expression::LocalVariable(l) if l == local);
    if !found {
        crate::ir::visit::visit_expression_children(&arena[h], |child| {
            if !found {
                found = expr_mentions_local(child, local, arena, memo);
            }
        });
    }
    memo.insert(h, found);
    found
}
