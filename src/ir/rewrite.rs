//! Rewrites every pass would otherwise copy: the take-rewrite-push block rebuild, `Emit`-range
//! surgery around dropped handles, replacement maps and their application, parameter removal
//! and the emission-order arena rebuild.

use crate::handle_set::HandleMap;
use crate::ir::visit::{
    Scope, nested_blocks_mut, remap_block_handles, remap_statement_handles,
    try_map_expression_handles_in_place,
};
use crate::passes::expr_util::expression_needs_emit;

// MARK: Block rewriting

/// Rebuild `block`: `f` takes each `(statement, span)` and pushes what stands in its place onto
/// the block under construction (nothing drops it, several expand it). Nested blocks are `f`'s
/// to descend into; [`rewrite_block`] descends bottom-up.
pub(crate) fn rewrite_statements(
    block: &mut naga::Block,
    f: &mut dyn FnMut(naga::Statement, naga::Span, &mut naga::Block),
) {
    let original = std::mem::take(block);
    let mut rebuilt = naga::Block::with_capacity(original.len());
    for (statement, span) in original.span_into_iter() {
        f(statement, span, &mut rebuilt);
    }
    *block = rebuilt;
}

/// [`rewrite_statements`] over `block` and every nested block, bottom-up: `f` sees a statement
/// after its nested blocks were rewritten, so a match on an arm's shape reads the final one, and
/// gets the statement's own `Scope`.
pub(crate) fn rewrite_block(
    block: &mut naga::Block,
    scope: Scope,
    f: &mut dyn FnMut(naga::Statement, naga::Span, &mut naga::Block, Scope),
) {
    rewrite_statements(block, &mut |mut statement, span, out| {
        let inner = scope.inner(&statement);
        for nested in nested_blocks_mut(&mut statement) {
            rewrite_block(nested, inner, f);
        }
        f(statement, span, out, scope);
    });
}

// MARK: Emit-range surgery

/// Push `surviving` as `Emit` statements, one per contiguous run.
pub(crate) fn push_emit_runs(
    block: &mut naga::Block,
    surviving: &[naga::Handle<naga::Expression>],
    span: naga::Span,
) {
    let Some(&first) = surviving.first() else {
        return;
    };
    let mut start = first;
    let mut end = first;
    for &h in &surviving[1..] {
        if h.index() == end.index() + 1 {
            end = h;
        } else {
            block.push(
                naga::Statement::Emit(naga::Range::new_from_bounds(start, end)),
                span,
            );
            start = h;
            end = h;
        }
    }
    block.push(
        naga::Statement::Emit(naga::Range::new_from_bounds(start, end)),
        span,
    );
}

/// Drop every handle `removed` accepts from every `Emit` range in `block`, nested blocks
/// included, splitting ranges around the survivors and dropping emptied `Emit`s.
pub(crate) fn rebuild_emit_ranges_after_removal(
    block: &mut naga::Block,
    removed: &dyn Fn(naga::Handle<naga::Expression>) -> bool,
) {
    rewrite_block(block, Scope::default(), &mut |statement, span, out, _| {
        if let naga::Statement::Emit(range) = &statement {
            let surviving: Vec<_> = range.clone().filter(|&h| !removed(h)).collect();
            push_emit_runs(out, &surviving, span);
        } else {
            out.push(statement, span);
        }
    });
}

// MARK: Replacement maps

/// The expression that will stand where `handle` does once `map` is applied: the end of its
/// chain (`A -> B -> C` from a load forwarded to a forwarded load, or a splice whose argument was
/// an earlier splice's result), or `handle` itself when it is not a key. Every builder keeps its
/// map acyclic; as defence in depth the walk stops after `map.len()` hops, the longest acyclic
/// chain, debug-asserting instead of hanging. Never inlined: most call sites are closures that
/// would each carry the loop.
#[inline(never)]
pub(crate) fn follow(
    map: &HandleMap<naga::Expression, naga::Handle<naga::Expression>>,
    mut handle: naga::Handle<naga::Expression>,
) -> naga::Handle<naga::Expression> {
    let mut hops = map.len();
    while let Some(&next) = map.get(handle) {
        if hops == 0 {
            debug_assert!(
                false,
                "follow: cycle detected (chain exceeded {} hops); the pass \
                 produced a cyclic replacement map",
                map.len()
            );
            break;
        }
        handle = next;
        hops -= 1;
    }
    handle
}

/// Point every key of `replacements` at its [`follow`] target, so one single-level
/// [`try_map_expression_handles_in_place`] walk applies whole chains; a map applied unflattened
/// leaves dangling references.
pub(crate) fn flatten_replacement_chains(
    replacements: &mut HandleMap<naga::Expression, naga::Handle<naga::Expression>>,
) {
    let keys: Vec<_> = replacements.keys().copied().collect();
    for key in keys {
        let target = follow(replacements, key);
        replacements.insert(key, target);
    }
}

/// One replacement map applied to a whole function: every reference to a key, in the arena and
/// the statements, points at the end of its [`follow`] chain. The switches are what the
/// forwarding passes do differently.
pub(crate) struct Rewrite<'m> {
    pub(crate) map: &'m HandleMap<naga::Expression, naga::Handle<naga::Expression>>,
    /// Rewrite an arena use only where its target precedes it: naga forbids a forward reference,
    /// so a use whose target trails it keeps reading the original. Off where the targets precede
    /// anyway or an arena rebuild follows (a splice appends its values behind their users).
    pub(crate) backward_only: bool,
    /// Drop the keys' `Emit` slots and names; off where an arena rebuild drops them anyway or the
    /// dead-expression cleanup is left to a later sweep.
    pub(crate) retire_replaced: bool,
}

impl Rewrite<'_> {
    pub(crate) fn apply(&self, function: &mut naga::Function) {
        let map = self.map;
        for (user, expr) in function.expressions.iter_mut() {
            let _ = try_map_expression_handles_in_place(expr, &mut |h| {
                let target = follow(map, h);
                Some(if self.backward_only && target >= user {
                    h
                } else {
                    target
                })
            });
        }
        remap_block_handles(&mut function.body, &mut |h| follow(map, h));
        if self.retire_replaced {
            rebuild_emit_ranges_after_removal(&mut function.body, &|h| map.contains_key(h));
            function
                .named_expressions
                .retain(|h, _| !map.contains_key(h));
        }
    }
}

// MARK: Parameter removal

/// Drops `func`'s parameters at `removed` (ascending positions): each surviving read shifts
/// down past them, each removed one becomes what `replace` gives for its position and
/// declaration. Returns the replaced reads, in arena order.
pub(crate) fn remove_parameters(
    func: &mut naga::Function,
    removed: &[usize],
    mut replace: impl FnMut(usize, &naga::FunctionArgument) -> naga::Expression,
) -> Vec<naga::Handle<naga::Expression>> {
    let mut replaced = Vec::new();
    for (h, expr) in func.expressions.iter_mut() {
        if let naga::Expression::FunctionArgument(index) = expr {
            let old = *index as usize;
            if removed.contains(&old) {
                *expr = replace(old, &func.arguments[old]);
                replaced.push(h);
            } else {
                *index -= removed.iter().filter(|&&p| p < old).count() as u32;
            }
        }
    }
    for &p in removed.iter().rev() {
        func.arguments.remove(p);
    }
    replaced
}

// MARK: Arena rebuild

/// Rebuild `function.expressions` in emission order, each expression after its operands and
/// everything emitted before it: only what the body reaches survives, plus the named pins
/// (`crate::pins`) naga's compactor roots too, and the body, the locals' inits and the names are
/// remapped. Callers need the order as much as the collection: a synthesized expression appended
/// behind its consumers would make a later forward into one of them a forward reference.
pub fn rebuild_function_expressions(function: &mut naga::Function) {
    let old_expressions = std::mem::take(&mut function.expressions);
    let mut new_expressions = naga::Arena::new();
    let mut handle_map = HandleMap::default();

    // A declarative init (`var c = BG;`) sits in no `Emit`, so it is cloned first: after the
    // body it would trail every consumer of the local and a store-to-load forward of it would be
    // declined. An emitted init (`var x = OV * 3.0;`) is cloned at its own `Emit` by the body
    // walk; cloning it here would leave the init on an un-emitted duplicate naga rejects once a
    // forward hands it to a statement.
    let mut emitted_inits = Vec::new();
    for (lh, local) in function.local_variables.iter_mut() {
        if let Some(init) = &mut local.init {
            if expression_needs_emit(&old_expressions[*init]) {
                emitted_inits.push(lh);
            } else {
                *init = clone_expression_handle(
                    *init,
                    &old_expressions,
                    &mut new_expressions,
                    &mut handle_map,
                );
            }
        }
    }

    rebuild_block_expressions(
        &mut function.body,
        &old_expressions,
        &mut new_expressions,
        &mut handle_map,
    );

    for lh in emitted_inits {
        if let Some(init) = &mut function.local_variables[lh].init {
            *init = clone_expression_handle(
                *init,
                &old_expressions,
                &mut new_expressions,
                &mut handle_map,
            );
        }
    }

    let named = std::mem::take(&mut function.named_expressions);
    function.named_expressions = named
        .into_iter()
        .filter_map(|(h, name)| {
            // A pin has no consumer, so it goes after the body's expressions, in no `Emit`. Only
            // a pin's shape is rooted: any other dropped name (a spliced call's result) goes.
            if handle_map.get(h).is_none() && crate::pins::shape(&old_expressions, h).is_some() {
                clone_expression_handle(h, &old_expressions, &mut new_expressions, &mut handle_map);
            }
            handle_map.get(h).map(|&m| (m, name))
        })
        .collect();

    function.expressions = new_expressions;
}

/// [`rebuild_function_expressions`] for one block, through `handle_map`. A pre-seeded entry
/// substitutes for a declarative expression (how a spliced callee's parameter reads become the
/// caller's arguments); an emitted one must not be pre-seeded, being cloned once at its `Emit`.
pub(crate) fn rebuild_block_expressions(
    block: &mut naga::Block,
    old_expressions: &naga::Arena<naga::Expression>,
    new_expressions: &mut naga::Arena<naga::Expression>,
    handle_map: &mut HandleMap<naga::Expression, naga::Handle<naga::Expression>>,
) {
    rewrite_statements(block, &mut |mut statement, span, rebuilt| {
        // Cloning a child may append a non-emittable dependency between two
        // emitted handles, so the range is split around it.
        if let naga::Statement::Emit(ref range) = statement {
            let mut mapped_handles = Vec::new();
            for handle in range.clone() {
                // A clone from an earlier walk would leave this copy dead
                // and the map on the wrong one.
                debug_assert!(!handle_map.contains_key(handle));
                let mut expression = old_expressions[handle].clone();
                let _ = try_map_expression_handles_in_place(&mut expression, &mut |child| {
                    Some(clone_expression_handle(
                        child,
                        old_expressions,
                        new_expressions,
                        handle_map,
                    ))
                });
                let mapped = new_expressions.append(expression, old_expressions.get_span(handle));
                handle_map.insert(handle, mapped);
                mapped_handles.push(mapped);
            }

            push_emit_runs(rebuilt, &mapped_handles, span);
            return;
        }

        // A `break_if` is emitted inside `body` / `continuing`, so those are rebuilt first and its
        // clone memo-hits the emitted copy; the generic remap would append an un-emitted duplicate.
        if matches!(statement, naga::Statement::Loop { .. }) {
            if let naga::Statement::Loop {
                body,
                continuing,
                break_if,
            } = &mut statement
            {
                rebuild_block_expressions(body, old_expressions, new_expressions, handle_map);
                rebuild_block_expressions(continuing, old_expressions, new_expressions, handle_map);
                if let Some(handle) = break_if {
                    *handle = clone_expression_handle(
                        *handle,
                        old_expressions,
                        new_expressions,
                        handle_map,
                    );
                }
            }
            rebuilt.push(statement, span);
            return;
        }

        remap_statement_handles(&mut statement, &mut |h| {
            clone_expression_handle(h, old_expressions, new_expressions, handle_map)
        });

        debug_assert!(!matches!(statement, naga::Statement::Loop { .. }));
        for nested in nested_blocks_mut(&mut statement) {
            rebuild_block_expressions(nested, old_expressions, new_expressions, handle_map);
        }

        rebuilt.push(statement, span);
    });
}

/// Clone `handle`'s cone into `new_expressions`, memoised in `handle_map` so a shared sub-DAG
/// stays shared and a pre-seeded entry stands in for its expression.
pub(crate) fn clone_expression_handle(
    handle: naga::Handle<naga::Expression>,
    old_expressions: &naga::Arena<naga::Expression>,
    new_expressions: &mut naga::Arena<naga::Expression>,
    handle_map: &mut HandleMap<naga::Expression, naga::Handle<naga::Expression>>,
) -> naga::Handle<naga::Expression> {
    if let Some(mapped) = handle_map.get(handle).copied() {
        return mapped;
    }

    let mut expression = old_expressions[handle].clone();
    let _ = try_map_expression_handles_in_place(&mut expression, &mut |child| {
        Some(clone_expression_handle(
            child,
            old_expressions,
            new_expressions,
            handle_map,
        ))
    });

    let mapped = new_expressions.append(expression, old_expressions.get_span(handle));
    handle_map.insert(handle, mapped);
    mapped
}

// MARK: Tests

#[cfg(test)]
mod tests {
    use super::*;

    /// `n` expression handles, so replacement maps in tests use real keys.
    fn expr_handles(n: usize) -> Vec<naga::Handle<naga::Expression>> {
        let mut arena = naga::Arena::new();
        (0..n)
            .map(|i| {
                arena.append(
                    naga::Expression::Literal(naga::Literal::U32(i as u32)),
                    naga::Span::UNDEFINED,
                )
            })
            .collect()
    }

    /// `Loop { body: [Block [Break], Break], continuing: [Continue] }`,
    /// `Kill` after it: every shape of nesting the walks distinguish.
    fn nested_body() -> naga::Block {
        let inner = naga::Block::from_vec(vec![naga::Statement::Break]);
        let body =
            naga::Block::from_vec(vec![naga::Statement::Block(inner), naga::Statement::Break]);
        let continuing = naga::Block::from_vec(vec![naga::Statement::Continue]);
        naga::Block::from_vec(vec![
            naga::Statement::Loop {
                body,
                continuing,
                break_if: None,
            },
            naga::Statement::Kill,
        ])
    }

    #[test]
    fn rewrite_block_visits_bottom_up_with_the_statements_own_scope() {
        let mut block = nested_body();
        let mut seen = Vec::new();
        rewrite_block(
            &mut block,
            Scope::default(),
            &mut |stmt, span, out, scope| {
                seen.push((
                    match stmt {
                        naga::Statement::Block(_) => "block",
                        naga::Statement::Break => "break",
                        naga::Statement::Continue => "continue",
                        naga::Statement::Loop { .. } => "loop",
                        naga::Statement::Kill => "kill",
                        _ => "other",
                    },
                    scope.loop_depth,
                ));
                out.push(stmt, span);
            },
        );
        assert_eq!(
            seen,
            [
                ("break", 1),
                ("block", 1),
                ("break", 1),
                ("continue", 1),
                ("loop", 0),
                ("kill", 0)
            ]
        );
        assert_eq!(
            block.len(),
            2,
            "a rewrite that keeps everything changes nothing"
        );
    }

    #[test]
    fn rewrite_block_drops_and_expands_at_any_depth() {
        let mut block = nested_body();
        rewrite_block(
            &mut block,
            Scope::default(),
            &mut |stmt, span, out, _| match stmt {
                naga::Statement::Break => {}
                naga::Statement::Continue => {
                    out.push(naga::Statement::Kill, span);
                    out.push(naga::Statement::Kill, span);
                }
                other => out.push(other, span),
            },
        );
        let naga::Statement::Loop {
            body, continuing, ..
        } = &block[0]
        else {
            panic!("the loop survives");
        };
        assert_eq!(body.len(), 1, "the loop body keeps only the inner block");
        let naga::Statement::Block(inner) = &body[0] else {
            panic!("the inner block survives");
        };
        assert!(inner.is_empty(), "its break is dropped");
        assert_eq!(continuing.len(), 2, "one continue became two kills");
    }

    #[test]
    fn push_emit_runs_splits_on_a_gap_and_pushes_nothing_for_no_survivors() {
        let h = expr_handles(6);
        let mut block = naga::Block::new();
        push_emit_runs(&mut block, &[], naga::Span::UNDEFINED);
        assert!(block.is_empty());
        push_emit_runs(&mut block, &[h[0], h[1], h[3], h[5]], naga::Span::UNDEFINED);
        let runs: Vec<Vec<_>> = block
            .iter()
            .map(|s| match s {
                naga::Statement::Emit(r) => r.clone().collect(),
                _ => panic!("only emits"),
            })
            .collect();
        assert_eq!(runs, [vec![h[0], h[1]], vec![h[3]], vec![h[5]]]);
    }

    #[test]
    fn follow_reaches_the_chain_end_and_leaves_a_non_key_alone() {
        let h = expr_handles(5);
        let mut m = HandleMap::default();
        m.insert(h[0], h[1]);
        m.insert(h[1], h[2]);
        assert_eq!(follow(&m, h[0]), h[2]);
        assert_eq!(follow(&m, h[1]), h[2]);
        assert_eq!(follow(&m, h[2]), h[2]);
        assert_eq!(follow(&m, h[4]), h[4]);
    }

    #[test]
    fn flatten_replacement_chains_collapses_transitive_edges() {
        let h = expr_handles(7);
        let mut m = HandleMap::default();
        m.insert(h[1], h[2]);
        m.insert(h[2], h[3]);
        m.insert(h[3], h[4]);
        m.insert(h[5], h[6]);
        flatten_replacement_chains(&mut m);
        assert_eq!(m[h[1]], h[4]);
        assert_eq!(m[h[2]], h[4]);
        assert_eq!(m[h[3]], h[4]);
        assert_eq!(m[h[5]], h[6]);
    }

    #[test]
    fn flatten_replacement_chains_is_noop_on_direct_edges() {
        let h = expr_handles(4);
        let mut m = HandleMap::default();
        m.insert(h[0], h[2]);
        m.insert(h[1], h[3]);
        flatten_replacement_chains(&mut m);
        assert_eq!(m[h[0]], h[2]);
        assert_eq!(m[h[1]], h[3]);
    }

    /// A debug build asserts, a release build returns; `catch_unwind` accepts both.
    #[test]
    fn flatten_replacement_chains_terminates_on_cycles() {
        for cycle in [2usize, 3] {
            let h = expr_handles(cycle);
            let mut m = HandleMap::default();
            for i in 0..cycle {
                m.insert(h[i], h[(i + 1) % cycle]);
            }
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                flatten_replacement_chains(&mut m);
            }));
        }
    }

    /// `var t: f32; t = 2.0; let a = t; out[0] = a + 1.0;` with the load of `t` forwarded to the
    /// literal it stores.
    fn forwarding_fixture() -> (
        naga::Module,
        HandleMap<naga::Expression, naga::Handle<naga::Expression>>,
    ) {
        let src = r#"
@group(0) @binding(0) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(1) fn main() {
    var t: f32;
    t = 2.0;
    let a = t;
    out[0] = a + 1.0;
}
"#;
        let module = naga::front::wgsl::parse_str(src).expect("source should parse");
        let function = &module.entry_points[0].function;
        let load = function
            .expressions
            .iter()
            .find(|(_, e)| matches!(e, naga::Expression::Load { .. }))
            .map(|(h, _)| h)
            .expect("the load of t");
        let literal = function
            .expressions
            .iter()
            .find(
                |(_, e)| matches!(e, naga::Expression::Literal(naga::Literal::F32(v)) if *v == 2.0),
            )
            .map(|(h, _)| h)
            .expect("the stored literal");
        let mut map = HandleMap::default();
        map.insert(load, literal);
        (module, map)
    }

    fn function_of(module: &naga::Module) -> &naga::Function {
        &module.entry_points[0].function
    }

    #[test]
    fn rewrite_points_every_use_at_the_target_and_can_retire_the_key() {
        let (mut module, map) = forwarding_fixture();
        let (load, literal) = map.iter().next().map(|(h, &t)| (*h, t)).unwrap();
        Rewrite {
            map: &map,
            backward_only: true,
            retire_replaced: false,
        }
        .apply(&mut module.entry_points[0].function);
        let function = function_of(&module);
        let uses_literal = function
            .expressions
            .iter()
            .any(|(_, e)| matches!(e, naga::Expression::Binary { left, .. } if *left == literal));
        assert!(uses_literal, "the sum reads the literal, not the load");
        assert!(
            function.named_expressions.contains_key(&load),
            "without retirement the load keeps its name"
        );
        let emitted = function
            .body
            .iter()
            .any(|s| matches!(s, naga::Statement::Emit(r) if r.clone().any(|h| h == load)));
        assert!(emitted, "and its Emit slot");

        let (mut module, map) = forwarding_fixture();
        Rewrite {
            map: &map,
            backward_only: true,
            retire_replaced: true,
        }
        .apply(&mut module.entry_points[0].function);
        let function = function_of(&module);
        assert!(!function.named_expressions.contains_key(&load));
        let emitted = function
            .body
            .iter()
            .any(|s| matches!(s, naga::Statement::Emit(r) if r.clone().any(|h| h == load)));
        assert!(!emitted, "retirement drops the load out of its Emit");
    }

    #[test]
    fn backward_only_leaves_a_use_that_precedes_its_target() {
        let (mut module, _) = forwarding_fixture();
        let function = &mut module.entry_points[0].function;
        // Forward the literal `1.0` (an operand of the sum) to a handle
        // appended AFTER the sum: illegal as a forward reference.
        let one = function
            .expressions
            .iter()
            .find(
                |(_, e)| matches!(e, naga::Expression::Literal(naga::Literal::F32(v)) if *v == 1.0),
            )
            .map(|(h, _)| h)
            .expect("the literal 1.0");
        let late = function.expressions.append(
            naga::Expression::Literal(naga::Literal::F32(3.0)),
            naga::Span::UNDEFINED,
        );
        let mut map = HandleMap::default();
        map.insert(one, late);
        Rewrite {
            map: &map,
            backward_only: true,
            retire_replaced: false,
        }
        .apply(function);
        let still_one = function
            .expressions
            .iter()
            .any(|(_, e)| matches!(e, naga::Expression::Binary { right, .. } if *right == one));
        assert!(still_one, "the sum keeps reading `1.0`");
        Rewrite {
            map: &map,
            backward_only: false,
            retire_replaced: false,
        }
        .apply(function);
        let now_late = function
            .expressions
            .iter()
            .any(|(_, e)| matches!(e, naga::Expression::Binary { right, .. } if *right == late));
        assert!(now_late, "unguarded, the forward reference is written");
    }

    #[test]
    fn rebuild_keeps_one_copy_of_an_emitted_initializer() {
        let src = r#"
const BG: f32 = 2.0;
override OV: f32 = 3.0;
@group(0) @binding(0) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(1) fn main() {
    var x = OV * 3.0;
    var c = BG;
    out[0] = x + c;
}
"#;
        let mut module = naga::front::wgsl::parse_str(src).expect("source should parse");
        rebuild_function_expressions(&mut module.entry_points[0].function);
        let function = &module.entry_points[0].function;
        let products = function
            .expressions
            .iter()
            .filter(|(_, e)| {
                matches!(
                    e,
                    naga::Expression::Binary {
                        op: naga::BinaryOperator::Multiply,
                        ..
                    }
                )
            })
            .count();
        assert_eq!(products, 1, "an emitted init is cloned once");
        let init_of = |name: &str| {
            function
                .local_variables
                .iter()
                .find(|(_, l)| l.name.as_deref() == Some(name))
                .and_then(|(_, l)| l.init)
                .expect("local keeps its init")
        };
        let x_init = init_of("x");
        let emitted = function.body.iter().any(
            |s| matches!(s, naga::Statement::Emit(range) if range.clone().any(|h| h == x_init)),
        );
        assert!(emitted, "the init is the copy an `Emit` covers");
        let first_load = function
            .expressions
            .iter()
            .find(|(_, e)| matches!(e, naga::Expression::Load { .. }))
            .map(|(h, _)| h)
            .expect("the body loads its locals");
        assert!(
            init_of("c").index() < first_load.index(),
            "a declarative init precedes the loads"
        );
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("module stays valid after the rebuild");
    }
}
