//! IR-level optimization passes assembled by [`build_ir_passes`].
//!
//! Every pass reads the canonical form (`normalize`), which the driver restores behind any
//! change that may leave it, so a dead local is gone before the inliner (whose multi-site
//! template refuses bodies with locals) meets its body.
//!
//! # Interaction matrix
//!
//! The driver sweeps the ring to a fixed point, so a missed opportunity costs a sweep, not the
//! optimization; the orders that matter:
//!
//! * `dead_branch` -> `inlining`: a guard chain of pure early returns merged into one `select`
//!   return makes a multi-return single-call body spliceable in the same sweep.
//! * `const_fold` <-> `dead_branch`: folds expose constant branches, pruning shrinks bodies
//!   toward the inlinable `[Emit*, Return]` shape; the pair repeats after `load_dedup`, whose
//!   inlined bodies and forwarded values surface fresh constants.
//! * `inlining` -> `load_dedup`: forwarding must see the materialised call bodies, or it
//!   forwards across a boundary the inliner is about to erase.
//! * `struct_build` -> `coalescing` / `rename`: member-wise struct builds collapse to one
//!   constructor store first.
//! * `dead_param` late: a parameter's uses must dissolve first, and it rewrites caller arity.
//! * `emit_merge` late: re-merged `Emit` ranges restore the generator's single-use inlining
//!   that range-splitting passes fragmented.
//! * `rename` last: its output is the identifier surface everything downstream reads.

use std::collections::HashSet;

use crate::config::{Config, Profile};
use crate::pipeline::{Pass, PassContext};

pub mod coalescing;
pub mod compact;
pub mod const_fold;
pub mod const_hoist;
pub mod dead_branch;
pub mod dead_local;
pub mod dead_param;
pub mod emit_merge;
pub mod expr_util;
pub mod inlining;
pub mod load_dedup;
pub mod rename;
pub mod scoped_map;
pub mod specialize_ptr_params;
pub mod struct_build;

/// The ring the driver sweeps to a fixed point for `config.profile`, without coalescing
/// ([`build_late_passes`]).
pub fn build_ir_passes(config: &Config) -> Vec<Box<dyn Pass>> {
    ring(config, false)
}

/// The second fixed point: the ring again with coalescing, empty for `Baseline`. A reused slot
/// is a store forwarding cannot cross, so coalescing packs only locals whose lifetimes
/// forwarding has finished shaping; the ring around it settles what the packing changed.
pub fn build_late_passes(config: &Config) -> Vec<Box<dyn Pass>> {
    match config.profile {
        Profile::Baseline => Vec::new(),
        Profile::Aggressive | Profile::Max => ring(config, true),
    }
}

fn ring(config: &Config, with_coalescing: bool) -> Vec<Box<dyn Pass>> {
    let rename = Box::new(rename::RenamePass::new(
        config.preserve_symbols.clone(),
        config.mangle(),
    )) as Box<dyn Pass>;

    match config.profile {
        Profile::Baseline => {
            // Keeps the IR recognisable for debugging: no inlining or load dedup.
            vec![
                Box::new(const_fold::ConstFoldPass) as Box<dyn Pass>,
                Box::new(dead_branch::DeadBranchPass),
                Box::new(dead_param::DeadParamPass),
                Box::new(emit_merge::EmitMergePass),
                rename,
            ]
        }
        Profile::Aggressive | Profile::Max => {
            let (default_nodes, default_sites) = match config.profile {
                Profile::Max => (
                    inlining::MAX_PROFILE_MAX_INLINE_NODE_COUNT,
                    inlining::MAX_PROFILE_MAX_INLINE_CALL_SITES,
                ),
                _ => (
                    inlining::DEFAULT_MAX_INLINE_NODE_COUNT,
                    inlining::DEFAULT_MAX_INLINE_CALL_SITES,
                ),
            };
            let inline_pass: Box<dyn Pass> = Box::new(inlining::InliningPass::new(
                config.max_inline_node_count.unwrap_or(default_nodes),
                config.max_inline_call_sites.unwrap_or(default_sites),
            ));

            let mut passes: Vec<Box<dyn Pass>> = vec![
                Box::new(const_fold::ConstFoldPass) as Box<dyn Pass>,
                Box::new(dead_branch::DeadBranchPass),
                inline_pass,
                Box::new(load_dedup::LoadDedupPass),
                Box::new(const_fold::ConstFoldPass),
                Box::new(dead_branch::DeadBranchPass),
                Box::new(struct_build::StructBuildPass),
            ];
            if with_coalescing {
                passes.push(Box::new(coalescing::CoalescingPass));
            }
            passes.extend([
                Box::new(dead_param::DeadParamPass) as Box<dyn Pass>,
                Box::new(emit_merge::EmitMergePass),
                rename,
            ]);
            passes
        }
    }
}

/// The passes run once after the fixed point, only under `Max` with mangling: `const_hoist`
/// prices each hoist by rendering the converged module under the short names only mangling
/// gives, and a `rename` by the text (`RenamePass::by_render`) names the hoisted constant
/// before emission, as a re-minification would (idempotence).
pub fn build_tail_passes(config: &Config) -> Vec<Box<dyn Pass>> {
    if config.profile == Profile::Max && config.mangle() {
        vec![
            Box::new(const_hoist::ConstHoistPass) as Box<dyn Pass>,
            Box::new(rename::RenamePass::by_render(
                config.preserve_symbols.clone(),
                config.mangle(),
            )),
        ]
    } else {
        Vec::new()
    }
}

/// Restore the canonical form: nothing the entry points cannot reach in any arena, and no local
/// without an expression naming it. Compaction and dead-local removal feed each other (a culled
/// store orphans its local, a removed local its initialiser), so they alternate until a round
/// removes no local; compaction is then at its fixed point too (its roots survive it), and every
/// earlier round removed a local, so the loop ends. `true` when anything was removed.
pub(crate) fn normalize(module: &mut naga::Module, preserved: &dyn Fn(&str) -> bool) -> bool {
    let mut removed = false;
    loop {
        let culled = compact::compact_module(module, preserved);
        let locals = dead_local::remove_dead_locals(module);
        removed |= culled | locals;
        if !locals {
            return removed;
        }
    }
}

/// The length `module` ships at, rendered as the tail would: compacted (the alias planner
/// counts every constructor in the arena, culled or not), renamed, generated; `None`, "not a
/// win", where naga or the emitter declines it. A priced rewrite compares against the same
/// rendering without it, so the two texts differ in the rewrite alone.
pub(crate) fn shipped_len(mut module: naga::Module, ctx: &PassContext<'_>) -> Option<usize> {
    let preserve: HashSet<String> = ctx.config.preserve_symbols.iter().cloned().collect();
    compact::compact_module(&mut module, &|name| preserve.contains(name));
    rename::plan_names(&module, &preserve, ctx.config.mangle()).apply(&mut module, None);
    let info = crate::io::validate_module(&module).ok()?;
    let options = crate::generator::GenerateOptions::from_config(ctx.config);
    crate::generator::generate(&module, &info, options)
        .ok()
        .map(|emission| emission.source.len())
}
