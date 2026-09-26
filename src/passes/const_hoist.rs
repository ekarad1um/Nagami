//! Repeated-constant hoisting: a vector or matrix constant built at several sites
//! (`vec4f(0, 2, 0, 0)` in three functions), or the zero of such a type (`vec4f()`, which the
//! emitter never `let`-binds: a `ZeroValue` has no `Emit`), becomes one shared module `const`
//! that rename can give a short name.
//!
//! In the IR rather than a post-rename text substitution, so the constant is renamed exactly as
//! on a re-minification (idempotence). The relocated constructor is bit-identical, so sharing it
//! changes no value (validation would not catch a wrong one).
//!
//! A per-site model (`Pricer`: each site's text, whether the emitter `let`-binds it, the names
//! involved) shortlists the groups that can pay, and a render of the renamed module with the
//! hoist confirms each: a new module-scope name can push a type alias off a single letter, and
//! the lanes stop paying for a literal's extraction, which only the alias planner and the
//! literal census see. Global expressions are never scanned (the hoisted initializer lives
//! there), so one application reaches a fixed point.

use rustc_hash::FxHashMap;

use crate::error::Error;
use crate::generator::price::Pricer;
use crate::handle_set::{HandleMap, HandleSet};
use crate::passes::expr_util::{KeyToken, lit_key};
use crate::pipeline::{Pass, PassContext};

/// Append the value key of the constant cone under `h`: constructors by type and arity, lanes by
/// literal bits or zero type, a constant by its initializer's key; `false` on any other node (an
/// `Override`, a runtime lane). By value, not spelling, so a re-minification finds the constant
/// the first pass declared: the emitter prints a scalar constant as its literal and a vector of
/// one repeated literal as its splat, which re-parse as a `Literal` lane and a `Splat`.
fn const_cone_key(
    h: naga::Handle<naga::Expression>,
    arena: &naga::Arena<naga::Expression>,
    module: &naga::Module,
    key: &mut Vec<KeyToken>,
) -> bool {
    let literal = |h: naga::Handle<naga::Expression>| match arena[h] {
        naga::Expression::Literal(l) => Some(l),
        naga::Expression::Constant(c) => {
            match module.global_expressions[module.constants[c].init] {
                naga::Expression::Literal(l) => Some(l),
                _ => None,
            }
        }
        _ => None,
    };
    if let Some(l) = literal(h) {
        key.push(lit_key(l));
        return true;
    }
    match &arena[h] {
        naga::Expression::Constant(c) => {
            let init = module.constants[*c].init;
            return const_cone_key(init, &module.global_expressions, module, key);
        }
        naga::Expression::ZeroValue(ty) => key.push((17, ty.index() as u64)),
        naga::Expression::Splat { size, value } => {
            key.push((18, *size as u64));
            return const_cone_key(*value, arena, module, key);
        }
        naga::Expression::Compose { ty, components } => {
            if let naga::TypeInner::Vector { size, .. } = module.types[*ty].inner
                && let Some(first) = literal(components[0])
                && components.len() == size as usize
                && components
                    .iter()
                    .all(|&c| literal(c).is_some_and(|l| lit_key(l) == lit_key(first)))
            {
                key.push((18, size as u64));
                key.push(lit_key(first));
                return true;
            }
            key.push((19, ty.index() as u64));
            key.push((20, components.len() as u64));
            return components
                .iter()
                .all(|&c| const_cone_key(c, arena, module, key));
        }
        _ => return false,
    }
    true
}

/// Vectors of `f32` / `i32` / `u32` and `f32` matrices: tint rejects a `const` of `vec4<f64>`
/// ("unresolved type 'f64'"), `f16` needs its enable, and a bool or 64-bit vector is too rare to
/// earn a rule.
fn hoistable_type(ty: naga::Handle<naga::Type>, types: &naga::UniqueArena<naga::Type>) -> bool {
    use naga::ScalarKind::{Float, Sint, Uint};
    match types[ty].inner {
        naga::TypeInner::Vector { scalar, .. } => {
            matches!(
                (scalar.kind, scalar.width),
                (Float, 4) | (Sint, 4) | (Uint, 4)
            )
        }
        naga::TypeInner::Matrix { scalar, .. } => matches!((scalar.kind, scalar.width), (Float, 4)),
        _ => false,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FuncRef {
    Function(naga::Handle<naga::Function>),
    EntryPoint(usize),
}

/// One hoistable constructor, rewritten in place at `handle`; `key` groups the sites building
/// one value, and `zero` is a `ZeroValue` site's type, whose bare spelling the shortlist prices.
struct Candidate {
    loc: FuncRef,
    handle: naga::Handle<naga::Expression>,
    key: Vec<KeyToken>,
    zero: Option<naga::Handle<naga::Type>>,
    /// Live consumers: how often the site renders unless the emitter binds it.
    uses: u32,
}

/// One site's price: `today` its text now (the `let` and its name at every use when the emitter
/// binds it, else its text at every use), `decl_len` its text as a declaration initializer (type
/// spelled), `uses` its renderings. A `ZeroValue` site spelled `B()` under a type alias may be
/// what pays for the alias, so its `today` spells the type in full: an upper bound that admits
/// the group to the render, which knows whether the alias survives.
struct SitePrice {
    today: usize,
    decl_len: usize,
    uses: usize,
}

/// The constructors of `func` worth grouping: a hoistable constant cone, emitted AND consumed (a
/// dead one, or one whose reader a fold removed, would hoist a `const` nothing references), and
/// not a lane of an emitted vector or matrix constructor, which the emitter renders through the
/// parent (a matrix flattens its columns), so the parent is priced with its lanes; an array or
/// struct spells its lanes as they are, so those stay candidates. A `ZeroValue` qualifies on
/// the same terms except the `Emit` range: it is pre-emit, so live consumers are its liveness.
fn collect(loc: FuncRef, func: &naga::Function, module: &naga::Module, out: &mut Vec<Candidate>) {
    let types = &module.types;
    let arena = &func.expressions;
    let (counts, live) = super::expr_util::live_expression_ref_counts(func);
    let mut lane = vec![false; arena.len()];
    for (h, expr) in arena.iter() {
        if live[h.index()]
            && let naga::Expression::Compose { ty, components } = expr
            && matches!(
                types[*ty].inner,
                naga::TypeInner::Vector { .. } | naga::TypeInner::Matrix { .. }
            )
        {
            for &c in components {
                lane[c.index()] = true;
            }
        }
    }
    for (h, expr) in arena.iter() {
        if counts[h.index()] == 0 || lane[h.index()] {
            continue;
        }
        let (ty, zero) = match *expr {
            naga::Expression::Compose { ty, .. } if live[h.index()] => (ty, None),
            naga::Expression::ZeroValue(ty) => (ty, Some(ty)),
            _ => continue,
        };
        if !hoistable_type(ty, types) {
            continue;
        }
        let mut key = Vec::new();
        if const_cone_key(h, arena, module, &mut key) {
            out.push(Candidate {
                loc,
                handle: h,
                key,
                zero,
                uses: counts[h.index()],
            });
        }
    }
}

/// Named constants whose initializer is a hoistable constant cone, keyed by value, so a site
/// building that value references the source's own `const`, or a previous minification's
/// hoist, instead of minting a twin.
fn anchors(module: &naga::Module) -> Vec<(Vec<KeyToken>, naga::Handle<naga::Constant>)> {
    let mut out = Vec::new();
    for (ch, c) in module.constants.iter() {
        if c.name.is_none() || !hoistable_type(c.ty, &module.types) {
            continue;
        }
        let mut key = Vec::new();
        if const_cone_key(c.init, &module.global_expressions, module, &mut key) {
            out.push((key, ch));
        }
    }
    out
}

/// The constant already declaring a value, if any, and the candidate sites
/// building it.
type Group = (Option<naga::Handle<naga::Constant>>, Vec<usize>);

/// Repeated-constant hoisting (see the module doc).
pub struct ConstHoistPass;

impl Pass for ConstHoistPass {
    fn name(&self) -> &'static str {
        "const-hoist"
    }

    fn run(&mut self, module: &mut naga::Module, ctx: &PassContext<'_>) -> Result<bool, Error> {
        let mut candidates: Vec<Candidate> = Vec::new();
        for (fh, func) in module.functions.iter() {
            collect(FuncRef::Function(fh), func, module, &mut candidates);
        }
        for (i, ep) in module.entry_points.iter().enumerate() {
            collect(
                FuncRef::EntryPoint(i),
                &ep.function,
                module,
                &mut candidates,
            );
        }

        // Without an anchor, a group needs two renderings to share a
        // declaration: two sites, or one the emitter spells at every use (a
        // `ZeroValue`, never `let`-bound). Groups number by first site, so
        // the constants created, and their names, never depend on hash
        // order, which differs between the native and the wasm build.
        let anchors = anchors(module);
        let mut by_key: FxHashMap<&[KeyToken], usize> = Default::default();
        let mut groups: Vec<Group> = Vec::new();
        for (idx, c) in candidates.iter().enumerate() {
            let g = *by_key.entry(c.key.as_slice()).or_insert_with(|| {
                groups.push((None, Vec::new()));
                groups.len() - 1
            });
            groups[g].1.push(idx);
        }
        for (key, ch) in &anchors {
            if let Some(&g) = by_key.get(key.as_slice()) {
                groups[g].0 = Some(*ch);
            }
        }
        groups.retain(|(anchor, members)| {
            anchor.is_some()
                || members
                    .iter()
                    .map(|&m| candidates[m].uses as usize)
                    .sum::<usize>()
                    >= 2
        });
        if groups.is_empty() {
            return Ok(false);
        }
        let mut grouped = vec![false; candidates.len()];
        for (_, members) in &groups {
            for &m in members {
                grouped[m] = true;
            }
        }

        // Priced over the names rename will assign; one visit per function,
        // whose candidates `collect` left contiguous.
        let mut preserve = std::collections::HashSet::new();
        preserve.extend(ctx.config.preserve_symbols.iter().cloned());
        let info = ctx.info(module)?;
        let plan = super::rename::plan_names(module, &preserve, ctx.config.mangle());
        let renamed = plan.applied(module);
        let mut pricer = Pricer::new(&renamed, &info, ctx.config, &plan);
        let mut prices: Vec<Option<SitePrice>> = (0..candidates.len()).map(|_| None).collect();
        let mut start = 0;
        while start < candidates.len() {
            let loc = candidates[start].loc;
            let end = start
                + candidates[start..]
                    .iter()
                    .take_while(|c| c.loc == loc)
                    .count();
            if grouped[start..end].iter().any(|&g| g) {
                let mut fp = match loc {
                    FuncRef::Function(fh) => pricer.function(fh),
                    FuncRef::EntryPoint(i) => pricer.entry_point(i),
                };
                for idx in (start..end).filter(|&idx| grouped[idx]) {
                    let h = candidates[idx].handle;
                    let (Some(use_len), Some(decl_len)) = (fp.expr_len(h), fp.expr_len_pinned(h))
                    else {
                        continue;
                    };
                    let let_len = fp.let_name_len();
                    let bare_use_len = candidates[idx]
                        .zero
                        .map_or(use_len, |ty| fp.bare_zero_value_len(ty));
                    let bound = fp.binds(h);
                    let uses = fp.uses(h);
                    let today = if bound {
                        fp.let_cost(uses, let_len, use_len)
                    } else {
                        uses * bare_use_len
                    };
                    prices[idx] = Some(SitePrice {
                        today,
                        decl_len,
                        uses,
                    });
                }
            }
            start = end;
        }

        // Shortlist by the model, confirm by the output. Sequential: an
        // accepted hoist is in the base the next trial renders.
        let mut base_len = None;
        let mut changed = false;
        for (anchor, members) in groups {
            let Some(site_prices) = members
                .iter()
                .map(|&m| prices[m].as_ref())
                .collect::<Option<Vec<_>>>()
            else {
                continue;
            };
            // The constant weighs its declaration (none when anchored) and
            // every rendering of its name; the sites' `let`s disappear.
            let uses: usize = site_prices.iter().map(|p| p.uses).sum();
            let name_len = pricer.name_len_at_weight(1 + uses);
            let today: usize = site_prices.iter().map(|p| p.today).sum();
            let hoisted = match anchor {
                Some(_) => uses * name_len,
                None => {
                    pricer.decl_cost(uses, name_len, site_prices[0].decl_len)
                        + pricer.name_insertion_cost(1 + uses)
                }
            };
            if hoisted >= today {
                continue;
            }
            let sites: Vec<(FuncRef, naga::Handle<naga::Expression>)> = members
                .iter()
                .map(|&m| (candidates[m].loc, candidates[m].handle))
                .collect();
            let base = match base_len {
                Some(len) => len,
                None => match super::shipped_len(module.clone(), ctx) {
                    Some(len) => *base_len.insert(len),
                    None => return Ok(changed),
                },
            };
            let mut trial = module.clone();
            hoist_group(&mut trial, &sites, anchor, &preserve, ctx.name_log);
            if let Some(len) = super::shipped_len(trial, ctx)
                && len < base
            {
                if let Some(minted) = hoist_group(module, &sites, anchor, &preserve, ctx.name_log)
                    && let Some(log) = ctx.name_log
                {
                    log.borrow_mut().mint(&minted);
                }
                base_len = Some(len);
                changed = true;
            }
        }

        Ok(changed)
    }
}

/// Point every site at one shared `const` (`anchor`, or a new one initialised with the first
/// site's cone) and rebuild the sites' `Emit` ranges: a `Constant` is not emittable, and the
/// orphaned lanes are left for compaction. Sites keep their arena slots, so topological order
/// holds and the same call on a copy yields the same module. Returns the name of a constant it
/// declares, for the caller to log once the hoist stands.
fn hoist_group(
    module: &mut naga::Module,
    sites: &[(FuncRef, naga::Handle<naga::Expression>)],
    anchor: Option<naga::Handle<naga::Constant>>,
    preserve: &std::collections::HashSet<String>,
    log: Option<&std::cell::RefCell<crate::name_map::NameLog>>,
) -> Option<String> {
    let (const_handle, minted) = match anchor {
        Some(anchor) => (anchor, None),
        None => {
            let h = declare_hoisted(module, sites[0], preserve, log);
            (h, module.constants[h].name.clone())
        }
    };

    // Per body: free functions first, then entry points.
    let functions = module.functions.len();
    let mut hoisted: Vec<HandleSet<naga::Expression>> =
        vec![HandleSet::default(); functions + module.entry_points.len()];
    for &(loc, handle) in sites {
        let (body, function) = match loc {
            FuncRef::Function(fh) => (fh.index(), &mut module.functions[fh]),
            FuncRef::EntryPoint(i) => (functions + i, &mut module.entry_points[i].function),
        };
        hoisted[body].insert(handle);
        function.expressions[handle] = naga::Expression::Constant(const_handle);
    }
    let bodies = module
        .functions
        .iter_mut()
        .map(|(_, f)| f)
        .chain(module.entry_points.iter_mut().map(|ep| &mut ep.function));
    for (function, removed) in bodies.zip(&hoisted) {
        if !removed.is_empty() {
            crate::ir::rewrite::rebuild_emit_ranges_after_removal(&mut function.body, &|h| {
                removed.contains(h)
            });
        }
    }
    minted
}

fn declare_hoisted(
    module: &mut naga::Module,
    site: (FuncRef, naga::Handle<naga::Expression>),
    preserve: &std::collections::HashSet<String>,
    log: Option<&std::cell::RefCell<crate::name_map::NameLog>>,
) -> naga::Handle<naga::Constant> {
    let (rep_loc, rep_handle) = site;
    let rep_func = match rep_loc {
        FuncRef::Function(fh) => &module.functions[fh],
        FuncRef::EntryPoint(i) => &module.entry_points[i].function,
    };
    let (naga::Expression::Compose { ty, .. } | naga::Expression::ZeroValue(ty)) =
        rep_func.expressions[rep_handle]
    else {
        unreachable!("every candidate is a constructor or a zero value");
    };
    let mut cloned = HandleMap::default();
    let init = crate::ir::rewrite::clone_expression_handle(
        rep_handle,
        &rep_func.expressions,
        &mut module.global_expressions,
        &mut cloned,
    );

    // The placeholder must avoid preserve-listed (preamble) names: rename
    // keeps those verbatim, and the generator would suppress the hoisted
    // declaration as preamble-owned, rebinding every use to the preamble's
    // value (preamble consts count in `constants.len()`, so `_hoist{n}` can
    // hit one). A renamed declaration's original is avoided too, or the name
    // map keys two constants by it; other module names are a precaution.
    let mut suffix = module.constants.len();
    let hoist_name = loop {
        let cand = format!("_hoist{}", suffix);
        let mut declared = false;
        crate::name_gen::for_each_module_name(module, true, &mut |name| declared |= name == cand);
        if !preserve.contains(&cand)
            && !declared
            && !log.is_some_and(|log| log.borrow().is_original(&cand))
        {
            break cand;
        }
        suffix += 1;
    };
    module.constants.append(
        naga::Constant {
            name: Some(hoist_name),
            ty,
            init,
        },
        naga::Span::UNDEFINED,
    )
}
