//! Repeated-literal extraction: a literal whose spellings across the module pay for a shared
//! `const` is bound to one. The count mirrors every emission-time rule that spells a literal
//! without consulting the extraction: overcounting emits unused constants, undercounting misses
//! paying ones.

use rustc_hash::FxHashMap;

use crate::passes::expr_util::{KeyToken, RefCount, lit_key};

use super::core::Generator;
use super::expr_emit::{compose_is_splat, literal_is_width8};
use super::literal_site::{
    LiteralSite, Positions, for_each_literal_slot, for_each_stmt_literal_slot, inline_literal,
    site, stmt_site,
};
use super::syntax::{LiteralExtractKey, literal_extract_key};
use crate::config::FloatPrecision;
use crate::handle_set::HandleSet;

/// [`Positions`] before any render: nothing bound, no text abstract.
struct Census<'a> {
    module: &'a naga::Module,
    arena: &'a naga::Arena<naga::Expression>,
    func_info: &'a naga::valid::FunctionInfo,
    precision: &'a FloatPrecision,
}

impl Positions for Census<'_> {
    fn module(&self) -> &naga::Module {
        self.module
    }
    fn arena(&self) -> &naga::Arena<naga::Expression> {
        self.arena
    }
    fn precision(&self) -> &FloatPrecision {
        self.precision
    }
    fn inner(&self, h: naga::Handle<naga::Expression>) -> &naga::TypeInner {
        self.func_info[h].ty.inner_with(&self.module.types)
    }
    fn bound(&self, _: naga::Handle<naga::Expression>) -> bool {
        false
    }
    fn may_print_abstract(&self, _: naga::Handle<naga::Expression>) -> bool {
        false
    }
}

impl<'a> Generator<'a> {
    /// `Analyses::literal_counts`, a function of the arenas and the float precision, counted over
    /// the prepared census.
    fn literal_census(&self) -> FxHashMap<LiteralExtractKey, (usize, bool)> {
        let precision = &self.options.float_precision;
        let module = &self.module;

        // A literal handle is a `Literal` or an unnamed `Constant` with a `Literal` init (inlined
        // at every reference). Neither sits in an `Emit` range, so each renders at every use: its
        // count is `ref_counts[h]` (live handles only) less the bypasses tallied in `adjust`.
        let count_literals =
            |func: &naga::Function,
             func_info: &naga::valid::FunctionInfo,
             ref_counts: &[RefCount],
             live: &[bool],
             deferrable: &[bool],
             rendered: &mut FxHashMap<KeyToken, LiteralExtractKey>,
             literal_counts: &mut FxHashMap<LiteralExtractKey, (usize, bool)>| {
                let view = Census {
                    module,
                    arena: &func.expressions,
                    func_info,
                    precision,
                };
                let literal_lit = |h| inline_literal(&view, h);

                // Uses the emitter spells without consulting `extracted_literals`: a site whose
                // `takes_name` refuses the literal, the lanes a narrowing fold prints converted,
                // and the lanes a splat collapse never prints.
                let mut adjust: Vec<RefCount> = vec![0; func.expressions.len()];

                // `h` renders in a bare constructor slot (a `Compose` component, a `Splat` value).
                let mut bare_handle: Vec<bool> = vec![false; func.expressions.len()];

                // The width-8 vector-narrowing fold: an `As { convert: Some }` over a single-use
                // vector `Compose` / `Splat` of width-8 literals spells each component converted,
                // never under its key, so counting them would extract a `const` nothing reads.
                // `ref_counts == 1` mirrors the emitter's unbound gate; over-matching only forgoes
                // an extraction.
                let is_width8_lit = |h: naga::Handle<naga::Expression>| matches!(func.expressions[h], naga::Expression::Literal(l) if literal_is_width8(l));
                let mut narrow_folded: HandleSet<naga::Expression> = Default::default();
                for (ch, expr) in func.expressions.iter() {
                    if !live[ch.index()] {
                        continue;
                    }
                    let naga::Expression::As {
                        expr: src,
                        convert: Some(_),
                        ..
                    } = expr
                    else {
                        continue;
                    };
                    if ref_counts.get(src.index()).copied() != Some(1) {
                        continue;
                    }
                    let folds = match &func.expressions[*src] {
                        naga::Expression::Compose { ty, components } => {
                            matches!(module.types[*ty].inner, naga::TypeInner::Vector { .. })
                                && components.iter().all(|&c| is_width8_lit(c))
                        }
                        naga::Expression::Splat { value, .. } => is_width8_lit(*value),
                        _ => false,
                    };
                    if folds {
                        narrow_folded.insert(*src);
                    }
                }

                for (ch, expr) in func.expressions.iter() {
                    if !live[ch.index()] {
                        continue;
                    }
                    // Every slot renders converted, under another key.
                    if narrow_folded.contains(ch) {
                        match expr {
                            naga::Expression::Compose { components, .. } => {
                                for &comp in components.iter() {
                                    adjust[comp.index()] += 1;
                                }
                            }
                            naga::Expression::Splat { value, .. } => adjust[value.index()] += 1,
                            _ => {}
                        }
                        continue;
                    }
                    for_each_literal_slot(expr, &mut |slot, child| {
                        let Some(lit) = literal_lit(child) else {
                            return;
                        };
                        let site = site(&view, expr, slot, lit);
                        if !site.takes_name(lit, precision) {
                            adjust[child.index()] += 1;
                        }
                        if site == LiteralSite::Lane {
                            bare_handle[child.index()] = true;
                        }
                    });
                    // Only slot 0 of a vector splat renders: one subtraction per later slot,
                    // repeated handles included, cancels the census's per-slot bumps.
                    if let naga::Expression::Compose { ty, components } = expr
                        && components.len() >= 2
                        && matches!(module.types[*ty].inner, naga::TypeInner::Vector { .. })
                        && compose_is_splat(components, &func.expressions, &|_| false)
                    {
                        for &comp in &components[1..] {
                            if literal_lit(comp).is_some() {
                                adjust[comp.index()] += 1;
                            }
                        }
                    }
                }

                // A local's literal initializer is an open site.
                for (_, local) in func.local_variables.iter() {
                    if let Some(init) = local.init
                        && let Some(lit) = literal_lit(init)
                        && !LiteralSite::Open.takes_name(lit, precision)
                    {
                        adjust[init.index()] += 1;
                    }
                }

                // Statement positions in emission order: a deferred local's first store declares
                // it (`var X = <lit>;`, for-init included; later stores are extraction-aware).
                let mut consumed = vec![false; func.local_variables.len()];
                crate::ir::visit::for_each_statement(&func.body, &mut |stmt| {
                    let first_store = match *stmt {
                        naga::Statement::Store { pointer, .. } => match func.expressions[pointer] {
                            naga::Expression::LocalVariable(lh)
                                if deferrable[lh.index()] && !consumed[lh.index()] =>
                            {
                                consumed[lh.index()] = true;
                                true
                            }
                            _ => false,
                        },
                        _ => false,
                    };
                    for_each_stmt_literal_slot(stmt, &mut |slot, child| {
                        if let Some(lit) = literal_lit(child)
                            && !stmt_site(&view, stmt, slot, first_store).takes_name(lit, precision)
                        {
                            adjust[child.index()] += 1;
                        }
                    });
                });

                for (h, _expr) in func.expressions.iter() {
                    let refs = ref_counts[h.index()];
                    if refs == 0 {
                        continue;
                    }
                    let Some(lit) = literal_lit(h) else { continue };
                    // `adjust[h]` counts a subset of the bumps behind `refs`; saturate anyway.
                    let emissions = refs.saturating_sub(adjust[h.index()]);
                    if emissions == 0 {
                        continue;
                    }
                    // Rendered once per value: a module repeats its few literals, and a float's
                    // shortest spelling is three candidates and a parse back.
                    let emitted = rendered
                        .entry(lit_key(lit))
                        .or_insert_with(|| literal_extract_key(lit, precision));
                    // A converting site spells an integer-shaped half or wide literal bare too.
                    let bare = bare_handle[h.index()] || LiteralSite::Default.bare(lit, precision);
                    let emissions = emissions as usize;
                    if let Some(entry) = literal_counts.get_mut(emitted) {
                        entry.0 += emissions;
                        entry.1 |= bare;
                    } else {
                        literal_counts.insert(emitted.clone(), (emissions, bare));
                    }
                }
            };

        // `ref_count_cache` is in `all_functions` order; `ModuleInfo` has no iterator spanning
        // both arenas, so the infos are chained to zip alongside.
        let (module, info) = (self.module, self.info);
        debug_assert_eq!(
            self.ref_count_cache.len(),
            module.functions.len() + module.entry_points.len(),
            "a cache built over a different function set would zip short"
        );
        let infos = module
            .functions
            .iter()
            .map(|(handle, _)| &info[handle])
            .chain((0..module.entry_points.len()).map(|i| info.get_entry_point(i)));
        let mut rendered: FxHashMap<KeyToken, LiteralExtractKey> = Default::default();
        let mut literal_counts: FxHashMap<LiteralExtractKey, (usize, bool)> = Default::default();
        for (cache_idx, (func, fn_info)) in crate::ir::visit::all_functions(module)
            .zip(infos)
            .enumerate()
        {
            count_literals(
                func,
                fn_info,
                &self.ref_count_cache[cache_idx].ref_counts,
                &self.ref_count_cache[cache_idx].live,
                &self.analyses.defer[cache_idx].0,
                &mut rendered,
                &mut literal_counts,
            );
        }
        literal_counts
    }

    /// Bind each literal whose spellings pay for a shared `const` to one.
    pub(super) fn scan_and_extract_literals(&mut self) {
        if self.analyses.literal_counts.is_none() {
            self.analyses.literal_counts = Some(self.literal_census());
        }
        let literal_counts = self
            .analyses
            .literal_counts
            .as_ref()
            .expect("counted above");

        // Every module-scope name and, since they shadow one, every argument and local.
        let mut forbidden = crate::name_gen::NameScope::default();
        let mut forbid = |name: &str| forbidden.insert(name.to_owned());
        self.emitted_module_names(&mut forbid);
        for function in crate::ir::visit::all_functions(self.module) {
            crate::name_gen::for_each_local_name(function, &mut forbid);
        }

        // The `count` uses as they render today against the `const` under a one-letter name. A
        // literal whose `decl_text` carries a suffix `expr_text` lacks (f16, f64, i64, u64) spells
        // the typed form at every standalone use and is priced there, unless it also renders bare
        // (`has_bare`), where the shorter `expr_text` keeps the estimate conservative.
        let beautify = self.options.beautify;
        let mut candidates: Vec<(isize, LiteralExtractKey, usize, bool)> = literal_counts
            .iter()
            .filter_map(|(key, &(count, has_bare))| {
                let decl_len = key.decl_text.len();
                let typed_only = !has_bare && key.decl_text != key.expr_text;
                let use_len = if typed_only {
                    decl_len
                } else {
                    key.expr_text.len()
                };
                let est = (count * use_len) as isize
                    - super::syntax::decl_cost(count, 1, decl_len, beautify) as isize;
                if est > 0 {
                    Some((est, key.clone(), count, has_bare))
                } else {
                    None
                }
            })
            .collect();
        // Ties break on the full key: a total order, whatever the map's iteration order.
        candidates.sort_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| a.1.expr_text.cmp(&b.1.expr_text))
                .then_with(|| a.1.decl_text.cmp(&b.1.decl_text))
        });

        // Re-price with the real name; a rejected candidate leaves its name
        // to the next.
        for (_, key, count, has_bare) in candidates {
            let name = crate::name_gen::shortest_free_name(&forbidden, &[], &|_| false);
            let decl_len = key.decl_text.len();
            let typed_only = !has_bare && key.decl_text != key.expr_text;
            let use_len = if typed_only {
                decl_len
            } else {
                key.expr_text.len()
            };
            let savings = (count * use_len) as isize
                - super::syntax::decl_cost(count, name.len(), decl_len, beautify) as isize;
            if savings > 0 {
                forbidden.insert(name.clone());
                self.extracted_literals.insert(key, name);
            }
        }
    }
}
