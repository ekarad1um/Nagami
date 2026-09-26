//! Generator state and construction: the options, names and type-alias plan, liveness, the
//! nested-lane marks naga's evaluator needs (`flat_composes`), and `FunctionCtx`, the per-body
//! state every statement and expression emitter threads.

use rustc_hash::FxHashMap;
use std::collections::HashSet;

use crate::config::FloatPrecision;
use crate::error::Error;

use super::expr_emit::subsplat_runs;
use super::module_emit::Twins;
use super::syntax::LiteralExtractKey;
use crate::handle_set::{HandleMap, HandleSet};
use crate::ir::visit::{all_functions, visit_expression_children};
use crate::passes::expr_util::{RefCount, is_library_module};

// MARK: Options

/// Generator knobs; [`GenerateOptions::from_config`] fills those a [`crate::config::Config`] sets.
#[derive(Debug, Clone, PartialEq)]
pub struct GenerateOptions {
    /// Emit human-readable output with indentation and newlines.
    pub beautify: bool,
    /// Spaces per indentation level; honoured only when `beautify` is set.
    pub indent: u8,
    /// Rename struct types and struct members to short identifiers.
    pub mangle: bool,
    /// Per-type float literal rounding; any mode but `Full` is lossy.
    pub float_precision: FloatPrecision,
    /// Output buffer reservation, to amortise reallocation across emission.
    pub initial_capacity: usize,
    /// Struct type / member names exempt from mangling.
    pub preserve_symbols: HashSet<String>,
    /// Struct member names kept verbatim (a preamble struct's, which the body reads). Members are
    /// their own namespace, so unlike `preserve_symbols` no same-named function or local freezes.
    pub preserve_members: HashSet<String>,
    /// Names of preamble (external) declarations to exclude from output.
    pub preamble_names: HashSet<String>,
    /// Emit `alias` declarations for repeated types when that shortens output.
    pub type_alias: bool,
    /// A prior render's type spellings, which the alias planner prices instead of its IR census:
    /// the census counts constructors the text elides or spells bare (`vec3(`) and preamble-owned
    /// declarations and misses conversions (`vec3f(v)`), minting aliases that lose.
    pub type_uses: Option<TypeUses>,
}

impl Default for GenerateOptions {
    fn default() -> Self {
        Self {
            beautify: false,
            indent: 2,
            mangle: false,
            float_precision: FloatPrecision::default(),
            initial_capacity: 16 * 1024,
            preserve_symbols: HashSet::new(),
            preserve_members: HashSet::new(),
            preamble_names: HashSet::new(),
            type_alias: false,
            type_uses: None,
        }
    }
}

/// Per type, how often a render spelled it, how many of those sites spelled its structure and
/// the bytes the other sites take (an elidable constructor, `vec3(`, or a scalar's literal,
/// `var x=0u`). A structural site costs the current spelling, which the aliases minted so far
/// decide, so the plan prices it afresh; an alias of `n` bytes then saves what the sites spell
/// less `sites * n`. A type nested in another's spelling (`array<T,N>`, `ptr<_,T>`) is a site of
/// `T` wherever the outer spells its structure; an alias of the outer swallows those sites, which
/// the render after it sees. One vector: a pricer clones the context this lives in.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TypeUses {
    uses: Vec<TypeUse>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct TypeUse {
    sites: u32,
    structural: u32,
    other_bytes: u32,
}

impl TypeUses {
    pub(super) fn sized(types: usize) -> Self {
        Self {
            uses: vec![TypeUse::default(); types],
        }
    }

    /// `structural`: the site spells the type's structure, at its current length.
    pub(super) fn note(&mut self, ty: naga::Handle<naga::Type>, len: u32, structural: bool) {
        let u = &mut self.uses[ty.index()];
        u.sites += 1;
        if structural {
            u.structural += 1;
        } else {
            u.other_bytes += len;
        }
    }

    fn unnote(&mut self, index: usize, len: u32, structural: bool) {
        let u = &mut self.uses[index];
        u.sites -= 1;
        if structural {
            u.structural -= 1;
        } else {
            u.other_bytes -= len;
        }
    }

    /// A body's counts, once its render settled.
    pub(super) fn absorb(&mut self, other: &TypeUses) {
        for (mine, theirs) in self.uses.iter_mut().zip(&other.uses) {
            mine.sites += theirs.sites;
            mine.structural += theirs.structural;
            mine.other_bytes += theirs.other_bytes;
        }
    }

    /// `(sites, structural sites, the other sites' bytes)`; zeros past the type arena of the
    /// module counted.
    fn at(&self, ty: naga::Handle<naga::Type>) -> (usize, usize, usize) {
        self.uses.get(ty.index()).map_or((0, 0, 0), |u| {
            (
                u.sites as usize,
                u.structural as usize,
                u.other_bytes as usize,
            )
        })
    }
}

impl GenerateOptions {
    /// The options every render of a module under `config` shares, so the pricer renders the
    /// text that ships; the preamble-derived sets are the caller's to fill.
    pub fn from_config(config: &crate::config::Config) -> Self {
        Self {
            beautify: config.beautify,
            indent: config.indent,
            mangle: config.mangle(),
            float_precision: config.float_precision,
            preserve_symbols: config.preserve_symbols.iter().cloned().collect(),
            type_alias: true,
            ..Default::default()
        }
    }
}

/// What the type spellings decide in [`Generator::new`] (the alias declarations, the type names
/// ranked by use, the member names minted after them); nothing else there reads the spellings,
/// so two generators of one module and options that agree here render the same text.
#[derive(Debug, Default)]
pub(crate) struct TypePlan {
    type_names: HandleMap<naga::Type, String>,
    member_names: HandleMap<naga::Type, Vec<String>>,
    type_alias_decls: Vec<(String, String)>,
}

impl Generator<'_> {
    pub(super) fn take_type_plan(&mut self) -> TypePlan {
        TypePlan {
            type_names: std::mem::take(&mut self.type_names),
            member_names: std::mem::take(&mut self.member_names),
            type_alias_decls: std::mem::take(&mut self.type_alias_decls),
        }
    }

    pub(super) fn plans_types_as(&self, plan: &TypePlan) -> bool {
        fn same<T, V: PartialEq>(a: &HandleMap<T, V>, b: &HandleMap<T, V>) -> bool {
            a.len() == b.len()
                && a.iter()
                    .zip(b.iter())
                    .all(|((ha, va), (hb, vb))| ha == hb && va == vb)
        }
        same(&self.type_names, &plan.type_names)
            && same(&self.member_names, &plan.member_names)
            && self.type_alias_decls == plan.type_alias_decls
    }
}

/// What a render computes from the arenas alone: the rename changes names and nothing else, so
/// the render that ships takes these over from the rename's render (`super::generate_after`).
#[derive(Default)]
pub(crate) struct Analyses {
    /// Per-body `(deferrable, dead)` local bitmaps, indexed like `ref_count_cache`: one verdict
    /// for the live-type census, the alias costs, literal extraction and emission.
    pub(super) defer: Vec<(Vec<bool>, Vec<bool>)>,
    spelled_groups: Vec<HandleSet<naga::Type>>,
    /// Per literal, `(spellings, ever bare)` (`Generator::literal_census`); `None` until counted.
    pub(super) literal_counts: Option<FxHashMap<LiteralExtractKey, (usize, bool)>>,
    /// Indexed like `ref_count_cache`; `None` until the body rendered.
    functions: Vec<Option<FunctionAnalyses>>,
}

impl Analyses {
    fn fresh(
        module: &naga::Module,
        info: &naga::valid::ModuleInfo,
        canonical: &HandleMap<naga::Type, naga::Handle<naga::Type>>,
        inner_to_first: &FxHashMap<&naga::TypeInner, naga::Handle<naga::Type>>,
    ) -> Self {
        let bodies = module.functions.len() + module.entry_points.len();
        Self {
            defer: all_functions(module)
                .map(super::module_emit::find_deferrable_vars)
                .collect(),
            spelled_groups: spelled_type_groups(module, info, canonical, inner_to_first),
            literal_counts: None,
            functions: (0..bodies).map(|_| None).collect(),
        }
    }

    #[cfg(test)]
    pub(crate) fn bodies_built(&self) -> usize {
        self.functions.iter().flatten().count()
    }
}

/// Handles and counts, nothing a report reads: the size stands in.
impl std::fmt::Debug for Analyses {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Analyses")
            .field("functions", &self.functions.len())
            .finish()
    }
}

impl Generator<'_> {
    pub(super) fn take_analyses(&mut self) -> Analyses {
        std::mem::take(&mut self.analyses)
    }

    /// `body`'s analyses if a render of these arenas left them; taken, so each is built once.
    pub(super) fn take_function_analyses(&mut self, body: usize) -> Option<FunctionAnalyses> {
        self.analyses.functions.get_mut(body).and_then(Option::take)
    }

    pub(super) fn keep_function_analyses(&mut self, body: usize, ctx: FunctionCtx<'_, '_>) {
        if let Some(slot) = self.analyses.functions.get_mut(body) {
            *slot = Some(FunctionAnalyses::of(ctx));
        }
    }
}

// MARK: Cached analyses

/// One body's census (`compute_expression_ref_counts`), which literal extraction reads and
/// [`FunctionAnalyses`] takes.
#[derive(Default)]
pub(super) struct FunctionExprInfo {
    pub(super) ref_counts: Vec<RefCount>,
    pub(super) live: Vec<bool>,
    /// Live consumers that would parenthesise the expression's own text.
    pub(super) paren_uses: Vec<u16>,
}

/// The [`FunctionCtx`] fields of these names as built, before any text: a function of the
/// arenas, the types and the callees' effects, so a render under other names reuses them.
pub(super) struct FunctionAnalyses {
    pub(super) classes: std::rc::Rc<crate::analysis::Classes>,
    pub(super) flat_composes: std::rc::Rc<[u8]>,
    pub(super) const_operands: HandleSet<naga::Expression>,
    pub(super) ref_counts: Vec<RefCount>,
    pub(super) paren_uses: Vec<u16>,
    pub(super) twins: Twins,
    pub(super) must_bind: HandleSet<naga::Expression>,
    pub(super) for_loop_vars: Vec<Option<naga::Handle<naga::Expression>>>,
    pub(super) inlineable_calls: HandleSet<naga::Expression>,
}

impl FunctionAnalyses {
    /// `ctx` must be as built, before any text: the render hands back that one.
    fn of(ctx: FunctionCtx<'_, '_>) -> Self {
        Self {
            classes: ctx.classes,
            flat_composes: ctx.flat_composes,
            const_operands: ctx.const_operands,
            ref_counts: ctx.ref_counts,
            paren_uses: ctx.paren_uses,
            twins: ctx.twins,
            must_bind: ctx.must_bind,
            for_loop_vars: ctx.for_loop_vars,
            inlineable_calls: ctx.inlineable_calls,
        }
    }
}

/// A [`flat_composes`] mark: the value reaches a swizzle or a vector index, which naga's
/// evaluator computes over a nested `Compose` or `Splat` but not a nested zero vector: of
/// `vec4(vec3f(),1)`, `.y` reads the `1` (not `0`), `.w` fails "Cannot access at the index" and
/// `.zw` "swizzle component not present".
pub(super) const FLAT_ACCESS: u8 = 1;
/// A [`flat_composes`] mark: the value reaches a read of the raw components, wrong on any nested
/// lane: `select` zips them with the condition's lanes (a nested one in an arm or the condition
/// panics), a matrix product multiplies a column's (`InvalidVectorComposeLength`).
pub(super) const FLAT_RAW: u8 = 2;

/// What [`flat_composes`] asks of a handle's type: a vector, whose evaluated element naga
/// flattens; a matrix, whose product reads raw columns; anything else.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Shape {
    Vector(naga::VectorSize),
    Matrix,
    Other,
}

impl Shape {
    pub(super) fn of(inner: &naga::TypeInner) -> Self {
        match inner {
            naga::TypeInner::Vector { size, .. } => Self::Vector(*size),
            naga::TypeInner::Matrix { .. } => Self::Matrix,
            _ => Self::Other,
        }
    }
}

/// Per handle of `arena`, the marks ([`FLAT_ACCESS`], [`FLAT_RAW`]) of the evaluations that
/// naga 30.0.1 gets wrong on a nested lane and a vector `Compose` there reaches, directly or
/// through the operators, conversions, constructors and composite indexing that carry the
/// nesting; a marked `Compose` spells scalar lanes. Only a const-expression cone
/// ([`crate::analysis::ExprClass::CONST_CONE`], overrides included) is marked: naga evaluates it
/// at parse or, reading an override, at pipeline creation, where a nested lane is a wrong value
/// in wgpu, a failed pipeline, or an abort inside the self-check. `roots`, the module's `const`
/// initializers (every read copies them), take both marks. A `let` cuts the chain where naga
/// honours it (`Generator::binding_cuts`); the walk cannot see one, and over-marking only spells
/// longer.
pub(super) fn flat_composes(
    arena: &naga::Arena<naga::Expression>,
    classes: &crate::analysis::Classes,
    roots: impl IntoIterator<Item = naga::Handle<naga::Expression>>,
    shape: impl Fn(naga::Handle<naga::Expression>) -> Shape,
) -> std::rc::Rc<[u8]> {
    use naga::Expression as E;
    let konst =
        |h: naga::Handle<naga::Expression>| classes[h].any(crate::analysis::ExprClass::CONST_CONE);
    let mut marked = vec![0u8; arena.len()];
    for root in roots {
        marked[root.index()] = FLAT_ACCESS | FLAT_RAW;
    }
    // Consumers follow their operands in an arena, so one reverse pass sees
    // every consumer of a handle before the handle.
    for (h, expr) in arena.iter().rev() {
        if !konst(h) {
            continue;
        }
        match *expr {
            E::Select {
                condition,
                accept,
                reject,
            } => {
                for operand in [condition, accept, reject] {
                    marked[operand.index()] |= FLAT_RAW;
                }
            }
            // The text elides an identity swizzle, so its reader reads the
            // base as it stands.
            E::Swizzle {
                size,
                vector,
                pattern,
            } => {
                let identity = shape(vector) == Shape::Vector(size)
                    && pattern[..size as usize]
                        .iter()
                        .enumerate()
                        .all(|(i, &c)| c as usize == i);
                marked[vector.index()] |= if identity {
                    marked[h.index()]
                } else {
                    FLAT_ACCESS
                };
            }
            // naga flattens a nested lane it computes for a vector index but hands an aggregate's
            // element (an array's, a struct's, a matrix column) back as it stands, so the
            // reader's raw mark carries through to the aggregate.
            E::AccessIndex { base, .. } | E::Access { base, .. } => {
                let through = match shape(base) {
                    Shape::Vector(_) => 0,
                    _ => marked[h.index()] & FLAT_RAW,
                };
                marked[base.index()] |= FLAT_ACCESS | through;
            }
            E::Compose { .. } | E::Binary { .. } | E::Unary { .. } | E::As { .. } => {
                let product = matches!(*expr, E::Binary {
                    op: naga::BinaryOperator::Multiply,
                    left,
                    right,
                } if shape(left) == Shape::Matrix || shape(right) == Shape::Matrix);
                let mark = marked[h.index()] | if product { FLAT_RAW } else { 0 };
                if mark != 0 {
                    crate::ir::visit::visit_expression_children(expr, |operand| {
                        marked[operand.index()] |= mark;
                    });
                }
                // The text prints a vector's lanes in order (`vec4(t.x,t.y,t.z,t.w)`) as the
                // vector itself, which the reader then reads as it stands.
                if let E::Compose { ref components, .. } = *expr
                    && let Some(&first) = components.first()
                    && let E::AccessIndex { base, .. } = arena[first]
                    && matches!(shape(base), Shape::Vector(n) if n as usize == components.len())
                    && shape(h) == shape(base)
                    && (0..).zip(components).all(|(index, &c)| {
                        matches!(arena[c], E::AccessIndex { base: b, index: i } if b == base && i == index)
                    })
                {
                    marked[base.index()] |= marked[h.index()];
                }
            }
            _ => {}
        }
    }
    arena
        .iter()
        .map(|(h, _)| if konst(h) { marked[h.index()] } else { 0 })
        .collect()
}

// MARK: Generator state

pub(super) struct Generator<'a> {
    pub(super) module: &'a naga::Module,
    pub(super) info: &'a naga::valid::ModuleInfo,
    pub(super) options: GenerateOptions,
    pub(super) out: String,
    pub(super) indent_depth: u32,
    pub(super) type_names: HandleMap<naga::Type, String>,
    /// Absent for a struct whose members keep their source names.
    pub(super) member_names: HandleMap<naga::Type, Vec<String>>,
    pub(super) constant_names: Vec<String>,
    pub(super) override_names: Vec<String>,
    pub(super) global_names: Vec<String>,
    pub(super) function_names: Vec<String>,
    pub(super) shadowed_type_aliases: super::syntax::ShadowedAliases,
    pub(super) extracted_literals: FxHashMap<LiteralExtractKey, String>,
    /// `(alias_name, type_string)` alias declarations awaiting emission.
    pub(super) type_alias_decls: Vec<(String, String)>,
    /// A named constant's `init` -> that constant, filled as constants emit, so a later one
    /// names an earlier one instead of re-inlining its tree.
    pub(super) expr_to_const: HandleMap<naga::Expression, naga::Handle<naga::Constant>>,
    pub(super) live_constants: HandleSet<naga::Constant>,
    pub(super) live_types: HandleSet<naga::Type>,
    /// Struct types a host can address: live, not naga-predeclared,
    /// preamble-owned included (declared in the consumer's preamble text).
    pub(super) map_visible_structs: HandleSet<naga::Type>,
    /// Type layouts for reconstructing `@size` / `@align` on struct members.
    pub(super) layouter: naga::proc::Layouter,
    /// `Layouter::update` stops at the first type it cannot lay out (an overflowing array, a type
    /// cycle) and indexing a missing slot panics, so layout-dependent emission refuses on `false`.
    pub(super) layouter_complete: bool,
    /// Indexed by body: `module.functions`, then the entry points.
    pub(super) ref_count_cache: Vec<FunctionExprInfo>,
    pub(super) analyses: Analyses,
    static_uses: crate::interface::StaticUses<'a>,
    /// Each `module.functions` entry's effects, by which an impure single-use call stays bound
    /// rather than inline past a read of what it writes, and a load a call stales binds.
    pub(super) fn_effects: Vec<crate::analysis::FnEffects>,
    /// How often the text spells each renameable name, for the rename's ranking.
    pub(super) name_weights: crate::passes::rename::Weights,
    /// This render's type spellings: each body's once it settles, and the declarations'.
    pub(super) type_uses: TypeUses,
    /// Bytes of each type's spelling without an alias of its own (nested
    /// aliases as planned), what a site would cost were its alias dropped.
    pub(super) type_spelled_len: Vec<u32>,
    /// The arena-first handle of each `TypeInner`, for a spelling that has
    /// the inner alone (a conversion's target, a splat's vector).
    pub(super) inner_to_first: FxHashMap<&'a naga::TypeInner, naga::Handle<naga::Type>>,
    global_classes: std::rc::Rc<crate::analysis::Classes>,
    global_flat_composes: std::rc::Rc<[u8]>,
    /// Built on first use ([`Generator::const_tables`]).
    const_tables: std::cell::OnceCell<crate::passes::const_fold::ConstTables>,
    /// Why the constructor could not spell an anonymous override (nothing naga's front-end
    /// produces), returned by the render: a fallible constructor would make every call site
    /// unpack the whole generator from a `Result`.
    pub(super) unspelled: Option<Error>,
    /// Fixed at construction, so the hot path never branches on `beautify`.
    tok: &'static Tokens,
    indent_unit: &'static str,
}

/// Every token `beautify` alone decides; `indent_unit` is not one (its width is `options.indent`,
/// which would force run-time tables).
struct Tokens {
    separator: &'static str,
    assign: &'static str,
    colon: &'static str,
    arrow: &'static str,
    open_brace: &'static str,
    newline: &'static str,
    bin_op_sep: &'static str,
    binding_sep: &'static str,
    attr_end: &'static str,
    angle_end: &'static str,
    else_kw: &'static str,
    for_open: &'static str,
    for_sep: &'static str,
}

static COMPACT_TOKENS: Tokens = Tokens {
    separator: ",",
    assign: "=",
    colon: ":",
    arrow: "->",
    open_brace: "{",
    newline: "",
    bin_op_sep: "",
    binding_sep: ")@binding(",
    attr_end: ")",
    angle_end: ">",
    else_kw: "else",
    for_open: "for(",
    for_sep: ";",
};

static PRETTY_TOKENS: Tokens = Tokens {
    separator: ", ",
    assign: " = ",
    colon: ": ",
    arrow: " -> ",
    open_brace: " {\n",
    newline: "\n",
    bin_op_sep: " ",
    binding_sep: ") @binding(",
    attr_end: ") ",
    angle_end: "> ",
    else_kw: " else",
    for_open: "for (",
    for_sep: "; ",
};

// MARK: Function context

/// One byte-rule verdict: `len` is the value's text as priced, `name` the name length against it.
#[derive(Clone, Copy)]
pub(super) struct ByteDecision {
    pub(super) handle: naga::Handle<naga::Expression>,
    pub(super) len: usize,
    pub(super) name: usize,
    pub(super) bound: bool,
}

/// Per-body render state; `Clone` so a pricer renders from a copy, its own state untouched.
#[derive(Clone)]
pub(super) struct FunctionCtx<'a, 'm> {
    /// The enclosing function, or an empty one at module scope.
    pub(super) func: &'a naga::Function,
    /// The function's expressions, or `module.global_expressions` at module scope.
    pub(super) exprs: &'a naga::Arena<naga::Expression>,
    pub(super) types: ExprTypes<'a>,
    /// `array<T,N>(..)` drops to `array(..)` only in a body: naga's front-end rejects the elided
    /// form in a module-scope declaration whose type resolves through an alias.
    pub(super) elide_array_ctor: bool,
    /// A root whose own text must spell its concrete type: the initializer of a declaration that
    /// prints no `: T` (an elided `vec2(42,43)` leaves the constant abstract, a type naga drops
    /// from the arena), or an all-literal `Compose` under a conversion that would convert its
    /// lanes differently as abstract values.
    pub(super) pinned_root: Option<naga::Handle<naga::Expression>>,
    /// The [`crate::analysis::Classes`] of `exprs`, cone bits included.
    pub(super) classes: std::rc::Rc<crate::analysis::Classes>,
    /// [`flat_composes`] of `exprs`.
    pub(super) flat_composes: std::rc::Rc<[u8]>,
    pub(super) lane_memo: crate::passes::const_fold::LaneMemo,
    /// The cones of the operands WGSL requires a const-expression for (a texture sample's
    /// offset, a broadcast's lane index): never bound, a `let` being a runtime value.
    pub(super) const_operands: HandleSet<naga::Expression>,
    /// The guard cones `for` headers rendered inline: a derivative or a sample among them is not
    /// pinned again in the body.
    pub(super) for_header_values: HandleSet<naga::Expression>,
    pub(super) argument_names: Vec<String>,
    pub(super) local_names: HandleMap<naga::LocalVariable, String>,
    pub(super) expr_names: HandleMap<naga::Expression, String>,
    /// Each later spelling of a value in scope -> its first, whose name it renders once named;
    /// the first's `ref_counts` / `paren_uses` hold its uses.
    pub(super) twins: Twins,
    pub(super) ref_counts: Vec<RefCount>,
    /// Of `ref_counts`, the uses that parenthesise an inlined text.
    pub(super) paren_uses: Vec<u16>,
    pub(super) deferred_vars: Vec<bool>,
    pub(super) dead_vars: Vec<bool>,
    /// Matrix / array locals passed by address while their type renders under a minted `alias`:
    /// their `var` declares `: ALIAS`. naga's front-end types an inferred matrix / array as the
    /// alias's unnamed twin and compares matrix / array pointer bases by handle (scalar / vector
    /// ones canonicalise, structs are named), so it rejects `f(&b)` against `ptr<function, ALIAS>`.
    pub(super) typed_pointer_arg_locals: Vec<bool>,
    /// Per local, the guard of the `Loop` whose `for(var x=init;...)` header
    /// declares it (`find_for_loop_vars`); cleared once rendered.
    pub(super) for_loop_vars: Vec<Option<naga::Handle<naga::Expression>>>,
    pub(super) expr_name_counter: usize,
    /// The next `let` name and the counter past it, drawn once per state of the names in use: a
    /// decision prices it before the binding claims it, and a declined one prices it again.
    pub(super) drawn_expr_name: Option<(String, usize)>,
    pub(super) module_names: &'m std::collections::HashSet<String>,
    /// Names claimed in this function: arguments, locals, expression bindings.
    pub(super) local_used_names: std::collections::HashSet<String>,
    /// Call results that render at their single use rather than bind (`find_inlineable_calls`).
    pub(super) inlineable_calls: HandleSet<naga::Expression>,
    /// Expressions `let`-bound whatever the byte cost (`compute_must_bind`).
    pub(super) must_bind: HandleSet<naga::Expression>,
    /// The pins (`_=N;`) the body may print (`Generator::pin_candidates`); which do is decided
    /// once the body rendered.
    pub(super) pins: Vec<crate::pins::Pin>,
    /// Memo for the rendered-depth cap (`0` = not computed). Depths are queried child-first in
    /// arena order, so a child bound after its entry was taken only makes an ancestor's stored
    /// depth an overestimate, the safe direction (at worst an extra `let`).
    pub(super) render_depth_memo: Vec<u16>,
    /// Rendered depth of each stashed single-use call text, by `CallResult`: the result has no
    /// expression children (the arguments hang off the `Call`), so a chain of stashed calls
    /// would price as nested leaves and escape the depth cap.
    pub(super) stashed_call_depth: HandleMap<naga::Expression, u16>,
    /// Renders of each expression at a use so far (its text or its name), and how many a
    /// consumer would parenthesise: exactly what the text holds, since a rendering the text drops
    /// (a pricing render of a value that inlines, the longer of two constructor spellings) is
    /// undone through `count_journal` and a `let`'s own rendering is never counted.
    pub(super) render_counts: Vec<i32>,
    pub(super) paren_counts: Vec<i32>,
    /// Every count taken, in order, so a range of them can be undone;
    /// a type spelling (`note_type`) is a negative entry.
    pub(super) count_journal: Vec<i32>,
    /// This body's type spellings, journaled like the counts.
    pub(super) type_uses: TypeUses,
    /// The counts a previous render of this body produced, which the byte rule prices by instead
    /// of the census; `None` on the first.
    pub(super) measured: Option<(Vec<i32>, Vec<i32>)>,
    /// Checked against the counts the render produced.
    pub(super) decisions: Vec<ByteDecision>,
    /// Operands the `const_hazard` guard named, in emission order: a `let` it emitted, or an
    /// `override` read routed through an open binding's name. Pre-emitted, so usable from any
    /// block; each name leaves `expr_names` when its block closes.
    pub(super) const_hazard_bindings: Vec<naga::Handle<naga::Expression>>,
    /// The name the declaration prints, and the diagnostics' name.
    pub(super) display_name: String,
}

/// naga types function expressions in `FunctionInfo`, module-scope ones in `ModuleInfo`.
#[derive(Clone, Copy)]
pub(super) enum ExprTypes<'a> {
    Function(&'a naga::valid::FunctionInfo),
    Module(&'a naga::valid::ModuleInfo),
}

static EMPTY_FUNCTION: std::sync::LazyLock<naga::Function> =
    std::sync::LazyLock::new(naga::Function::default);
static NO_NAMES: std::sync::LazyLock<HashSet<String>> = std::sync::LazyLock::new(HashSet::new);

impl<'a, 'm> FunctionCtx<'a, 'm> {
    /// `typed_pointer_arg_locals` entry whose initialiser is not a
    /// constructor / zero value of its own type (those spell the alias).
    pub(super) fn needs_declared_type(
        &self,
        local: naga::Handle<naga::LocalVariable>,
        init: naga::Handle<naga::Expression>,
    ) -> bool {
        self.typed_pointer_arg_locals
            .get(local.index())
            .is_some_and(|&typed| typed)
            && !matches!(
                self.exprs[init],
                naga::Expression::Compose { ty, .. } | naga::Expression::ZeroValue(ty)
                    if ty == self.func.local_variables[local].ty
            )
    }

    pub(super) fn ty(
        &self,
        expr: naga::Handle<naga::Expression>,
    ) -> &'a naga::proc::TypeResolution {
        match self.types {
            ExprTypes::Function(info) => &info[expr].ty,
            ExprTypes::Module(info) => &info[expr],
        }
    }

    /// The next free `let` name and the counter past it, unclaimed; valid until
    /// [`Self::next_expr_name`] claims it, the only change to the names in use once built.
    fn draw_expr_name(&mut self) -> &(String, usize) {
        if self.drawn_expr_name.is_none() {
            let mut counter = self.expr_name_counter;
            let drawn = loop {
                let name = crate::name_gen::next_name(&mut counter);
                if !self.module_names.contains(&name) && !self.local_used_names.contains(&name) {
                    break (name, counter);
                }
            };
            self.drawn_expr_name = Some(drawn);
        }
        self.drawn_expr_name.as_ref().expect("drawn above")
    }

    pub(super) fn next_expr_name(&mut self) -> String {
        self.draw_expr_name();
        let (name, counter) = self.drawn_expr_name.take().expect("drawn above");
        self.expr_name_counter = counter;
        self.local_used_names.insert(name.clone());
        name
    }

    /// Prices a `let` before deciding on it.
    pub(super) fn peek_expr_name_len(&mut self) -> usize {
        self.draw_expr_name().0.len()
    }

    /// The twins of `h` take the name it was just given.
    pub(super) fn name_twins(&mut self, h: naga::Handle<naga::Expression>) {
        if self.twins.is_empty() {
            return;
        }
        let Some(name) = self.expr_names.get(h).cloned() else {
            return;
        };
        let twins: Vec<_> = self
            .twins
            .iter()
            .filter(|&(_, first)| first == h)
            .map(|(twin, _)| twin)
            .collect();
        for twin in twins {
            self.expr_names.insert(twin, name.clone());
        }
    }

    /// The counts with each twin's folded into its first spelling's, which the value's byte rule
    /// is judged by.
    pub(super) fn counts_by_value(&self) -> (Vec<i32>, Vec<i32>) {
        let mut renders = self.render_counts.clone();
        let mut parens = self.paren_counts.clone();
        for (twin, first) in self.twins.iter() {
            renders[first.index()] += renders[twin.index()];
            parens[first.index()] += parens[twin.index()];
        }
        (renders, parens)
    }

    /// `h` rendered once more, its text or its name.
    pub(super) fn rendered(&mut self, h: naga::Handle<naga::Expression>) {
        self.render_counts[h.index()] += 1;
        self.count_journal.push(Self::journal_entry(h, false));
    }

    /// A consumer rendering `h` would wrap its text in parentheses (it may render the name).
    pub(super) fn wrapped(&mut self, h: naga::Handle<naga::Expression>) {
        self.paren_counts[h.index()] += 1;
        self.count_journal.push(Self::journal_entry(h, true));
    }

    /// The text spelled `ty`, `len` bytes without an alias of its own, `structural` where that
    /// is its full spelling.
    pub(super) fn note_type(&mut self, ty: naga::Handle<naga::Type>, len: usize, structural: bool) {
        let len = u32::try_from(len).map_or(TYPE_LEN_CAP, |l| l.min(TYPE_LEN_CAP));
        self.type_uses.note(ty, len, structural);
        let entry = i32::try_from(
            (ty.index() as u32 * (TYPE_LEN_CAP + 1) + len) * 2 + u32::from(structural),
        )
        .expect("a type index");
        self.count_journal.push(-1 - entry);
    }

    /// One count's journal entry: the handle and which count, never zero (an entry undone) and
    /// never negative (a type spelling).
    fn journal_entry(h: naga::Handle<naga::Expression>, paren: bool) -> i32 {
        let idx = i32::try_from(h.index()).expect("an arena index");
        idx * 2 + i32::from(paren) + 1
    }

    /// Where the journal stands, for a rendering that may be dropped.
    pub(super) fn mark(&self) -> usize {
        self.count_journal.len()
    }

    /// Undo the counts taken since `mark`, of a rendering the text dropped.
    pub(super) fn discard_since(&mut self, mark: usize) {
        self.discard_range(mark, self.count_journal.len());
        self.count_journal.truncate(mark);
    }

    /// [`Self::discard_since`] for the counts in `start..end`, later ones
    /// kept (an earlier spelling lost to a later one).
    pub(super) fn discard_range(&mut self, start: usize, end: usize) {
        for i in start..end {
            let entry = std::mem::replace(&mut self.count_journal[i], 0);
            if entry == 0 {
                continue;
            }
            if entry < 0 {
                let packed = (-1 - entry) as u32;
                let (packed, structural) = (packed / 2, packed % 2 == 1);
                let (idx, len) = (packed / (TYPE_LEN_CAP + 1), packed % (TYPE_LEN_CAP + 1));
                self.type_uses.unnote(idx as usize, len, structural);
                continue;
            }
            let idx = ((entry - 1) / 2) as usize;
            if (entry - 1) % 2 == 0 {
                self.render_counts[idx] -= 1;
            } else {
                self.paren_counts[idx] -= 1;
            }
        }
    }

    pub(super) fn wrapped_operands(
        &mut self,
        left: naga::Handle<naga::Expression>,
        wrap_l: bool,
        right: naga::Handle<naga::Expression>,
        wrap_r: bool,
    ) {
        if wrap_l {
            self.wrapped(left);
        }
        if wrap_r {
            self.wrapped(right);
        }
    }
}

/// Every module-scope identifier as the output spells it: renamed declarations, entry points and
/// `preserve_symbols`, a preamble's names among them (bound in the consumer's spliced text though
/// pruned from every arena), where `name_gen::for_each_module_name` lists the IR's source names.
/// Which alias spellings are taken and what a minted `alias`, `const` or `let` dodges all start
/// here, so they cannot drift apart. `locals` adds the function locals, which shadow them.
#[allow(clippy::too_many_arguments)]
fn emitted_module_names<'a>(
    module: &'a naga::Module,
    options: &'a GenerateOptions,
    type_names: &'a HandleMap<naga::Type, String>,
    constant_names: &'a [String],
    override_names: &'a [String],
    global_names: &'a [String],
    function_names: &'a [String],
    locals: bool,
    name: &mut dyn FnMut(&'a str),
) {
    for n in type_names.values() {
        name(n);
    }
    for names in [constant_names, override_names, global_names, function_names] {
        for n in names {
            name(n);
        }
    }
    for ep in &module.entry_points {
        name(&ep.name);
    }
    for n in &options.preserve_symbols {
        name(n);
    }
    if locals {
        for function in all_functions(module) {
            crate::name_gen::for_each_local_name(function, name);
        }
    }
}

impl<'a> Generator<'a> {
    pub(super) fn emitted_module_names(&self, name: &mut dyn FnMut(&str)) {
        emitted_module_names(
            self.module,
            &self.options,
            &self.type_names,
            &self.constant_names,
            &self.override_names,
            &self.global_names,
            &self.function_names,
            false,
            name,
        );
    }
}

impl<'a> Generator<'a> {
    /// Where `const_fold`'s evaluator resolves a constant.
    pub(super) fn const_tables(&self) -> &crate::passes::const_fold::ConstTables {
        self.const_tables
            .get_or_init(|| crate::passes::const_fold::ConstTables::new(self.module))
    }

    /// No locals, and [`Generator::expr_to_const`]'s constants bound to their names.
    pub(super) fn module_ctx(&self) -> FunctionCtx<'a, 'static> {
        let n = self.module.global_expressions.len();
        FunctionCtx {
            func: &EMPTY_FUNCTION,
            exprs: &self.module.global_expressions,
            types: ExprTypes::Module(self.info),
            elide_array_ctor: false,
            pinned_root: None,
            classes: self.global_classes.clone(),
            flat_composes: self.global_flat_composes.clone(),
            lane_memo: Default::default(),
            const_operands: HandleSet::default(),
            for_header_values: HandleSet::default(),
            argument_names: Vec::new(),
            local_names: HandleMap::default(),
            expr_names: self
                .expr_to_const
                .iter()
                .map(|(h, c)| (*h, self.constant_names[c.index()].clone()))
                .collect(),
            twins: Twins::default(),
            ref_counts: vec![0; n],
            paren_uses: Vec::new(),
            deferred_vars: Vec::new(),
            typed_pointer_arg_locals: Vec::new(),
            dead_vars: Vec::new(),
            for_loop_vars: Vec::new(),
            expr_name_counter: 0,
            drawn_expr_name: None,
            module_names: &NO_NAMES,
            local_used_names: HashSet::new(),
            inlineable_calls: HandleSet::default(),
            must_bind: HandleSet::default(),
            pins: Vec::new(),
            render_depth_memo: vec![0; n],
            stashed_call_depth: HandleMap::default(),
            render_counts: vec![0; n],
            paren_counts: vec![0; n],
            count_journal: Vec::new(),
            type_uses: TypeUses::sized(self.module.types.len()),
            measured: None,
            decisions: Vec::new(),
            const_hazard_bindings: Vec::new(),
            display_name: String::from("<module>"),
        }
    }

    /// `func`'s pins less those a callee's call graph reaches: a callee's text answers for every
    /// static use of its call graph (its own pins print where its text does not mention the
    /// global). An IR fact, so the pricer's render of a body and the module's agree.
    pub(super) fn pin_candidates(&mut self, func: &naga::Function) -> Vec<crate::pins::Pin> {
        let covered = self.static_uses.of_callees(func);
        crate::pins::of(&self.module.global_variables, func)
            .into_iter()
            .filter(|&(_, global)| !covered.contains(global))
            .collect()
    }
}

// MARK: Type alias planning

/// The IR census of type spellings the alias planner prices without a render's `TypeUses`: the
/// live declarations and expressions that spell a type through `type_ref()`.
fn count_type_handle_refs(
    module: &naga::Module,
    live_constants: &HandleSet<naga::Constant>,
    live_types: &HandleSet<naga::Type>,
    defer_cache: &[(Vec<bool>, Vec<bool>)],
) -> HandleMap<naga::Type, usize> {
    let mut counts: HandleMap<naga::Type, usize> = Default::default();
    let mut inc = |h: naga::Handle<naga::Type>| {
        *counts.entry(h).or_default() += 1;
    };

    for (h, ty) in module.types.iter() {
        if !live_types.contains(h) {
            continue;
        }
        if let naga::TypeInner::Struct { members, .. } = &ty.inner {
            for member in members {
                inc(member.ty);
            }
        }
    }

    // A live constant prints `: T` only when its init text does not spell `T`; counting it
    // otherwise counts twice (here and in the `Compose` / `ZeroValue` walk) and can mint a losing
    // alias. Two imprecisions only forgo a borderline alias: a `Splat`-init constant under-counts
    // (the walk skips `Splat`), and an unnamed constant, which never prints, still counts.
    for (h, c) in module.constants.iter() {
        if !live_constants.contains(h) {
            continue;
        }
        if !super::module_emit::const_init_has_explicit_type(&module.global_expressions[c.init]) {
            inc(c.ty);
        }
    }

    for (_, ov) in module.overrides.iter() {
        inc(ov.ty);
    }

    for (_, g) in module.global_variables.iter() {
        inc(g.ty);
    }

    for (_, expr) in module.global_expressions.iter() {
        match expr {
            naga::Expression::Compose { ty, .. } if live_types.contains(ty) => inc(*ty),
            naga::Expression::ZeroValue(ty) if live_types.contains(ty) => inc(*ty),
            _ => {}
        }
    }

    // A dead local never prints, so its type would credit an alias used nowhere. A `Compose` /
    // `ZeroValue` counts whether or not it prints: no per-expression liveness is known here, and
    // an under-count would forgo a paying alias.
    for (func, (_, dead_locals)) in all_functions(module).zip(defer_cache) {
        for arg in &func.arguments {
            inc(arg.ty);
        }
        if let Some(result) = &func.result {
            inc(result.ty);
        }
        for (h, local) in func.local_variables.iter() {
            if !dead_locals[h.index()] {
                inc(local.ty);
            }
        }
        for (_, expr) in func.expressions.iter() {
            match expr {
                naga::Expression::Compose { ty, .. } => inc(*ty),
                naga::Expression::ZeroValue(ty) => inc(*ty),
                _ => {}
            }
        }
    }

    counts
}

struct StructNames {
    type_names: HandleMap<naga::Type, String>,
    member_names: HandleMap<naga::Type, Vec<String>>,
    /// Names the source or the language fixes (preserved, predeclared), which
    /// [`reassign_type_names_by_use`] must not hand to anything else.
    fixed: HashSet<String>,
}

/// Name every struct type, source names kept without mangling. A minted name dodges what an
/// alias dodges ([`plan_type_aliases`]) and the other minted type names. Members are named once
/// every type name is final ([`mint_member_names`]); only the predeclared structs, whose names
/// are canonical, get theirs here.
fn mint_struct_names(
    module: &naga::Module,
    options: &GenerateOptions,
    canonical: &HandleMap<naga::Type, naga::Handle<naga::Type>>,
    spelling: &SpellingScopes<'_>,
) -> StructNames {
    let mangle = options.mangle;
    let preserve = &options.preserve_symbols;
    let mut type_names = HandleMap::default();
    let mut member_names = HandleMap::default();
    let mut fixed: HashSet<String> = HashSet::new();

    // naga's predeclared / special structs print no declaration and are read through canonical
    // member names (`.old_value`, `.fract`, `.kind`), so they are never renamed.
    let predeclared_type_handles = super::module_emit::special_struct_handles(module);

    let mut module_used = crate::name_gen::NameScope::default();
    if mangle {
        crate::name_gen::for_each_module_name(module, false, &mut |name| {
            module_used.insert(name.to_owned());
        });
        module_used.extend(preserve.iter().cloned());
        module_used.extend(options.preserve_members.iter().cloned());
    }

    for (h, ty) in module.types.iter() {
        let naga::TypeInner::Struct { members, .. } = &ty.inner else {
            continue;
        };
        if !mangle {
            type_names.insert(
                h,
                ty.name.clone().unwrap_or_else(|| format!("T{}", h.index())),
            );
            continue;
        }
        // For an IR whose `special_types.ray_desc` is unset.
        let is_ray_descriptor = ty.name.as_deref() == Some("RayDesc");
        if predeclared_type_handles.contains(h) || is_ray_descriptor {
            let name = ty.name.clone().unwrap_or_else(|| format!("T{}", h.index()));
            fixed.insert(name.clone());
            type_names.insert(h, name);
            member_names.insert(
                h,
                members
                    .iter()
                    .enumerate()
                    .map(|(idx, member)| member.name.clone().unwrap_or_else(|| format!("m{}", idx)))
                    .collect(),
            );
            continue;
        }

        let name = match ty.name.as_deref().filter(|n| preserve.contains(*n)) {
            Some(kept) => {
                fixed.insert(kept.to_string());
                kept.to_string()
            }
            None => spelling.shortest_free_name(&module_used, canonical[&h]),
        };
        module_used.insert(name.clone());
        type_names.insert(h, name);
    }

    StructNames {
        type_names,
        member_names,
        fixed,
    }
}

/// Name the members of every mangled struct, each struct counting from the first letter: a member
/// dodges only its struct's kept members and the final names of the types its struct body
/// spells. WGSL keeps members and types apart, but in the C++ naga's MSL writer emits a member
/// named like a type hides it from later members, so the shader passes Dawn (which renames every
/// symbol) and fails wgpu on Metal. Direct member types suffice: naga spells an array through a
/// module-scope wrapper, and pointers cannot be members. Predeclared structs keep their names.
fn mint_member_names(
    module: &naga::Module,
    options: &GenerateOptions,
    type_names: &HandleMap<naga::Type, String>,
    member_names: &mut HandleMap<naga::Type, Vec<String>>,
) {
    if !options.mangle {
        return;
    }
    let predeclared = super::module_emit::special_struct_handles(module);
    for (h, ty) in module.types.iter() {
        let naga::TypeInner::Struct { members, .. } = &ty.inner else {
            continue;
        };
        if predeclared.contains(h) || ty.name.as_deref() == Some("RayDesc") {
            continue;
        }
        let kept: HashSet<String> = members
            .iter()
            .filter_map(|m| m.name.as_deref())
            .filter(|n| {
                options.preserve_symbols.contains(*n) || options.preserve_members.contains(*n)
            })
            .map(str::to_owned)
            .collect();
        let mut forbidden = kept.clone();
        forbidden.extend(members.iter().filter_map(|m| type_names.get(m.ty).cloned()));
        let mut counter = 0usize;
        let names = members
            .iter()
            .map(|member| match member.name.as_deref() {
                Some(name) if kept.contains(name) => name.to_string(),
                _ => crate::name_gen::next_name_unique(&mut counter, &forbidden),
            })
            .collect();
        member_names.insert(h, names);
    }
}

/// The longest type spelling a journal entry records, the bytes capped beyond it (an alias of such
/// a type is under-credited, never over): the entry packs the type index above it.
const TYPE_LEN_CAP: u32 = 1023;

/// Per group head, from a render (`TypeUses`): the sites spelling the structure and the bytes
/// of the others.
struct GroupShape<'s> {
    structural: &'s HandleMap<naga::Type, usize>,
    other_bytes: &'s HandleMap<naga::Type, usize>,
}

struct AliasScope<'s> {
    canonical: &'s HandleMap<naga::Type, naga::Handle<naga::Type>>,
    group_ref_count: &'s HandleMap<naga::Type, usize>,
    /// `None` prices every site at the full spelling.
    group_shape: Option<GroupShape<'s>>,
    spelling: &'s SpellingScopes<'s>,
    shadowed_type_aliases: &'s super::syntax::ShadowedAliases,
}

/// Mint an alias, named in `type_names`, for each non-struct type whose uses pay for the
/// declaration; returns the declarations and the handles they name, parallel. An alias dodges
/// every module-scope name and the locals of the functions that spell its type.
#[allow(clippy::too_many_arguments)]
fn plan_type_aliases(
    module: &naga::Module,
    options: &GenerateOptions,
    type_names: &mut HandleMap<naga::Type, String>,
    scope: &AliasScope<'_>,
    constant_names: &[String],
    override_names: &[String],
    global_names: &[String],
    function_names: &[String],
) -> (Vec<(String, String)>, Vec<naga::Handle<naga::Type>>) {
    let mut module_names = crate::name_gen::NameScope::default();
    emitted_module_names(
        module,
        options,
        type_names,
        constant_names,
        override_names,
        global_names,
        function_names,
        false,
        &mut |name| module_names.insert(name.to_owned()),
    );
    module_names.extend(options.preserve_members.iter().cloned());
    let mut minted_aliases = module_names.clone();
    let mut decls: Vec<(String, String)> = Vec::new();
    let mut decl_handles: Vec<naga::Handle<naga::Type>> = Vec::new();

    for (h, ty) in module.types.iter() {
        // Structs are already named by `mint_struct_names`.
        if type_names.contains_key(h) {
            continue;
        }

        let group_head = scope.canonical[&h];
        if h != group_head
            && let Some(existing) = type_names.get(group_head).cloned()
        {
            type_names.insert(h, existing);
            continue;
        }

        let count = scope.group_ref_count.get(group_head).copied().unwrap_or(0);
        if count == 0 {
            continue;
        }
        // Rendered with the aliases minted so far, so aliases nest.
        let Ok(type_str) = super::syntax::type_inner_name(
            &ty.inner,
            module,
            type_names,
            override_names,
            scope.shadowed_type_aliases,
        ) else {
            continue;
        };
        // Priced at the shortest name the ranking by use can hand it, minted provisionally past
        // the other aliases.
        let name_len = scope
            .spelling
            .shortest_free_name(&module_names, group_head)
            .len();
        let alias_name = scope
            .spelling
            .shortest_free_name(&minted_aliases, group_head);

        // A structural site spells `type_str`, the aliases minted so far included.
        let spelled = scope
            .group_shape
            .as_ref()
            .map_or(count * type_str.len(), |shape| {
                shape.structural.get(group_head).copied().unwrap_or(0) * type_str.len()
                    + shape.other_bytes.get(group_head).copied().unwrap_or(0)
            });
        if spelled > super::syntax::decl_cost(count, name_len, type_str.len(), options.beautify) {
            minted_aliases.insert(alias_name.clone());
            decls.push((alias_name.clone(), type_str));
            decl_handles.push(h);
            type_names.insert(h, alias_name);
        }
    }

    (decls, decl_handles)
}

/// Re-letter the minted type names by use count, then re-render the alias declarations so a
/// nested alias spells the final name.
#[allow(clippy::too_many_arguments)]
fn rank_type_names_by_use(
    module: &naga::Module,
    type_names: &mut HandleMap<naga::Type, String>,
    type_alias_decls: &mut [(String, String)],
    decl_handles: &[naga::Handle<naga::Type>],
    scope: &AliasScope<'_>,
    ref_counts: &HandleMap<naga::Type, usize>,
    fixed_type_names: &HashSet<String>,
    // Spelled inside an `array<_, N>` alias, so the re-render needs them.
    override_names: &[String],
    options: &GenerateOptions,
    // Constant, override, global and function names.
    taken: [&[String]; 4],
) {
    // Kept member names too: a type named like one is hidden inside the struct that spells it.
    let mut assigned: crate::name_gen::NameScope = taken
        .iter()
        .flat_map(|names| names.iter())
        .chain(fixed_type_names)
        .chain(&options.preserve_symbols)
        .chain(&options.preserve_members)
        .cloned()
        .collect();
    assigned.extend(module.entry_points.iter().map(|entry| entry.name.clone()));

    reassign_type_names_by_use(
        type_names,
        assigned,
        scope.canonical,
        |h| {
            if matches!(module.types[h].inner, naga::TypeInner::Struct { .. }) {
                (ref_counts.get(h).copied().unwrap_or(0), true)
            } else {
                (
                    scope
                        .group_ref_count
                        .get(scope.canonical[&h])
                        .copied()
                        .unwrap_or(0),
                    false,
                )
            }
        },
        scope.spelling,
    );

    for (decl, &h) in type_alias_decls.iter_mut().zip(decl_handles) {
        if let (Some(name), Ok(type_str)) = (
            type_names.get(h).cloned(),
            super::syntax::type_inner_name(
                &module.types[h].inner,
                module,
                type_names,
                override_names,
                scope.shadowed_type_aliases,
            ),
        ) {
            *decl = (name, type_str);
        }
    }
}

/// Reassign every minted name in `type_names` (one not in `assigned`, the module-scope and fixed
/// type names) in descending `count`, each dodging `assigned`, the names given so far and the
/// locals of the functions that spell its group: arena-order minting hands the first letter to
/// whichever type comes first, and a re-minify would derive other letters. Ties go to aliases,
/// then handle order, the order a re-minify registers the output's declarations. Plain loops: a
/// sort or map instantiation would cost more binary than a handful of names warrants.
fn reassign_type_names_by_use(
    type_names: &mut HandleMap<naga::Type, String>,
    mut assigned: crate::name_gen::NameScope,
    canonical: &HandleMap<naga::Type, naga::Handle<naga::Type>>,
    count: impl Fn(naga::Handle<naga::Type>) -> (usize, bool),
    spelling: &SpellingScopes<'_>,
) {
    // (old name, (count, is struct), group head).
    let mut entities: Vec<(String, (usize, bool), naga::Handle<naga::Type>)> = Vec::new();
    for (&h, name) in type_names.iter() {
        if assigned.contains(name) || entities.iter().any(|(n, _, _)| n == name) {
            continue;
        }
        entities.push((name.clone(), count(h), canonical[&h]));
    }
    let rank = |i: usize| {
        let (_, (n, is_struct), head) = &entities[i];
        (usize::MAX - *n, *is_struct, head.index())
    };
    let mut renamed: Vec<(String, String)> = Vec::with_capacity(entities.len());
    let mut done = vec![false; entities.len()];
    for _ in 0..entities.len() {
        let mut pick = usize::MAX;
        for (i, &taken) in done.iter().enumerate() {
            if !taken && (pick == usize::MAX || rank(i) < rank(pick)) {
                pick = i;
            }
        }
        done[pick] = true;
        let (old, _, head) = &entities[pick];
        let new = spelling.shortest_free_name(&assigned, *head);
        assigned.insert(new.clone());
        renamed.push((old.clone(), new));
    }
    let handles: Vec<_> = type_names.keys().copied().collect();
    for h in handles {
        let new = type_names
            .get(h)
            .and_then(|old| renamed.iter().find(|(o, _)| o == old))
            .map(|(_, new)| new.clone());
        if let Some(new) = new {
            type_names.insert(h, new);
        }
    }
}

/// `UniqueArena<Type>` deduplicates by the full `Type`, name included, so one `TypeInner` sits
/// under several handles when the source mixes bare types with named aliases: `canonical[h]` is
/// the arena-first handle of h's group, `inner_to_first` the group head by inner.
#[allow(clippy::type_complexity)]
fn type_groups(
    module: &naga::Module,
) -> (
    HandleMap<naga::Type, naga::Handle<naga::Type>>,
    FxHashMap<&naga::TypeInner, naga::Handle<naga::Type>>,
) {
    let mut canonical: HandleMap<naga::Type, naga::Handle<naga::Type>> = Default::default();
    let mut inner_to_first: FxHashMap<&naga::TypeInner, naga::Handle<naga::Type>> =
        Default::default();
    for (h, ty) in module.types.iter() {
        let first = *inner_to_first.entry(&ty.inner).or_insert(h);
        canonical.insert(h, first);
    }
    (canonical, inner_to_first)
}

/// Per body, the type groups it may spell: argument, result and local types, every expression's
/// resolved type, and the bases those nest (`array<T,N>`, `ptr<_,T>` print `T`). Over-approximate
/// on purpose: a group that never prints only widens a minted type name's dodge set, a missed one
/// would let a local shadow the name.
fn spelled_type_groups(
    module: &naga::Module,
    info: &naga::valid::ModuleInfo,
    canonical: &HandleMap<naga::Type, naga::Handle<naga::Type>>,
    inner_to_first: &FxHashMap<&naga::TypeInner, naga::Handle<naga::Type>>,
) -> Vec<HandleSet<naga::Type>> {
    let infos = module
        .functions
        .iter()
        .map(|(h, _)| &info[h])
        .chain((0..module.entry_points.len()).map(|i| info.get_entry_point(i)));
    all_functions(module)
        .zip(infos)
        .map(|(func, finfo)| {
            let mut groups: HandleSet<naga::Type> = Default::default();
            let mut stack: Vec<naga::Handle<naga::Type>> = Vec::new();
            let mut add = |h: naga::Handle<naga::Type>, groups: &mut HandleSet<naga::Type>| {
                stack.push(h);
                while let Some(t) = stack.pop() {
                    if !groups.insert(canonical[&t]) {
                        continue;
                    }
                    match &module.types[t].inner {
                        naga::TypeInner::Array { base, .. }
                        | naga::TypeInner::BindingArray { base, .. }
                        | naga::TypeInner::Pointer { base, .. } => stack.push(*base),
                        _ => {}
                    }
                }
            };
            for arg in &func.arguments {
                add(arg.ty, &mut groups);
            }
            if let Some(result) = &func.result {
                add(result.ty, &mut groups);
            }
            for (_, local) in func.local_variables.iter() {
                add(local.ty, &mut groups);
            }
            for (h, expr) in func.expressions.iter() {
                // A pin prints as its global's name, never as a type.
                if crate::pins::pinned_global(&module.global_variables, func, h).is_some() {
                    continue;
                }
                match &finfo[h].ty {
                    naga::proc::TypeResolution::Handle(t) => add(*t, &mut groups),
                    naga::proc::TypeResolution::Value(inner) => {
                        if let Some(&t) = inner_to_first.get(inner) {
                            add(t, &mut groups);
                        }
                        if let naga::TypeInner::Pointer { base, .. } = inner {
                            add(*base, &mut groups);
                        }
                    }
                }
                // A run of equal lanes may print as a sub-vector splat (`vec4f(vec3f(2),x)`), a
                // type no expression resolves to. Only such a run counts: every compose's
                // sub-vectors would widen their aliases' dodge sets module-wide.
                if let naga::Expression::Compose { ty, components } = expr
                    && let naga::TypeInner::Vector { size, scalar } = module.types[*ty].inner
                    && let Some(runs) = subsplat_runs(
                        components,
                        &func.expressions,
                        size as usize,
                        |c| {
                            matches!(
                                finfo[c].ty.inner_with(&module.types),
                                naga::TypeInner::Scalar(_)
                            )
                        },
                        &|_| false,
                    )
                {
                    for (_, k) in runs {
                        let sub = match k {
                            2 => naga::VectorSize::Bi,
                            3 => naga::VectorSize::Tri,
                            _ => continue,
                        };
                        if let Some(&t) =
                            inner_to_first.get(&naga::TypeInner::Vector { size: sub, scalar })
                        {
                            add(t, &mut groups);
                        }
                    }
                }
            }
            groups
        })
        .collect()
}

/// Per body, the type groups it may spell and its argument and local names: a minted type name
/// dodges the locals of exactly the bodies that spell it (a same-named local would shadow it);
/// reserving every local module-wide would push a frequent type's alias past one letter and make
/// a re-minify derive names against a different taken set.
struct SpellingScopes<'m> {
    groups: &'m [HandleSet<naga::Type>],
    locals: Vec<crate::name_gen::LocalNames<'m>>,
}

impl<'m> SpellingScopes<'m> {
    fn new(module: &'m naga::Module, groups: &'m [HandleSet<naga::Type>]) -> Self {
        Self {
            groups,
            locals: all_functions(module)
                .map(crate::name_gen::LocalNames::of)
                .collect(),
        }
    }

    /// Free in `scope` and in every body that spells the group `head` leads.
    fn shortest_free_name(
        &self,
        scope: &crate::name_gen::NameScope,
        head: naga::Handle<naga::Type>,
    ) -> String {
        crate::name_gen::shortest_free_name(scope, &self.locals, &|i| self.groups[i].contains(head))
    }
}

// MARK: Liveness analyses

/// Constants transitively reachable from every body's expressions, global and override
/// initialisers, and preserved names; a library module ([`is_library_module`]) keeps them all.
fn compute_live_constants(
    module: &naga::Module,
    preserve_names: &HashSet<String>,
) -> HandleSet<naga::Constant> {
    let mut live: HandleSet<naga::Constant> = Default::default();

    if is_library_module(module) {
        return module.constants.iter().map(|(h, _)| h).collect();
    }

    if !preserve_names.is_empty() {
        for (h, c) in module.constants.iter() {
            if let Some(name) = c.name.as_deref()
                && preserve_names.contains(name)
            {
                mark_const_live(h, module, &mut live);
            }
        }
    }

    for func in all_functions(module) {
        for (_, expr) in func.expressions.iter() {
            if let naga::Expression::Constant(h) = expr {
                mark_const_live(*h, module, &mut live);
            }
        }
    }

    for init in module
        .global_variables
        .iter()
        .filter_map(|(_, g)| g.init)
        .chain(module.overrides.iter().filter_map(|(_, o)| o.init))
    {
        collect_const_refs_in_global_expr(init, module, &mut live);
    }

    live
}

/// Marks `h` and, on its first insertion, the constants its init reads, so the set needs no
/// fixpoint loop.
fn mark_const_live(
    h: naga::Handle<naga::Constant>,
    module: &naga::Module,
    live: &mut HandleSet<naga::Constant>,
) {
    if live.insert(h) {
        collect_const_refs_in_global_expr(module.constants[h].init, module, live);
    }
}

fn collect_const_refs_in_global_expr(
    expr_h: naga::Handle<naga::Expression>,
    module: &naga::Module,
    live: &mut HandleSet<naga::Constant>,
) {
    let expr = &module.global_expressions[expr_h];
    if let naga::Expression::Constant(h) = expr {
        mark_const_live(*h, module, live);
    }
    visit_expression_children(expr, |c| collect_const_refs_in_global_expr(c, module, live));
}

/// Types transitively reachable from live code, so a dead struct prints no declaration; a
/// library module keeps them all.
fn compute_live_types(
    module: &naga::Module,
    live_constants: &HandleSet<naga::Constant>,
    defer_cache: &[(Vec<bool>, Vec<bool>)],
) -> HandleSet<naga::Type> {
    let mut live: HandleSet<naga::Type> = Default::default();

    if is_library_module(module) {
        return module.types.iter().map(|(h, _)| h).collect();
    }

    let mut mark = |h: naga::Handle<naga::Type>| {
        live.insert(h);
    };

    for (h, c) in module.constants.iter() {
        if live_constants.contains(h) {
            mark(c.ty);
        }
    }

    for (_, ov) in module.overrides.iter() {
        mark(ov.ty);
    }

    for (_, g) in module.global_variables.iter() {
        mark(g.ty);
    }

    for (func, (_, dead_locals)) in all_functions(module).zip(defer_cache) {
        for arg in &func.arguments {
            mark(arg.ty);
        }
        if let Some(result) = &func.result {
            mark(result.ty);
        }
        // A dead local never prints, so its type is not live: naga's compactor roots every local,
        // and a dead `var res: __frexp_result_f16;` would pin its special type and, through the
        // member scalars, a spurious `enable f16;`.
        for (h, local) in func.local_variables.iter() {
            if !dead_locals[h.index()] {
                mark(local.ty);
            }
        }
        for (_, expr) in func.expressions.iter() {
            match expr {
                naga::Expression::Compose { ty, .. } | naga::Expression::ZeroValue(ty) => {
                    mark(*ty);
                }
                _ => {}
            }
        }
    }

    // Defense in depth: an init tree's `Compose` / `ZeroValue` types are reachable through the
    // constant's `.ty`.
    for (h, c) in module.constants.iter() {
        if live_constants.contains(h) {
            collect_types_in_global_expr(c.init, module, &mut live);
        }
    }

    // A live composite carries its members, element and pointee along.
    let mut work: Vec<_> = live.iter().copied().collect();
    while let Some(th) = work.pop() {
        let mut nest = |t: naga::Handle<naga::Type>| {
            if live.insert(t) {
                work.push(t);
            }
        };
        match &module.types[th].inner {
            naga::TypeInner::Struct { members, .. } => members.iter().for_each(|m| nest(m.ty)),
            naga::TypeInner::Array { base, .. }
            | naga::TypeInner::BindingArray { base, .. }
            | naga::TypeInner::Pointer { base, .. } => nest(*base),
            _ => {}
        }
    }

    live
}

fn collect_types_in_global_expr(
    expr_h: naga::Handle<naga::Expression>,
    module: &naga::Module,
    live: &mut HandleSet<naga::Type>,
) {
    let expr = &module.global_expressions[expr_h];
    match expr {
        naga::Expression::Compose { ty, .. } | naga::Expression::ZeroValue(ty) => {
            live.insert(*ty);
        }
        naga::Expression::Constant(h) => {
            collect_types_in_global_expr(module.constants[*h].init, module, live);
        }
        _ => {}
    }
    visit_expression_children(expr, |c| collect_types_in_global_expr(c, module, live));
}

// MARK: Construction and output

impl<'a> Generator<'a> {
    pub(super) fn new(
        module: &'a naga::Module,
        info: &'a naga::valid::ModuleInfo,
        options: GenerateOptions,
    ) -> Self {
        Self::with_analyses(module, info, options, None)
    }

    /// [`Self::new`] over `prior`, the [`Analyses`] of a render of these
    /// arenas under these options, whatever its names.
    pub(super) fn with_analyses(
        module: &'a naga::Module,
        info: &'a naga::valid::ModuleInfo,
        options: GenerateOptions,
        prior: Option<Analyses>,
    ) -> Self {
        let mangle = options.mangle;
        let (canonical, inner_to_first) = type_groups(module);
        let analyses =
            prior.unwrap_or_else(|| Analyses::fresh(module, info, &canonical, &inner_to_first));

        let mut constant_names = Vec::with_capacity(module.constants.len());
        for (h, c) in module.constants.iter() {
            debug_assert_eq!(h.index(), constant_names.len());
            constant_names.push(c.name.clone().unwrap_or_else(|| format!("C{}", h.index())));
        }

        // An anonymous override's slot takes its initializer's spelling below.
        let mut override_names = Vec::with_capacity(module.overrides.len());
        for (h, ov) in module.overrides.iter() {
            debug_assert_eq!(h.index(), override_names.len());
            override_names.push(ov.name.clone().unwrap_or_default());
        }

        let mut global_names = Vec::with_capacity(module.global_variables.len());
        for (h, g) in module.global_variables.iter() {
            debug_assert_eq!(h.index(), global_names.len());
            global_names.push(g.name.clone().unwrap_or_else(|| format!("G{}", h.index())));
        }

        let mut function_names = Vec::with_capacity(module.functions.len());
        for (h, f) in module.functions.iter() {
            debug_assert_eq!(h.index(), function_names.len());
            function_names.push(f.name.clone().unwrap_or_else(|| format!("f{}", h.index())));
        }

        let tok = if options.beautify {
            &PRETTY_TOKENS
        } else {
            &COMPACT_TOKENS
        };
        let indent_unit = if options.beautify {
            // A `u8` indent always slices in bounds; `&'static` keeps `indent_unit` borrow-free.
            static SPACES: [u8; 256] = [b' '; 256];
            std::str::from_utf8(&SPACES[..options.indent as usize])
                .expect("ASCII spaces are valid UTF-8")
        } else {
            ""
        };

        let mut layouter = naga::proc::Layouter::default();
        let layouter_complete = layouter.update(module.to_ctx()).is_ok();

        let live_constants = compute_live_constants(module, &options.preserve_symbols);
        let live_types = compute_live_types(module, &live_constants, &analyses.defer);

        let (ref_counts, ref_shape) = match &options.type_uses {
            Some(uses) => {
                let mut sites = HandleMap::default();
                let mut structural = HandleMap::default();
                let mut other = HandleMap::default();
                for (h, _) in module.types.iter() {
                    let (n, s, o) = uses.at(h);
                    if n > 0 {
                        sites.insert(h, n);
                        structural.insert(h, s);
                        other.insert(h, o);
                    }
                }
                (sites, Some((structural, other)))
            }
            None => (
                count_type_handle_refs(module, &live_constants, &live_types, &analyses.defer),
                None,
            ),
        };
        let mut group_ref_count: HandleMap<naga::Type, usize> = Default::default();
        let mut group_structural: HandleMap<naga::Type, usize> = Default::default();
        let mut group_other: HandleMap<naga::Type, usize> = Default::default();
        for (h, _) in module.types.iter() {
            let first = canonical[&h];
            *group_ref_count.entry(first).or_insert(0) += ref_counts.get(h).copied().unwrap_or(0);
            if let Some((structural, other)) = &ref_shape {
                *group_structural.entry(first).or_insert(0) +=
                    structural.get(h).copied().unwrap_or(0);
                *group_other.entry(first).or_insert(0) += other.get(h).copied().unwrap_or(0);
            }
        }
        // The generator first, its names after: the spelling scopes borrow its analyses while
        // names are minted, and it spells the anonymous overrides the alias plan and the type
        // lengths read.
        let initial_capacity = options.initial_capacity;
        let global_classes =
            std::rc::Rc::new(crate::analysis::Classes::of(&module.global_expressions));
        let mut this = Self {
            module,
            info,
            options,
            out: String::with_capacity(initial_capacity),
            indent_depth: 0,
            type_names: HandleMap::default(),
            member_names: HandleMap::default(),
            constant_names,
            override_names,
            global_names,
            function_names,
            shadowed_type_aliases: Default::default(),
            extracted_literals: Default::default(),
            type_alias_decls: Vec::new(),
            expr_to_const: Default::default(),
            live_constants,
            live_types,
            map_visible_structs: Default::default(),
            layouter,
            layouter_complete,
            ref_count_cache: Vec::new(),
            analyses,
            static_uses: crate::interface::StaticUses::new(module),
            fn_effects: Vec::new(),
            name_weights: Default::default(),
            type_uses: TypeUses::sized(module.types.len()),
            // Read by the anonymous override spellings, whose type notes are dropped; set last.
            type_spelled_len: vec![0; module.types.len()],
            inner_to_first,
            global_flat_composes: flat_composes(
                &module.global_expressions,
                &global_classes,
                module.constants.iter().map(|(_, c)| c.init),
                |h| Shape::of(info[h].inner_with(&module.types)),
            ),
            global_classes,
            const_tables: std::cell::OnceCell::new(),
            tok,
            indent_unit,
            unspelled: None,
        };
        let spelling = SpellingScopes::new(module, &this.analyses.spelled_groups);
        let StructNames {
            type_names,
            member_names,
            fixed: fixed_type_names,
        } = mint_struct_names(module, &this.options, &canonical, &spelling);
        this.type_names = type_names;
        this.member_names = member_names;
        // Exact like every override-expression (`with_exact_floats`), swapped by hand while
        // `spelling` borrows the analyses.
        let lossy = std::mem::take(&mut this.options.float_precision);
        let spellings = this.anonymous_override_spellings();
        this.options.float_precision = lossy;
        match spellings {
            Ok(spellings) => {
                for (index, text) in spellings {
                    this.override_names[index] = text;
                }
            }
            Err(error) => this.unspelled = Some(error),
        }
        let mut shadowed = super::syntax::ShadowedAliases::default();
        emitted_module_names(
            module,
            &this.options,
            &this.type_names,
            &this.constant_names,
            &this.override_names,
            &this.global_names,
            &this.function_names,
            true,
            &mut |name| {
                if super::syntax::is_predeclared_type_alias(name) {
                    shadowed.insert(name.to_owned());
                }
            },
        );
        this.shadowed_type_aliases = shadowed;

        let alias_scope = AliasScope {
            canonical: &canonical,
            group_ref_count: &group_ref_count,
            group_shape: ref_shape.is_some().then_some(GroupShape {
                structural: &group_structural,
                other_bytes: &group_other,
            }),
            spelling: &spelling,
            shadowed_type_aliases: &this.shadowed_type_aliases,
        };
        let decl_handles = if this.options.type_alias {
            let (decls, handles) = plan_type_aliases(
                module,
                &this.options,
                &mut this.type_names,
                &alias_scope,
                &this.constant_names,
                &this.override_names,
                &this.global_names,
                &this.function_names,
            );
            this.type_alias_decls = decls;
            handles
        } else {
            Vec::new()
        };

        if mangle {
            rank_type_names_by_use(
                module,
                &mut this.type_names,
                &mut this.type_alias_decls,
                &decl_handles,
                &alias_scope,
                &ref_counts,
                &fixed_type_names,
                &this.override_names,
                &this.options,
                [
                    this.constant_names.as_slice(),
                    this.override_names.as_slice(),
                    this.global_names.as_slice(),
                    this.function_names.as_slice(),
                ],
            );
        }
        mint_member_names(
            module,
            &this.options,
            &this.type_names,
            &mut this.member_names,
        );
        // A struct spells its name; anything else its structure, through
        // the aliases nested types got.
        this.type_spelled_len = module
            .types
            .iter()
            .map(|(h, ty)| {
                let spelled = match &ty.inner {
                    naga::TypeInner::Struct { .. } => this.type_names.get(h).map_or(0, String::len),
                    inner => super::syntax::type_inner_name(
                        inner,
                        module,
                        &this.type_names,
                        &this.override_names,
                        &this.shadowed_type_aliases,
                    )
                    .map_or(0, |s| s.len()),
                };
                u32::try_from(spelled).unwrap_or(u32::MAX)
            })
            .collect();
        this
    }

    /// `(index, spelling)` per anonymous override, for its name slot, which every array size
    /// reads: naga's front-end lowers an override-expression array size (`array<i32, N * 2>`) to
    /// one, spelled back in place (parenthesised for the template list), since a declaration
    /// under a minted name would add a pipeline-constant key the source never declared.
    fn anonymous_override_spellings(&self) -> Result<Vec<(usize, String)>, Error> {
        // The context is arena-sized; almost no module has one to spell.
        let mut ctx = None;
        let mut spellings = Vec::new();
        for (h, ov) in self.module.overrides.iter() {
            if ov.name.is_none()
                && let Some(init) = ov.init
            {
                let ctx = ctx.get_or_insert_with(|| self.module_ctx());
                let text = self.emit_global_expr_in(init, false, ctx)?;
                spellings.push((h.index(), format!("({text})")));
            }
        }
        Ok(spellings)
    }

    /// Runs `emit` with every float literal spelled exactly: pipeline creation evaluates a
    /// module-scope override-expression (an override's initializer, a workgroup or array size)
    /// from the text, where rounding moves a size or zeroes a divisor unseen by any check here.
    pub(super) fn with_exact_floats<R>(&mut self, emit: impl FnOnce(&mut Self) -> R) -> R {
        let lossy = std::mem::take(&mut self.options.float_precision);
        let result = emit(self);
        self.options.float_precision = lossy;
        result
    }

    pub(super) fn into_output(self) -> String {
        self.out
    }

    // MARK: Output helpers

    #[inline]
    pub(super) fn push_indent(&mut self) {
        for _ in 0..self.indent_depth {
            self.out.push_str(self.indent_unit);
        }
    }

    #[inline]
    pub(super) fn open_brace(&mut self) {
        self.out.push_str(self.tok.open_brace);
        self.indent_depth += 1;
    }

    #[inline]
    pub(super) fn close_brace(&mut self) {
        self.indent_depth = self.indent_depth.saturating_sub(1);
        self.push_indent();
        self.out.push('}');
    }

    #[inline]
    pub(super) fn push_separator(&mut self) {
        self.out.push_str(self.tok.separator);
    }

    #[inline]
    pub(super) fn push_assign(&mut self) {
        self.out.push_str(self.tok.assign);
    }

    #[inline]
    pub(super) fn push_colon(&mut self) {
        self.out.push_str(self.tok.colon);
    }

    #[inline]
    pub(super) fn push_arrow(&mut self) {
        self.out.push_str(self.tok.arrow);
    }

    #[inline]
    pub(super) fn push_newline(&mut self) {
        self.out.push_str(self.tok.newline);
    }

    #[inline]
    pub(super) fn comma_sep(&self) -> &'static str {
        self.tok.separator
    }

    #[inline]
    pub(super) fn bin_op_sep(&self) -> &'static str {
        self.tok.bin_op_sep
    }

    #[inline]
    pub(super) fn assign_sep(&self) -> &'static str {
        self.tok.assign
    }

    #[inline]
    pub(super) fn push_binding_sep(&mut self) {
        self.out.push_str(self.tok.binding_sep);
    }

    #[inline]
    pub(super) fn push_attr_end(&mut self) {
        self.out.push_str(self.tok.attr_end);
    }

    #[inline]
    pub(super) fn push_angle_end(&mut self) {
        self.out.push_str(self.tok.angle_end);
    }

    #[inline]
    pub(super) fn push_else(&mut self) {
        self.out.push_str(self.tok.else_kw);
    }

    #[inline]
    pub(super) fn push_for_open(&mut self) {
        self.out.push_str(self.tok.for_open);
    }

    #[inline]
    pub(super) fn push_for_sep(&mut self) {
        self.out.push_str(self.tok.for_sep);
    }
}
