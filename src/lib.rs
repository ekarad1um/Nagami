//! WGSL minifier: [`run`] rewrites source text; [`run_module`] optimises a parsed
//! [`naga::Module`] in place and returns its [`Report`].

/// Re-exported so a [`run_module`] caller builds its module against the same naga.
pub use naga;

pub(crate) mod analysis;
pub mod config;
pub mod error;
pub mod generator;
pub(crate) mod handle_set;
pub(crate) mod interface;
mod io;
pub(crate) mod ir;
pub mod json;
pub mod name_gen;
pub mod name_map;
pub mod passes;
pub(crate) mod pins;
pub mod pipeline;
mod text;
#[cfg(feature = "wasm")]
mod wasm;

use config::Config;
use error::Error;
use generator::{GenerateOptions, generate, generate_after, generate_reusing};
use pipeline::{PassReport, Report};
use std::borrow::Cow;
use std::collections::HashSet;
use text::{
    cleaned_has_enable_directive, cleaned_references_whole_token, compact_wgsl_text,
    float_types_referenced, join_with_newline, normalize_line_endings, requires_entry_spans,
    split_directives, strip_wgsl_comments,
};

// MARK: Source preprocessing

fn emit_wgsl_with_naga_safe(
    module: &naga::Module,
    info: &naga::valid::ModuleInfo,
) -> Result<String, Error> {
    naga::back::wgsl::write_string(module, info, naga::back::wgsl::WriterFlags::empty())
        .map_err(|e| Error::Emit(e.to_string()))
}

/// naga's WGSL writer drops an override-sized array's element type (`array<i32, O>` prints
/// `array<O>`), text no front end accepts.
pub(crate) fn module_has_override_sized_array(module: &naga::Module) -> bool {
    module.types.iter().any(|(_, ty)| {
        matches!(
            ty.inner,
            naga::TypeInner::Array {
                size: naga::ArraySize::Pending(_),
                ..
            } | naga::TypeInner::BindingArray {
                size: naga::ArraySize::Pending(_),
                ..
            }
        )
    })
}

/// naga's `write_possibly_const_expression` (override and global-variable initializers) handles
/// only `Literal`, `Constant`, `ZeroValue`, `Compose`, `Splat` and `Override`; anything else hits
/// `unreachable!()`: the `Binary` of `override height = 2 * depth;` or of an anonymous override
/// sizing `array<i32, O*2>` (the front end folds a fully-const one to a `Literal`).
pub(crate) fn module_has_non_const_global_initializer(module: &naga::Module) -> bool {
    use naga::Expression as E;

    // Mirrors naga's writer recursion; `visited` memoizes shared sub-trees (the arena is acyclic).
    let mut visited = vec![false; module.global_expressions.len()];
    let mut stack: Vec<naga::Handle<naga::Expression>> = module
        .overrides
        .iter()
        .filter_map(|(_, o)| o.init)
        .chain(module.global_variables.iter().filter_map(|(_, g)| g.init))
        .collect();

    while let Some(handle) = stack.pop() {
        if std::mem::replace(&mut visited[handle.index()], true) {
            continue;
        }
        match &module.global_expressions[handle] {
            E::Literal(_) | E::ZeroValue(_) | E::Override(_) => {}
            // naga writes a named constant by name but recurses into an anonymous one's init.
            E::Constant(c) => {
                let konst = &module.constants[*c];
                if konst.name.is_none() {
                    stack.push(konst.init);
                }
            }
            E::Compose { components, .. } => stack.extend(components.iter().copied()),
            E::Splat { value, .. } => stack.push(*value),
            _ => return true,
        }
    }
    false
}

/// naga's WGSL writer has no arm for `Statement::RayQuery` or the `RayQueryGetIntersection` /
/// `RayQueryVertexPositions` expressions (`unreachable!()`).  Each needs a `ray_query`-typed local
/// in a valid module, so the type arena covers them without a statement walk; an unused type
/// over-triggers, which only forgoes naga's text.  Ray-tracing pipeline stages print fine.
pub(crate) fn module_has_ray_query(module: &naga::Module) -> bool {
    module
        .types
        .iter()
        .any(|(_, ty)| matches!(ty.inner, naga::TypeInner::RayQuery { .. }))
}

/// The gate on every naga WGSL writer call: modules the writer misprints or panics on instead of
/// returning an error, and a panic is an abort under `panic = "abort"`.  Residual hole: its
/// `unimplemented!()` for the subgroup collectives WGSL cannot spell (an exclusive-scan `max`),
/// which only a module built outside the WGSL front end and passed to [`run_module`] can hold.
pub(crate) fn module_needs_naga_baseline_skip(module: &naga::Module) -> bool {
    module_has_override_sized_array(module)
        || module_has_non_const_global_initializer(module)
        || module_has_ray_query(module)
}

/// What in `module` the generator has no spelling for: naga's experimental wgpu-only hit objects
/// and invocation reordering, and `debugPrintf`.  Such input ships before any pass, as the passes
/// would all run only for the fallback ladder to ship naga's text.
fn unsupported_construct(module: &naga::Module) -> Option<&'static str> {
    if module.uses_invocation_reorder() {
        Some("a hit object or `reorderThread`")
    } else if module.uses_debug_printf() {
        Some("`debugPrintf`")
    } else {
        None
    }
}

/// `source` as naga's front end accepts it: lone CRs to LF, the `enable`s naga requires for a
/// used but undeclared feature (`f16`, `wgpu_f64`, `wgpu_binding_array`) prepended, and the
/// `requires` entry naga refuses blanked.  The output is re-derived from the IR, so no rewrite
/// reaches the caller.
fn preprocess_source_for_naga(source: &str) -> Cow<'_, str> {
    let normalized = normalize_line_endings(source);

    // Older toolchains made these directives optional, or the source targets another compiler.
    let cleaned = strip_wgsl_comments(&normalized);
    let mut prefix = String::new();
    let floats = float_types_referenced(&cleaned);
    if floats.f16 && !cleaned_has_enable_directive(&cleaned, "f16") {
        prefix.push_str("enable f16;\n");
    }
    if floats.f64 && !cleaned_has_enable_directive(&cleaned, "wgpu_f64") {
        prefix.push_str("enable wgpu_f64;\n");
    }
    if cleaned_references_whole_token(&cleaned, "binding_array")
        && !cleaned_has_enable_directive(&cleaned, "wgpu_binding_array")
    {
        prefix.push_str("enable wgpu_binding_array;\n");
    }
    // naga rejects a `requires` entry it does not implement: `unrestricted_pointer_parameters`,
    // whose pointer parameters it parses anyway (wgpu #5158), or one it does not know yet
    // (`uniform_buffer_standard_layout`).  A language extension only makes more programs valid, so
    // blanking one changes no IR naga builds; same length, line breaks kept, so naga's diagnostic
    // offsets hold.
    let blanks = requires_entry_spans(&cleaned, &|entry| {
        !matches!(
            naga::front::wgsl::LanguageExtension::from_ident(entry),
            Some(naga::front::wgsl::LanguageExtension::Implemented(_))
        )
    });
    if prefix.is_empty() && blanks.is_empty() {
        return normalized;
    }
    let base = prefix.len();
    let mut out = prefix;
    out.push_str(&normalized);
    for span in blanks {
        let span = span.start + base..span.end + base;
        let blanked: String = out.as_bytes()[span.clone()]
            .iter()
            .map(|&b| if b == b'\n' { '\n' } else { ' ' })
            .collect();
        out.replace_range(span, &blanked);
    }
    Cow::Owned(out)
}

/// Map a parse label from the text naga parsed back to `source`.  That text is
/// `normalized_source` (`source` behind the injected directive lines, same length otherwise) with
/// a preamble spliced between its directives and its body, which starts at `body_start` (`0`: no
/// preamble).  A label in injected or preamble text has no position in `source`.
fn relocate_parse_label(
    mut err: Error,
    body_start: usize,
    normalized_source: &str,
    source: &str,
) -> Error {
    let Error::Parse(diag) = &mut err else {
        return err;
    };
    let Some(loc) = diag.location else {
        return err;
    };
    let offset = loc.offset as usize;
    let (source_directives, source_body) = split_directives(normalized_source);
    let in_normalized = if body_start == 0 || offset < source_directives.len() {
        Some(offset)
    } else if offset >= body_start {
        Some(offset - body_start + normalized_source.len() - source_body.len())
    } else {
        None
    };
    let injected = normalized_source.len() - source.len();
    // Resolved on the normalized text, lone CRs already LF: `Span::location` counts only `\n`.  A
    // label past the end sits on the newline the splice appended to a body without one: clamped.
    let normalized = &normalized_source[injected..];
    diag.location = in_normalized
        .and_then(|o| o.checked_sub(injected))
        .map(|start| {
            let start = start.min(normalized.len());
            let end = (start + loc.length as usize).min(normalized.len());
            naga::Span::new(start as u32, end as u32).location(normalized)
        });
    err
}

/// naga's front end (`naga::proc::ensure_block_returns`) appends `Return { value: None }` after a
/// `loop` tail, never proving a loop diverges, and descends into the last statement's `Block`,
/// both `If` arms and every non-fall-through `Switch` case to do so; in a non-void function the
/// validator rejects it (`InvalidReturnType`).  Removed along the same descent where the new tail
/// provably diverges; the generator re-synthesises the return on the same predicate.
fn strip_front_end_appended_returns(module: &mut naga::Module) {
    /// In `ensure_block_returns`'s order: the tail, then what the new tail nests.
    fn strip_block(block: &mut naga::Block) {
        if matches!(block.last(), Some(naga::Statement::Return { value: None })) {
            // `return;` is invalid in a non-void function, so this one is naga's; alone in the
            // block, nothing before it diverges.
            if block.len() < 2 {
                return;
            }
            let last_span = block
                .span_iter()
                .last()
                .map_or(naga::Span::UNDEFINED, |(_, s)| *s);
            let len = block.len();
            block.cull(len - 1..);
            strip_nested(block);
            // A genuine fall-through stays invalid and takes the bailout.
            if !crate::passes::dead_branch::block_definitely_terminates(block) {
                block.push(naga::Statement::Return { value: None }, last_span);
            }
            return;
        }
        strip_nested(block);
    }

    fn strip_nested(block: &mut naga::Block) {
        match block.last_mut() {
            Some(naga::Statement::Block(inner)) => strip_block(inner),
            Some(naga::Statement::If { accept, reject, .. }) => {
                strip_block(accept);
                strip_block(reject);
            }
            Some(naga::Statement::Switch { cases, .. }) => {
                for case in cases.iter_mut() {
                    if !case.fall_through {
                        strip_block(&mut case.body);
                    }
                }
            }
            _ => {}
        }
    }

    fn strip(func: &mut naga::Function) {
        if func.result.is_none() {
            return;
        }
        strip_block(&mut func.body);
    }
    ir::visit::for_each_function_mut(&mut module.functions, &mut module.entry_points, &mut strip);
}

type NagaOnlyEnable = (&'static str, fn(&str) -> bool, bool);

/// Directives naga needs to parse a feature and tint/Dawn reject as unknown, as `(directive,
/// whether the comment-stripped output still uses the feature, whether keeping it also needs the
/// input to have declared it)`: dropping one the body still needs ships text neither compiler
/// accepts.  `wgpu_binding_array`: tint's own `binding_array` (two template arguments,
/// sampled-texture element) takes the stripped body of a source that never declared the
/// extension, and a wgpu bindless shader is tint-invalid anyway.  `wgpu_int16` and `wgpu_f64`:
/// tint has no `i16`/`u16` or `f64` either, so each stays wherever the text spells the type (or an
/// `lf` literal) and goes where it is spurious (a dead `frexp(f16)`'s i16 exponent left in the
/// type arena, an `lf` literal left in a dead expression).
const NAGA_ONLY_ENABLES: [NagaOnlyEnable; 3] = [
    (
        "enable wgpu_binding_array;",
        |text| cleaned_references_whole_token(text, "binding_array"),
        true,
    ),
    (
        "enable wgpu_int16;",
        |text| {
            cleaned_references_whole_token(text, "i16")
                || cleaned_references_whole_token(text, "u16")
        },
        false,
    ),
    (
        "enable wgpu_f64;",
        |text| float_types_referenced(text).f64,
        false,
    ),
];

/// `text` without the [`NAGA_ONLY_ENABLES`] it no longer needs, each printed at most once and
/// dropped with its following newline.
fn strip_naga_only_enables(mut text: String, input: &str) -> String {
    if !NAGA_ONLY_ENABLES.iter().any(|(d, _, _)| text.contains(d)) {
        return text;
    }
    let keep = {
        let cleaned = strip_wgsl_comments(&text);
        let declared = strip_wgsl_comments(input);
        NAGA_ONLY_ENABLES.map(|(directive, uses, opt_in)| {
            text.contains(directive)
                && uses(&cleaned)
                && (!opt_in
                    || cleaned_has_enable_directive(
                        &declared,
                        directive
                            .trim_start_matches("enable ")
                            .trim_end_matches(';'),
                    ))
        })
    };
    for (i, (directive, _, _)) in NAGA_ONLY_ENABLES.into_iter().enumerate() {
        let Some(pos) = text.find(directive) else {
            continue;
        };
        if keep[i] {
            continue;
        }
        let mut end = pos + directive.len();
        if text[end..].starts_with('\n') {
            end += 1;
        }
        // A beautified directive block ends in a blank line, which must not outlive the block.
        if pos == 0 && text[end..].starts_with('\n') {
            end += 1;
        }
        text.replace_range(pos..end, "");
    }
    text
}

/// Whether `preamble` declares anything past its directives: only then does it own every directive
/// of the [preamble, body] document (WGSL forbids a directive after a declaration); after a
/// directive-only preamble's, the body's own directives ship.
fn preamble_declares(preamble: &str) -> bool {
    !strip_wgsl_comments(split_directives(preamble).1)
        .trim_matches(text::is_wgsl_blankspace)
        .is_empty()
}

/// `directives` minus what `owned` declares (blankspace and comments aside): an `enable` or
/// `requires` keeps the names `owned` lacks (`enable f16, clip_distances;` owns `enable f16;`),
/// any other directive ships unless `owned` holds it whole.  What a body ships after a
/// directive-only preamble's.
fn directives_not_in(directives: &str, owned: &str) -> String {
    let blank = text::is_wgsl_blankspace;
    /// An `enable` / `requires` directive's keyword and name list.
    fn listed(directive: &str) -> Option<(&'static str, &str)> {
        ["enable", "requires"].into_iter().find_map(|kw| {
            let list = directive.strip_prefix(kw)?;
            list.starts_with(text::is_wgsl_blankspace)
                .then_some((kw, list))
        })
    }
    fn names(list: &str) -> impl Iterator<Item = &str> {
        list.split(',')
            .map(|n| n.trim_matches(text::is_wgsl_blankspace))
            .filter(|n| !n.is_empty())
    }
    let same = |a: &str, b: &str| {
        a.chars()
            .filter(|&c| !blank(c))
            .eq(b.chars().filter(|&c| !blank(c)))
    };
    let owned = strip_wgsl_comments(owned);
    let owned: Vec<&str> = owned.split(';').map(|d| d.trim_matches(blank)).collect();
    let owns = |kw: &str, name: &str| {
        owned
            .iter()
            .any(|d| listed(d).is_some_and(|(k, list)| k == kw && names(list).any(|n| n == name)))
    };
    let mut kept = String::new();
    for directive in strip_wgsl_comments(directives).split_inclusive(';') {
        let trimmed = directive.trim_end_matches(';').trim_matches(blank);
        if trimmed.is_empty() || owned.iter().any(|d| same(d, trimmed)) {
            continue;
        }
        let Some((kw, list)) = listed(trimmed) else {
            kept.push_str(directive.trim_matches(blank));
            kept.push('\n');
            continue;
        };
        let mut sep = format!("{kw} ");
        for name in names(list).filter(|n| !owns(kw, n)) {
            kept.push_str(&sep);
            kept.push_str(name);
            sep = ",".into();
        }
        if sep == "," {
            kept.push_str(";\n");
        }
    }
    kept
}

/// An extension `text`'s body needs but `enables` (the preamble's directives, plus the body's own
/// where they ship) lacks: `f16` for any half-precision token, `wgpu_f64` for any double-precision
/// one, `wgpu_binding_array` for a binding array where `source` declared the extension (tint takes
/// it otherwise).  Such a body makes an invalid [preamble, body] document nagami cannot repair.
fn missing_preamble_enable(enables: &str, text: &str, source: &str) -> Option<&'static str> {
    let body = strip_wgsl_comments(split_directives(text).1);
    let preamble = strip_wgsl_comments(enables);
    let floats = float_types_referenced(&body);
    let needs = [
        (floats.f16, "f16"),
        (floats.f64, "wgpu_f64"),
        (
            cleaned_references_whole_token(&body, "binding_array")
                && cleaned_has_enable_directive(&strip_wgsl_comments(source), "wgpu_binding_array"),
            "wgpu_binding_array",
        ),
    ];
    needs
        .into_iter()
        .find(|&(needed, ext)| needed && !cleaned_has_enable_directive(&preamble, ext))
        .map(|(_, ext)| ext)
}

/// Errs where the compacted input cannot ship under the preamble, `why` saying why it would: its
/// leading directives would follow a declaring preamble's declarations ([`preamble_declares`]),
/// invalid WGSL shipped with exit 0, or its body needs an extension neither the preamble nor its
/// own directives enable ([`missing_preamble_enable`]).
fn preamble_bailout_guard(
    effective_preamble: Option<&str>,
    source: &str,
    why: &str,
) -> Result<(), Error> {
    let Some(preamble) = effective_preamble else {
        return Ok(());
    };
    let body_directives = split_directives(source).0;
    let enables = if preamble_declares(preamble) {
        if !body_directives.trim().is_empty() {
            return Err(Error::Emit(format!(
                "{why}; the input cannot ship in its place: its directives would follow the \
                 preamble's declarations"
            )));
        }
        Cow::Borrowed(preamble)
    } else {
        Cow::Owned(join_with_newline(&[preamble, body_directives]))
    };
    if let Some(ext) = missing_preamble_enable(&enables, source, source) {
        return Err(Error::Emit(format!(
            "{why}; the input cannot ship in its place: the preamble lacks `enable {ext};`"
        )));
    }
    Ok(())
}

/// Ship the input compacted, `reason` in [`Report::bailout`]; no pass report.
fn bailout_output(
    reason: String,
    source: &str,
    effective_preamble: Option<&str>,
    mut report: Report,
) -> Result<Output, Error> {
    preamble_bailout_guard(effective_preamble, source, &reason)?;
    let compacted = compact_wgsl_text(source);
    report.bailout = Some(reason);
    report.output_bytes = compacted.len();
    Ok(Output {
        source: compacted,
        report,
        name_map: None,
    })
}

/// naga's validated text compacted (kept pretty if the compacted text fails a re-validation, a
/// compactor bug), minus the naga-only enables it no longer needs.
fn finalize_naga_fallback_text(naga_output: String, input: &str) -> String {
    let compacted = compact_wgsl_text(&naga_output);
    let text = if io::validate_wgsl_text(&compacted).is_ok() {
        compacted
    } else {
        naga_output
    };
    strip_naga_only_enables(text, input)
}

/// The naga-only enables `emit_source` carries, for the self-check of a body under a declaring
/// preamble: the body ships without them and a tint-targeted preamble lacks them.  An enable tint
/// requires (`f16`) is not injected, so a preamble missing one fails the check.
fn naga_only_enable_prefix(emit_source: &str) -> String {
    let mut prefix = String::new();
    for (directive, _, _) in NAGA_ONLY_ENABLES {
        if emit_source.contains(directive) {
            prefix.push_str(directive);
            prefix.push('\n');
        }
    }
    prefix
}

// MARK: Public entry points

/// What [`run`] ships; `#[non_exhaustive]`, so a destructure needs `..`.
#[non_exhaustive]
pub struct Output {
    /// Minified WGSL.
    pub source: String,
    /// Aggregate report with input/output sizes and per-pass details.
    pub report: Report,
    /// Original -> final names; `None` when the input ships (compacted or verbatim) in place of
    /// text printed from the IR.
    pub name_map: Option<name_map::NameMap>,
}

/// Run the IR passes on `module` in place; text is rendered only for the report's sizes.  Fails
/// with [`Error::Validation`] on invalid input (the module then differs only by the named `phony`
/// expressions pinning its static accesses), on a pass failure the pipeline does not roll back,
/// or when the passes changed the host interface; with [`Error::Emit`] when no writer renders the
/// result; with [`Error::Io`] when a trace dump fails.
pub fn run_module(module: &mut naga::Module, config: &Config) -> Result<Report, Error> {
    pins::plant(module);
    let info = io::validate_module(module)?;
    let mut effective_config = Cow::Borrowed(config);
    if config.preserve_interface {
        let (symbols, _) = interface_names(module);
        effective_config.to_mut().preserve_symbols.extend(symbols);
    }
    let config = effective_config.as_ref();
    let interface = interface::Interface::of(module, interface::Options::from_config(config));
    let before_wgsl = emit_module_for_report(module, &info, config)?;
    let mut report = Report::new(before_wgsl.len());

    let info = pipeline::run_ir_passes(module, info, config, &mut report, HashSet::new())?.info;
    interface
        .check(module)
        .map_err(|e| Error::Validation(format!("the passes {e}")))?;

    let after_wgsl = emit_module_for_report(module, &info, config)?;
    report.output_bytes = after_wgsl.len();

    Ok(report)
}

/// [`run_module`]'s byte accounting: naga's text, or the generator's where naga's writer is gated.
fn emit_module_for_report(
    module: &naga::Module,
    info: &naga::valid::ModuleInfo,
    config: &Config,
) -> Result<String, Error> {
    if module_needs_naga_baseline_skip(module) {
        let emitted = generate(module, info, GenerateOptions::from_config(config))?;
        Ok(emitted.source)
    } else {
        emit_wgsl_with_naga_safe(module, info)
    }
}

/// A preamble's declaration names (module scope plus types), which the generator hides, and its
/// struct member names, all kept from renaming; only the first mean "owned by the preamble", a
/// member living in its struct's own namespace.
fn collect_module_names(module: &naga::Module) -> (HashSet<String>, Vec<String>) {
    let mut declarations = HashSet::new();
    name_gen::for_each_module_name(module, true, &mut |name| {
        declarations.insert(name.to_owned());
    });
    let mut members = Vec::new();
    name_gen::for_each_struct_member_name(module, &mut |name| members.push(name.to_owned()));
    (declarations, members)
}

/// The names [`Config::preserve_interface`] keeps: (declarations, struct members).
pub(crate) fn interface_names(module: &naga::Module) -> (Vec<String>, Vec<String>) {
    let mut symbols: Vec<String> = module
        .global_variables
        .iter()
        .filter(|(_, gv)| gv.binding.is_some())
        .filter_map(|(_, gv)| gv.name.clone())
        .collect();
    symbols.extend(module.overrides.iter().filter_map(|(_, o)| o.name.clone()));
    let mut members = Vec::new();
    let named = interface::host_named_structs(module);
    for (handle, ty) in module.types.iter() {
        if named.contains(handle)
            && let naga::TypeInner::Struct {
                members: fields, ..
            } = &ty.inner
        {
            symbols.extend(ty.name.clone());
            members.extend(fields.iter().filter_map(|field| field.name.clone()));
        }
    }
    (symbols, members)
}

/// The fallback ladder's pick, which [`run`]'s never-grow guard may still veto.
struct EmitOutcome {
    source: String,
    changed: bool,
    /// naga's text or the compacted input shipped instead of the generator's; negated, the
    /// report's validation verdict.
    rolled_back: bool,
    /// Generator wall-clock cost; zero when it produced no text.
    duration_us: u64,
    /// The compacted-input rung's reason ([`compacted_input`]), for [`Report::bailout`].
    untextable_reason: Option<String>,
    /// Why naga's writer printed the module, if it did; the name map then follows its spelling.
    naga_fallback: Option<String>,
}

/// The first line of `e`'s message, and the next when the first ends in `:` (a host-interface
/// diff's first line), without the category prefix `Display` adds, so a reason stays one line;
/// `--trace` prints the whole diagnostic.
fn first_line(e: &Error) -> String {
    let mut lines = e.message().lines();
    let first = lines.next().unwrap_or_default();
    match (first.strip_suffix(':'), lines.next()) {
        (Some(head), Some(next)) => format!("{head}: {}", next.trim()),
        _ => first.to_owned(),
    }
}

/// The last rung, reported as a bailout: the compacted input, once neither the generator's text
/// nor naga's can ship (the IR has no valid spelling, as a pass-manufactured `5f/0f` whose inf
/// const-eval rejects; the passes changed the host interface; naga's text cannot stand in).
fn compacted_input(
    source: &str,
    effective_preamble: Option<&str>,
    reason: String,
) -> Result<EmitOutcome, Error> {
    preamble_bailout_guard(effective_preamble, source, &reason)?;
    let compacted = compact_wgsl_text(source);
    Ok(EmitOutcome {
        changed: compacted != source,
        source: compacted,
        rolled_back: true,
        duration_us: 0,
        untextable_reason: Some(reason),
        naga_fallback: None,
    })
}

/// The fallback ladder: the generator's text if it passes `self_check`; else naga's
/// (`naga_baseline`, rendered only then) where `fallback_blocked` names no reason and it passes
/// `self_check` too, as naga's writer can print what its front end rejects (an
/// `f32(<f64 literal>)` cast, an f16 literal without the `enable f16;` it drops); else the
/// compacted input, its reason naming every failure behind it.
#[allow(clippy::too_many_arguments)]
fn resolve_generator_output(
    gen_result: Result<generator::Emission, Error>,
    naga_baseline: &dyn Fn() -> Result<Option<String>, Error>,
    normalized_preamble: Option<&str>,
    effective_preamble: Option<&str>,
    source: &str,
    trace_enabled: bool,
    fallback_blocked: &dyn Fn() -> Option<String>,
    self_check: &dyn Fn(&str) -> Result<(), Error>,
) -> Result<EmitOutcome, Error> {
    let preamble_owns_directives = effective_preamble.is_some_and(preamble_declares);
    let naga_rung = |failure: String, duration_us: u64| {
        if let Some(why) = fallback_blocked() {
            return compacted_input(
                source,
                effective_preamble,
                format!("{failure}; naga's text cannot stand in: {why}"),
            );
        }
        let naga_output = match naga_baseline() {
            Ok(Some(text)) => text,
            Ok(None) => {
                return compacted_input(
                    source,
                    effective_preamble,
                    format!("{failure}; naga's writer cannot print this module"),
                );
            }
            Err(writer) => {
                return compacted_input(
                    source,
                    effective_preamble,
                    format!("{failure}; naga's writer failed: {}", first_line(&writer)),
                );
            }
        };
        // Both texts failing is not necessarily a pass bug: bail out naming both.
        if let Err(ve) = self_check(&naga_output) {
            if trace_enabled {
                eprintln!("warning: naga's text fails the self-check: {ve}");
            }
            return compacted_input(
                source,
                effective_preamble,
                format!("{failure}; naga's text fails it too: {}", first_line(&ve)),
            );
        }
        let fallback = finalize_naga_fallback_text(naga_output, source);
        Ok(EmitOutcome {
            changed: fallback != source,
            source: fallback,
            rolled_back: true,
            duration_us,
            untextable_reason: None,
            naga_fallback: Some(failure),
        })
    };
    let emitted = match gen_result {
        Ok(emitted) => emitted,
        Err(e) => return naga_rung(format!("generator: {}", first_line(&e)), 0),
    };
    let (emit_directives, emit_body) = split_directives(&emitted.source);
    // The generator prints the spliced module's directives, the preamble's among them.
    let body_directives = match effective_preamble {
        Some(preamble) if !preamble_owns_directives => {
            directives_not_in(emit_directives, split_directives(preamble).0)
        }
        _ => String::new(),
    };
    // Ahead of the self-check, which would only quote naga's "extension is not enabled".
    if let Some(preamble) = effective_preamble {
        let enables = if preamble_owns_directives {
            Cow::Borrowed(preamble)
        } else {
            Cow::Owned(join_with_newline(&[preamble, &body_directives]))
        };
        if let Some(ext) = missing_preamble_enable(&enables, &emitted.source, source) {
            return Err(Error::Emit(format!(
                "the preamble lacks `enable {ext};`, which the body needs"
            )));
        }
    }
    // In the order the consumer ships, [preamble, body], so a directive the preamble omits errors
    // here, not on the GPU.
    let validation_result = if let Some(normalized_preamble) = normalized_preamble {
        let (pre_directives, pre_body) = split_directives(normalized_preamble);
        // Without a declaring preamble the naga-only enables are already in `body_directives`.
        let naga_only = if preamble_owns_directives {
            naga_only_enable_prefix(&emitted.source)
        } else {
            String::new()
        };
        let combined = join_with_newline(&[
            naga_only.as_str(),
            pre_directives,
            &body_directives,
            pre_body,
            emit_body,
        ]);
        self_check(&combined)
    } else {
        self_check(&emitted.source)
    };
    if let Err(e) = validation_result {
        if trace_enabled {
            eprintln!("warning: generator output fails the self-check: {e}");
        }
        return naga_rung(
            format!("generator output fails the self-check: {}", first_line(&e)),
            emitted.duration_us,
        );
    }
    let final_source = if preamble_owns_directives {
        // The body's directives go, a `diagnostic(...)` only it declared included, which the
        // self-check judged: the diagnostic filters of [preamble, body] are host interface.
        emit_body.to_owned()
    } else if effective_preamble.is_some() {
        strip_naga_only_enables(body_directives + emit_body, source)
    } else {
        strip_naga_only_enables(emitted.source, source)
    };
    let changed = final_source != source;
    Ok(EmitOutcome {
        source: final_source,
        changed,
        rolled_back: false,
        duration_us: emitted.duration_us,
        untextable_reason: None,
        naga_fallback: None,
    })
}

/// [`Report::dropped_constants`]: the module-scope `const`s of `body` the parsed `module` lacks,
/// all of a library's, else the preserve-listed ones.
fn dropped_abstract_constants(body: &str, module: &naga::Module, config: &Config) -> Vec<String> {
    let library = passes::expr_util::is_library_module(module);
    if !library && config.preserve_symbols.is_empty() {
        return Vec::new();
    }
    let kept: HashSet<&str> = module
        .constants
        .iter()
        .filter_map(|(_, c)| c.name.as_deref())
        .collect();
    text::module_const_names(body)
        .into_iter()
        .filter(|name| !kept.contains(name.as_str()))
        .filter(|name| library || config.preserve_symbols.contains(name))
        .collect()
}

/// The naga rung's [`Report::fallback`] once the never-grow guard has decided: where the input
/// shipped verbatim instead, the generator failure it hides is a bailout (so the CLI warns and
/// `--strict-fallback` refuses).
fn settle_fallback(
    naga_fallback: Option<String>,
    shipped_input_verbatim: bool,
    report: &mut Report,
) -> Option<String> {
    match naga_fallback {
        Some(reason) if shipped_input_verbatim => {
            report
                .bailout
                .get_or_insert_with(|| format!("{reason}; naga's text was larger than the input"));
            None
        }
        kept => kept,
    }
}

/// The text handed to naga, with the preamble's [`collect_module_names`]
/// lists (empty without one).
struct SplicedSource<'s> {
    preamble_names: HashSet<String>,
    preamble_members: Vec<String>,
    full_source: Cow<'s, str>,
    /// Byte offset of the body in `full_source`, for [`relocate_parse_label`].
    body_start: usize,
}

/// `normalized_source` behind `normalized_preamble`, both texts' leading directives hoisted first.
fn splice_preamble<'s>(
    normalized_source: &Cow<'s, str>,
    normalized_preamble: Option<&str>,
) -> Result<SplicedSource<'s>, Error> {
    let Some(normalized_preamble) = normalized_preamble else {
        return Ok(SplicedSource {
            preamble_names: HashSet::new(),
            preamble_members: Vec::new(),
            full_source: normalized_source.clone(),
            body_start: 0,
        });
    };
    let preamble_module = io::parse_wgsl_with_path(normalized_preamble, "<preamble>")?;
    let (preamble_names, preamble_members) = collect_module_names(&preamble_module);
    let (source_directives, source_body) = split_directives(normalized_source);
    let (preamble_directives, preamble_body) = split_directives(normalized_preamble);
    let full_source = join_with_newline(&[
        source_directives,
        preamble_directives,
        preamble_body,
        source_body,
    ]);
    // The body is the last fragment, plus the newline the join adds.
    let body_start = full_source.len()
        - source_body.len()
        - usize::from(!source_body.is_empty() && !source_body.ends_with('\n'));
    Ok(SplicedSource {
        preamble_names,
        preamble_members,
        full_source: Cow::Owned(full_source),
        body_start,
    })
}

/// Minify `source`: parse it behind [`Config::preamble`], run the IR passes, and print the module
/// with nagami's generator, falling back to naga's writer ([`Report::fallback`]) and then to the
/// lexically compacted input ([`Report::bailout`]), which also ships for input naga parses but
/// rejects and for input holding a construct nagami does not minify.
/// Text printed from the IR ships only after a re-parse, validation and a host-interface check,
/// and output larger than a valid input ships the input verbatim (except under beautify or a
/// preamble).  Fails with [`Error::Parse`]; [`Error::Emit`] where the [preamble, body] document
/// would be invalid or naga's writer fails under tracing; [`Error::Validation`] on a pass failure
/// the pipeline does not roll back; [`Error::Io`] when a trace dump fails.
pub fn run(source: &str, config: &Config) -> Result<Output, Error> {
    let normalized_source = preprocess_source_for_naga(source);

    // A blank preamble is none.  The preamble gets the body's preprocessing (`f16` in it would
    // otherwise fail to parse where the same text in the body succeeds).
    let effective_preamble = config.preamble.as_deref().filter(|s| !s.trim().is_empty());
    let normalized_preamble: Option<Cow<'_, str>> =
        effective_preamble.map(preprocess_source_for_naga);
    let SplicedSource {
        preamble_names,
        preamble_members,
        full_source,
        body_start,
    } = splice_preamble(&normalized_source, normalized_preamble.as_deref())?;

    let mut module = match io::parse_wgsl(&full_source) {
        Ok(module) => module,
        Err(err) => {
            return Err(relocate_parse_label(
                err,
                body_start,
                &normalized_source,
                source,
            ));
        }
    };
    let mut report = Report::new(source.len());
    if let Some(construct) = unsupported_construct(&module) {
        let reason = format!("nagami does not minify {construct}");
        return bailout_output(reason, source, effective_preamble, report);
    }
    // Before any pass drops or renames a constant.
    let dropped_constants = dropped_abstract_constants(&normalized_source, &module, config);

    // The body's accesses resolve against the consumer's copy of the preamble.
    let mut effective_config = config.clone();
    effective_config
        .preserve_symbols
        .extend(preamble_names.iter().cloned());
    let mut preserve_members = preamble_members;
    if config.preserve_interface {
        let (symbols, members) = interface_names(&module);
        effective_config.preserve_symbols.extend(symbols);
        preserve_members.extend(members);
    }
    let preserve_members: Vec<String> = preserve_members.into_iter().collect();

    strip_front_end_appended_returns(&mut module);

    // Before the specialization, which drops a pointer argument the callee may never read and
    // with it the caller's only mention of the global.
    pins::plant(&mut module);

    // naga rejects pointer parameters outside function / private space that WGSL admits
    // (wgpu #5158): whole-variable call sites are specialized away, the rest validates through
    // the stand-in.
    let specialized = passes::specialize_ptr_params::specialize_ptr_params(
        &mut module,
        &effective_config
            .preserve_symbols
            .iter()
            .cloned()
            .collect::<HashSet<_>>(),
    );

    // naga rejects some shaders tint/Dawn accept (a const-expression division by zero): such input
    // ships compacted rather than failing a batch, and a post-pass validation failure is then
    // provably a pass bug.
    let info = match io::validate_input(&module) {
        Ok(info) => info,
        Err(rejection) => {
            let reason = match rejection {
                io::Rejection::Naga(error) => format!("naga rejects the input: {error}"),
                // The input is valid WGSL (a `let` is no const-expression) that naga's IR, its
                // `let`s gone, cannot spell runtime.
                io::Rejection::StaticSlot(detail) => {
                    format!("nagami cannot keep the input's `let`s runtime: {detail}")
                }
            };
            return bailout_output(reason, source, effective_preamble, report);
        }
    };
    // Every shipped text re-parses to a module with the input's host interface.
    let interface =
        interface::Interface::of(&module, interface::Options::from_config(&effective_config));
    if specialized {
        report.pass_reports.push(PassReport {
            pass_name: "specialize_ptr_params".to_string(),
            before_bytes: None,
            after_bytes: None,
            changed: true,
            duration_us: 0,
            validation_ok: true,
            text_validation_ok: None,
            rolled_back: false,
        });
    }

    let pipeline::Converged {
        name_log,
        info,
        render,
    } = pipeline::run_ir_passes(
        &mut module,
        info,
        &effective_config,
        &mut report,
        preamble_names.clone(),
    )?;
    // naga's text for the fallback rung and the traced byte count; rendered on demand, as the
    // plain path ships the generator's text.
    let naga_baseline = || -> Result<Option<String>, Error> {
        if module_needs_naga_baseline_skip(&module) {
            Ok(None)
        } else {
            emit_wgsl_with_naga_safe(&module, &info).map(Some)
        }
    };
    let before_bytes = if config.trace.enabled || config.trace.validate_each_pass {
        naga_baseline()?.map(|text| text.len())
    } else {
        None
    };

    let options = GenerateOptions {
        preserve_members: preserve_members.iter().cloned().collect(),
        preamble_names,
        type_uses: render.as_ref().map(|r| r.emission.type_uses.clone()),
        ..GenerateOptions::from_config(&effective_config)
    };
    let gen_result = match render {
        Some(prior) if prior.names_kept => {
            generate_reusing(&module, &info, options, prior.emission)
        }
        Some(prior) => generate_after(&module, &info, options, prior.emission),
        None => generate(&module, &info, options),
    };

    let has_preamble = effective_preamble.is_some();
    // Evaluated only on a generator failure.
    let fallback_blocked = || -> Option<String> {
        if has_preamble {
            return Some("it would embed the preamble's declarations".into());
        }
        name_map::naga_respelled_interface_name(
            &module,
            &effective_config.preserve_symbols,
            &preserve_members,
        )
        .map(|(ir, printed)| format!("it would print `{ir}` as `{printed}`"))
    };

    let gen_name_tables = gen_result
        .as_ref()
        .ok()
        .map(|emission| (emission.structs.clone(), emission.live_const_names.clone()));
    // Re-parse, validation and the host interface, then tint's statement-nesting and parser
    // recursion limits, which naga lacks and inlining or short-circuit lowering can exceed.
    let self_check = |text: &str| {
        interface.check_text(text)?;
        let depth = text::statement_depth(text);
        if depth > text::TINT_MAX_STATEMENT_DEPTH {
            return Err(Error::Validation(format!(
                "statement nesting depth {depth} exceeds tint's limit of {}",
                text::TINT_MAX_STATEMENT_DEPTH
            )));
        }
        let depth = text::parse_depth(text);
        if depth > text::TINT_MAX_PARSE_DEPTH {
            return Err(Error::Validation(format!(
                "parser nesting depth {depth} exceeds tint's limit of {}",
                text::TINT_MAX_PARSE_DEPTH
            )));
        }
        Ok(())
    };

    let EmitOutcome {
        source: final_source,
        changed,
        rolled_back,
        duration_us,
        untextable_reason,
        naga_fallback,
    } = resolve_generator_output(
        gen_result,
        &naga_baseline,
        normalized_preamble.as_deref(),
        effective_preamble,
        source,
        config.trace.enabled,
        &fallback_blocked,
        &self_check,
    )?;

    if untextable_reason.is_some() {
        report.bailout = untextable_reason;
    }

    // Never grow (an already-minimal file can, on scaffolding or a kept loop exit), except under
    // beautify or a preamble, whose [preamble, body] order the input's directives may break.  The
    // input ships verbatim, so it must validate on its own, tint's depth limits included: one whose
    // missing `enable` the parse injected grows by exactly that directive.
    let (final_source, changed, shipped_input_verbatim) = if !config.beautify
        && !has_preamble
        && final_source.len() > source.len()
        && io::validate_wgsl_text(source).is_ok()
        && text::statement_depth(source) <= text::TINT_MAX_STATEMENT_DEPTH
        && text::parse_depth(source) <= text::TINT_MAX_PARSE_DEPTH
    {
        (source.to_string(), false, true)
    } else {
        (final_source, changed, false)
    };
    let final_bytes = final_source.len();

    let naga_fallback = settle_fallback(naga_fallback, shipped_input_verbatim, &mut report);
    report.fallback = naga_fallback.clone();
    let name_map = if naga_fallback.is_some() {
        Some(name_map::NameMap::assemble_naga_spelled(&module, &name_log))
    } else if !rolled_back && !shipped_input_verbatim {
        let (structs, live_const_names) = gen_name_tables.unwrap_or_default();
        Some(name_map::NameMap::assemble(
            &module,
            &name_log,
            structs,
            Some(&live_const_names),
            &|ir, _| ir.to_owned(),
        ))
    } else {
        None
    };
    // Only text printed from the IR drops constants; the input keeps every declaration.
    if name_map.is_some() {
        report.dropped_constants = dropped_constants;
    }

    report.pass_reports.push(PassReport {
        pass_name: "generator_emit".to_string(),
        before_bytes,
        after_bytes: Some(final_bytes),
        changed,
        duration_us,
        validation_ok: !rolled_back,
        text_validation_ok: Some(!rolled_back),
        rolled_back,
    });
    report.output_bytes = final_bytes;

    Ok(Output {
        source: final_source,
        report,
        name_map,
    })
}

#[cfg(test)]
#[path = "lib_tests.rs"]
mod tests;
