//! Diagnostics every run returns: a [`Report`] aggregating per-pass [`PassReport`]s.

/// Diagnostics of one pass run.
#[derive(Debug, Clone)]
pub struct PassReport {
    /// Stable pass identifier (e.g. `constant_folding`, `generator_emit`).
    pub pass_name: String,
    /// Emitted WGSL byte size before the pass ran: naga's rendering of the module, for
    /// `generator_emit` of the optimized module it prints.  `None` where nothing rendered it,
    /// always off the trace and validate-each-pass paths.
    pub before_bytes: Option<usize>,
    /// Emitted WGSL byte size after the pass ran; `None` off those paths,
    /// except for `generator_emit`, whose text is the output.
    pub after_bytes: Option<usize>,
    /// Whether the pass changed the module (declared, or visible in the text); for
    /// `generator_emit`, whether the output differs from the input.
    pub changed: bool,
    /// Wall-clock time in the pass, in microseconds; zero on wasm, which has no clock for it.
    pub duration_us: u64,
    /// Whether the IR passed naga validation immediately after the pass.
    pub validation_ok: bool,
    /// Whether the emitted WGSL text round-trip validated; `None` when unchecked (off
    /// `validate_each_pass`, except for `generator_emit`).
    pub text_validation_ok: Option<bool>,
    /// Whether the pipeline reverted the pass after a validation failure (only when
    /// `validate_each_pass` is off); for `generator_emit`, whether naga's text or the compacted
    /// input shipped instead of the generator's.
    pub rolled_back: bool,
}

/// Aggregate report for an entire compaction run.
#[derive(Debug, Clone)]
pub struct Report {
    /// Size of the user-supplied input in bytes, excluding any preamble.
    pub input_bytes: usize,
    /// Size of the final output in bytes.
    pub output_bytes: usize,
    /// Per-pass diagnostics in execution order.
    pub pass_reports: Vec<PassReport>,
    /// `false` when the sweep cap or `opt_bisect_limit` cut the run short of a fixed point.
    pub converged: bool,
    /// Number of full pass sweeps executed, across the fixed-point stages.
    pub sweeps: usize,
    /// Why the input shipped compacted (or verbatim, where naga's stand-in was larger or the
    /// text holds a string literal) instead of the pipeline's output, with each error behind it:
    /// a construct nagami does not minify (a hit object, `reorderThread`, `debugPrintf`), naga
    /// rejecting the input, or the failures that left the optimized IR no shippable text.
    pub bailout: Option<String>,
    /// Why naga's writer printed the module instead of nagami's generator: still IR-minified and
    /// renamed, but without the generator's spelling, so larger.  The CLI warns with it.
    pub fallback: Option<String>,
    /// Module-scope `const`s the input declares and the output lacks: naga's front end folds every
    /// abstract-typed constant into its uses (a typed `const TWO_PI: f32 = ...` stays).  Listed
    /// only where the declaration is the output's contract (a library module, a preserve-listed
    /// name) and the shipped text was printed from the IR.
    pub dropped_constants: Vec<String>,
}

impl Report {
    /// A report whose `output_bytes` starts at `input_bytes`, so a run that stops before emitting
    /// still reports a size.  `output_bytes <= input_bytes` is no invariant (beautify, a preamble
    /// or an injected `enable` can grow the text): guard `input_bytes - output_bytes`.
    pub fn new(input_bytes: usize) -> Self {
        Self {
            input_bytes,
            output_bytes: input_bytes,
            pass_reports: Vec::new(),
            converged: true,
            sweeps: 0,
            bailout: None,
            fallback: None,
            dropped_constants: Vec::new(),
        }
    }
}
