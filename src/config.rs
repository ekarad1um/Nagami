//! [`Config`] for [`crate::run`] and [`crate::run_module`].

use std::path::PathBuf;

/// Float-literal rounding at emission; every mode but [`Self::Full`] is lossy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PrecisionMode {
    /// Exact: the shortest text that round-trips.
    #[default]
    Full,
    /// Round to at most `N` digits after the decimal point (`0` yields an
    /// integer-valued float), e.g. `0.123456 -> 0.12`.
    DecimalPlaces(u8),
    /// Round to at most `N` significant figures (`0` counts as `1`): `12345.6 -> 12300` at 3.
    SignificantFigures(u8),
}

/// A [`PrecisionMode`] per float type, `Full` by default.  Module-scope override-expressions
/// (override defaults, override-sized workgroups and arrays, and the constants they read) stay
/// exact: the pipeline evaluates them from the text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FloatPrecision {
    /// `f16` literals, rounded on their exact `f32` widening.
    pub f16: PrecisionMode,
    /// `f32` literals.
    pub f32: PrecisionMode,
    /// `f64` literals.
    pub f64: PrecisionMode,
}

impl FloatPrecision {
    /// `mode` for every float type.
    pub fn all(mode: PrecisionMode) -> Self {
        Self {
            f16: mode,
            f32: mode,
            f64: mode,
        }
    }
}

/// Optimization level: the pass bundle [`crate::passes::build_ir_passes`] builds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Profile {
    /// Const folding, dead-branch and dead-parameter removal, emit merging, renaming; no inlining
    /// or load dedup.
    Baseline,
    /// Adds inlining, load dedup and coalescing; mangles only when [`Config::mangle`] asks.
    Aggressive,
    /// [`Profile::Aggressive`] with larger multi-site inlining budgets, mangling on by default and,
    /// while mangling, repeated vector and matrix constants hoisted into shared `const`s.
    #[default]
    Max,
}

/// Opt-in per-pass diagnostics; while off, the pipeline renders no intermediate text and makes no
/// trace directory.
#[derive(Debug, Clone, Default)]
pub struct TraceConfig {
    /// Master switch for per-pass before/after dumps to disk.
    pub enabled: bool,
    /// Base directory for trace output; defaults to `./trace` when `None`.
    pub dump_dir: Option<PathBuf>,
    /// Re-validate the text after every pass and fail on an invalid one instead of rolling the
    /// pass back (CI mode).
    pub validate_each_pass: bool,
    /// Accept only the first N IR pass changes, then emit, so a wrong output bisects to one pass
    /// run (LLVM's `-opt-bisect-limit`); `None` runs to convergence.
    pub opt_bisect_limit: Option<u64>,
}

/// Top-level minification configuration.
#[derive(Debug, Clone)]
pub struct Config {
    /// Optimization profile.
    pub profile: Profile,
    /// Names kept from renaming and mangling, of any kind (globals, functions, constants,
    /// overrides, arguments, locals, struct types and members).
    pub preserve_symbols: Vec<String>,
    /// Keep every name a host may address by string: bound globals, overrides, and the struct
    /// types those globals reach with their members (entry points are never renamed, `@location`
    /// I/O binds by attribute).  The alternative is [`crate::name_map::NameMap`].
    pub preserve_interface: bool,
    /// Mangle override; `None` defers to the profile (only [`Profile::Max`] mangles by default).
    pub mangle: Option<bool>,
    /// Emit human-readable output with indentation and newlines.
    pub beautify: bool,
    /// Spaces per indentation level; honoured only when `beautify` is set.
    pub indent: u8,
    /// Float-literal rounding, per type.
    pub float_precision: FloatPrecision,
    /// Expression-node ceiling for cloning a helper into each of several call sites (a function
    /// called once is spliced whatever its size); `None` selects the profile default.
    pub max_inline_node_count: Option<usize>,
    /// Call-site ceiling for cloning a helper into its call sites; `None` selects the profile's.
    pub max_inline_call_sites: Option<usize>,
    /// Per-pass tracing and diagnostic settings.
    pub trace: TraceConfig,
    /// External declarations the host prepends to the output (e.g. a playground's bindings):
    /// parsed ahead of the source, their names kept and their declarations left out, so
    /// [preamble, output] is the valid shader.
    pub preamble: Option<String>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            profile: Profile::Max,
            preserve_symbols: Vec::new(),
            preserve_interface: false,
            mangle: None,
            beautify: false,
            indent: 2,
            float_precision: FloatPrecision::default(),
            max_inline_node_count: None,
            max_inline_call_sites: None,
            trace: TraceConfig::default(),
            preamble: None,
        }
    }
}

impl Config {
    /// Effective mangle setting.
    pub fn mangle(&self) -> bool {
        self.mangle.unwrap_or(self.profile == Profile::Max)
    }
}
