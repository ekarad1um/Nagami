//! Nagami CLI: arguments -> [`nagami::config::Config`] -> [`nagami::run`].
//!
//! Exit codes: `0` success (`--check`: nothing to change), `1` `--check` would change the input,
//! `2` any other failure, a bailout under `--strict-fallback` included.

#![cfg(feature = "cli")]

use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, ValueEnum};

/// `json`: one document on stdout, the source a field of it; diagnostics stay on stderr.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, ValueEnum)]
enum OutputFormat {
    #[default]
    Text,
    Json,
}

/// Mirror of [`nagami::config::Profile`] so the `clap` derives stay out of
/// the library's public surface.
#[derive(Debug, Clone, Copy, ValueEnum)]
enum CLIProfile {
    Baseline,
    Aggressive,
    Max,
}

impl From<CLIProfile> for nagami::config::Profile {
    fn from(value: CLIProfile) -> Self {
        match value {
            CLIProfile::Baseline => nagami::config::Profile::Baseline,
            CLIProfile::Aggressive => nagami::config::Profile::Aggressive,
            CLIProfile::Max => nagami::config::Profile::Max,
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "nagami",
    version,
    about = "Shrinks WGSL shaders via Naga IR optimization passes",
    long_about = "Nagami[n] - Naga + Minify. Shrinks WGSL shaders by lowering to Naga IR, running optimization passes, and emitting minimal valid WGSL."
)]
struct Args {
    #[arg(value_name = "INPUT", help = "Input path. Use '-' to read from stdin.")]
    input: PathBuf,

    #[arg(
        short = 'o',
        value_name = "OUTPUT",
        conflicts_with = "in_place",
        help = "Output path. Use '-' to write to stdout."
    )]
    output: Option<PathBuf>,

    #[arg(long, conflicts_with = "output", help = "Overwrite INPUT in place.")]
    in_place: bool,

    #[arg(short = 'p', long, value_enum, default_value_t = CLIProfile::Max)]
    profile: CLIProfile,

    #[arg(
        long = "preserve-symbol",
        value_name = "NAME",
        help = "Keep this symbol name unchanged (globals, functions, constants, overrides, struct types, struct members). Can be used multiple times."
    )]
    preserve_symbols: Vec<String>,

    #[arg(
        long,
        help = "Keep every name a host may address by string: bound globals, overrides, and the struct types they reach with their members (for hosts that re-reflect the shipped text; --name-map is the alternative)."
    )]
    preserve_interface: bool,

    #[arg(
        long,
        conflicts_with_all = ["output", "in_place", "trace", "trace_dir", "validate_each_pass", "name_map"],
        help = "Exit with status 1 if minification would change the input. \
                Read-only - no output, trace, or validation side effects."
    )]
    check: bool,

    #[arg(long, help = "Print minification stats to stderr.")]
    stats: bool,

    #[arg(
        short = 'q',
        long,
        conflicts_with = "stats",
        help = "Suppress the size summary; warnings still print."
    )]
    quiet: bool,

    #[arg(long, help = "Enable per-pass trace output.")]
    trace: bool,

    #[arg(
        long,
        value_name = "DIR",
        requires = "trace",
        help = "Directory for trace dumps (default: trace)."
    )]
    trace_dir: Option<PathBuf>,

    #[arg(
        long,
        help = "Re-validate emitted WGSL text after every pass and fail on an invalid one (instead of rolling the pass back)."
    )]
    validate_each_pass: bool,

    #[arg(
        long,
        value_name = "N",
        help = "Stop accepting IR pass changes after N, then emit."
    )]
    opt_bisect_limit: Option<u64>,

    #[arg(
        long,
        value_name = "FILE",
        help = "WGSL file with external declarations to prepend (excluded from output)."
    )]
    preamble: Option<PathBuf>,

    #[arg(
        long,
        value_name = "N",
        help = "Max expression node count for inlining a function (default: 48, aggressive: 24; baseline never inlines)."
    )]
    max_inline_node_count: Option<usize>,

    #[arg(
        long,
        value_name = "N",
        help = "Max call sites for inlining a function (default: 6, aggressive: 3; baseline never inlines)."
    )]
    max_inline_call_sites: Option<usize>,

    #[arg(
        long,
        overrides_with = "no_mangle",
        help = "Mangle struct types, struct members, and constant names (on by default)."
    )]
    mangle: bool,

    #[arg(
        long = "no-mangle",
        overrides_with = "mangle",
        help = "Disable mangling even when profile implies it."
    )]
    no_mangle: bool,

    #[arg(long, help = "Beautify the output with indentation and newlines.")]
    beautify: bool,

    #[arg(
        long,
        value_name = "N",
        default_value_t = 2,
        help = "Number of spaces per indentation level (default: 2)."
    )]
    indent: u8,

    #[arg(
        long,
        value_name = "N",
        conflicts_with = "sig_figs",
        help = "Round float literals to at most N decimal places (lossy; override declarations, workgroup sizes and module-scope initializers that read an override stay exact)."
    )]
    decimal_places: Option<u8>,

    #[arg(
        long,
        value_name = "N",
        help = "Round float literals to at most N significant figures (lossy; override declarations, workgroup sizes and module-scope initializers that read an override stay exact)."
    )]
    sig_figs: Option<u8>,

    #[arg(long, help = "Fail instead of shipping a text-only bailout.")]
    strict_fallback: bool,

    #[arg(
        long,
        value_name = "PATH",
        help = "Write the original -> final identifier map as JSON."
    )]
    name_map: Option<PathBuf>,

    #[arg(
        long,
        value_enum,
        default_value_t,
        help = "Stdout format: raw WGSL, or one JSON document with source, report, and name map."
    )]
    format: OutputFormat,
}

/// Clap rejects both flags together.
fn precision_from_cli(
    decimal_places: Option<u8>,
    sig_figs: Option<u8>,
) -> nagami::config::FloatPrecision {
    use nagami::config::{FloatPrecision, PrecisionMode};
    if let Some(p) = decimal_places {
        FloatPrecision::all(PrecisionMode::DecimalPlaces(p))
    } else if let Some(s) = sig_figs {
        FloatPrecision::all(PrecisionMode::SignificantFigures(s))
    } else {
        FloatPrecision::default()
    }
}

/// `Err` under `--strict-fallback`, else the warning.  A function for unit tests: `cargo test`
/// does not rebuild this binary, so a spawn test would run a stale one.
fn bailout_notice(bailout: Option<&str>, strict: bool) -> Result<Option<String>, String> {
    match bailout {
        None => Ok(None),
        Some(reason) if strict => Err(format!(
            "--strict-fallback: input would ship unoptimized: {reason}"
        )),
        Some(reason) => Ok(Some(format!(
            "warning: input shipped unoptimized: {reason}"
        ))),
    }
}

/// The warning for [`nagami::pipeline::Report::dropped_constants`], if any.
fn dropped_constants_notice(names: &[String]) -> Option<String> {
    (!names.is_empty()).then(|| {
        format!(
            "warning: abstract constants not declared in the output: {} (give each a type to \
             keep it)",
            names.join(", ")
        )
    })
}

/// The warning for a run the sweep cap cut short, once per run; a bisect limit's cut was asked
/// for.
fn convergence_notice(converged: bool, bisect_limit: Option<u64>) -> Option<String> {
    (!converged && bisect_limit.is_none()).then(|| {
        format!(
            "warning: passes did not converge in {} sweeps",
            nagami::pipeline::MAX_PIPELINE_SWEEPS
        )
    })
}

fn main() -> ExitCode {
    // Forward substitution builds expression trees as deep as the input's statement count and IR
    // walks recurse per level, so the main stack overflows (an abort) on long reassignment chains;
    // a lazily committed worker stack moves that cliff past any real shader.
    const WORKER_STACK_BYTES: usize = 256 * 1024 * 1024;
    match std::thread::Builder::new()
        .name("nagami".into())
        .stack_size(WORKER_STACK_BYTES)
        .spawn(cli_main)
    {
        Ok(worker) => match worker.join() {
            Ok(code) => code,
            // Unreachable under `panic = "abort"`, but defined if that changes.
            Err(_) => ExitCode::from(2),
        },
        Err(_) => cli_main(),
    }
}

fn cli_main() -> ExitCode {
    let args = Args::parse();
    let json = args.format == OutputFormat::Json;
    match run_cli(args) {
        Ok(code) => ExitCode::from(code),
        Err(err) => {
            eprintln!("{err}");
            // Every failure past argument parsing prints one document; one `nagami::run` did not
            // produce (a file the CLI could not read or write, `--strict-fallback`) takes the
            // nearest kind.
            if json {
                let err = match err.downcast::<nagami::error::Error>() {
                    Ok(err) => *err,
                    Err(err) if err.is::<StrictFallback>() => {
                        nagami::error::Error::Emit(err.to_string())
                    }
                    Err(err) => nagami::error::Error::Io(err.to_string()),
                };
                println!("{}", nagami::json::render_error(&err));
            }
            ExitCode::from(2)
        }
    }
}

/// `--strict-fallback` refusing a bailout, a type of its own so the JSON document files it as
/// `emit`, not `io`.
#[derive(Debug)]
struct StrictFallback(String);

impl std::fmt::Display for StrictFallback {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for StrictFallback {}

/// The exit code; hard failures are `Err`.
fn run_cli(args: Args) -> Result<u8, Box<dyn std::error::Error>> {
    if args.in_place && is_dash_path(&args.input) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "--in-place cannot be used with stdin input ('-')",
        )
        .into());
    }

    if let Some(preamble_path) = args.preamble.as_ref() {
        let dest: Option<&Path> = if args.in_place {
            Some(args.input.as_path())
        } else {
            args.output.as_deref().filter(|p| !is_dash_path(p))
        };
        if let Some(dest) = dest
            && same_file(dest, preamble_path)
        {
            let flag = if args.in_place {
                "--in-place"
            } else {
                "-o <output>"
            };
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "{flag} cannot write to the same file as --preamble \
                     (the rewrite would delete the preamble's declarations)"
                ),
            )
            .into());
        }
    }

    // Before any write, so a refusal leaves the disk untouched; a not-yet-created -o compares by
    // path.
    if let Some(map_path) = args.name_map.as_deref() {
        if is_dash_path(map_path) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "--name-map cannot write to stdout ('-'); use --format json, \
                 whose document embeds the map",
            )
            .into());
        }
        let hits = |other: &Path| same_file(map_path, other) || map_path == other;
        let clobbered = if hits(&args.input) && !is_dash_path(&args.input) {
            Some("the input")
        } else if args.preamble.as_deref().is_some_and(hits) {
            Some("the preamble")
        } else if args
            .output
            .as_deref()
            .filter(|p| !is_dash_path(p))
            .is_some_and(hits)
        {
            Some("the -o output")
        } else {
            None
        };
        if let Some(what) = clobbered {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("--name-map {} would overwrite {what}", map_path.display()),
            )
            .into());
        }
    }

    if args.format == OutputFormat::Json && args.output.as_deref().is_some_and(is_dash_path) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "-o - conflicts with --format json: stdout carries the JSON document",
        )
        .into());
    }

    let input = read_input(&args.input)
        .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", args.input.display())))?;

    let preamble =
        if let Some(preamble_path) = &args.preamble {
            Some(fs::read_to_string(preamble_path).map_err(|e| {
                io::Error::new(e.kind(), format!("{}: {e}", preamble_path.display()))
            })?)
        } else {
            None
        };

    let config = nagami::config::Config {
        profile: args.profile.into(),
        preserve_symbols: args.preserve_symbols,
        preserve_interface: args.preserve_interface,
        mangle: match (args.mangle, args.no_mangle) {
            (true, _) => Some(true),
            (_, true) => Some(false),
            _ => None,
        },
        beautify: args.beautify,
        indent: args.indent,
        float_precision: precision_from_cli(args.decimal_places, args.sig_figs),
        max_inline_node_count: args.max_inline_node_count,
        max_inline_call_sites: args.max_inline_call_sites,
        trace: nagami::config::TraceConfig {
            enabled: args.trace,
            dump_dir: args.trace_dir,
            validate_each_pass: args.validate_each_pass,
            opt_bisect_limit: args.opt_bisect_limit,
        },
        preamble,
    };

    let output = nagami::run(&input, &config)?;
    let changed = output.source != input;

    // Not gated on --quiet, which silences only the success summary.
    match bailout_notice(output.report.bailout.as_deref(), args.strict_fallback) {
        Err(reason) => return Err(StrictFallback(reason).into()),
        Ok(Some(warning)) => eprintln!("{warning}"),
        Ok(None) => {}
    }
    if let Some(reason) = output.report.fallback.as_deref() {
        eprintln!("warning: {reason}; naga's writer printed the output");
    }
    if let Some(warning) = dropped_constants_notice(&output.report.dropped_constants) {
        eprintln!("{warning}");
    }
    if let Some(warning) =
        convergence_notice(output.report.converged, config.trace.opt_bisect_limit)
    {
        eprintln!("{warning}");
    }

    if args.check {
        if args.format == OutputFormat::Json {
            write_json(&output)?;
        }
        if args.stats {
            print_summary(&output.report);
        }
        return Ok(u8::from(changed));
    }

    // Before the shader, so an auxiliary-write failure leaves the user's
    // files untouched.
    if let Some(path) = args.name_map.as_deref() {
        fs::write(
            path,
            nagami::json::render_name_map(output.name_map.as_ref()),
        )
        .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
    }

    if args.in_place {
        write_atomic(&args.input, &output.source)
            .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", args.input.display())))?;
    } else if let Some(path) = args.output.as_deref() {
        // `-o` onto the input writes atomically like --in-place; `-o -` errors carry no path.
        let r = if !is_dash_path(path) && same_file(path, &args.input) {
            write_atomic(path, &output.source)
        } else {
            write_output(path, &output.source)
        };
        if is_dash_path(path) {
            r?;
        } else {
            r.map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
        }
    } else if args.format == OutputFormat::Text {
        write_output(Path::new("-"), &output.source)?;
    }

    if args.format == OutputFormat::Json {
        write_json(&output)?;
    }
    // `--stats` is explicit; the implicit summary rides only a text run with `-o` or
    // `--in-place`.
    let show_summary = args.stats
        || (args.format == OutputFormat::Text
            && !args.quiet
            && (args.in_place || args.output.is_some()));
    if show_summary {
        print_summary(&output.report);
    }

    Ok(0)
}

/// Through [`write_output`], so a closed pipe is an I/O error, not a `println!` panic.
fn write_json(output: &nagami::Output) -> Result<(), io::Error> {
    let mut document = nagami::json::render_output(output);
    document.push('\n');
    write_output(Path::new("-"), &document)
}

fn is_dash_path(path: &Path) -> bool {
    path == Path::new("-")
}

/// Device and inode on Unix (hard links included), canonical paths elsewhere; `false` when either
/// path cannot be stat-ed, so a not-yet-created output never matches.
fn same_file(a: &Path, b: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        match (fs::metadata(a), fs::metadata(b)) {
            (Ok(ma), Ok(mb)) => ma.dev() == mb.dev() && ma.ino() == mb.ino(),
            _ => false,
        }
    }
    #[cfg(not(unix))]
    {
        match (fs::canonicalize(a), fs::canonicalize(b)) {
            (Ok(ca), Ok(cb)) => ca == cb,
            _ => false,
        }
    }
}

fn read_input(path: &Path) -> Result<String, io::Error> {
    if is_dash_path(path) {
        let mut buffer = String::new();
        io::stdin().read_to_string(&mut buffer)?;
        Ok(buffer)
    } else {
        fs::read_to_string(path)
    }
}

/// Flushes stdout so short runs are not truncated at process exit.
fn write_output(path: &Path, content: &str) -> Result<(), io::Error> {
    if is_dash_path(path) {
        let mut stdout = io::stdout().lock();
        stdout.write_all(content.as_bytes())?;
        stdout.flush()?;
        Ok(())
    } else {
        fs::write(path, content)
    }
}

/// A sibling temp file renamed over `path` (`MoveFileEx(REPLACE_EXISTING)` on Windows), so the
/// destination holds the old or the new contents; no non-atomic fallback, which would clobber the
/// input on the very failures (ENOSPC, EACCES, ENOTSUP) this defends against.  The temp name
/// (pid, nanos) is opened `create_new`, so concurrent runs cannot collide.
fn write_atomic(path: &Path, content: &str) -> Result<(), io::Error> {
    // Through a symlink the real shader is what changes, not the link, and
    // the temp lands beside it (`rename` needs one filesystem).
    let path = &fs::canonicalize(path)?;
    let dir = path.parent().filter(|p| !p.as_os_str().is_empty());
    let file_name = path
        .file_name()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "path has no file name"))?;
    let pid = std::process::id();
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let mut tmp_name = file_name.to_os_string();
    tmp_name.push(format!(".nagami-tmp-{pid}-{stamp}"));
    let tmp_path: PathBuf = match dir {
        Some(d) => d.join(&tmp_name),
        None => PathBuf::from(&tmp_name),
    };

    // The handle is dropped before rename (Windows cannot unlink an open
    // source); the closure routes every error path through one temp-file
    // cleanup.
    let result: io::Result<()> = (|| {
        {
            let mut file = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp_path)?;
            file.write_all(content.as_bytes())?;
            // Page-cache writes succeed on a full device: ENOSPC surfaces only here, before the
            // rename.
            file.sync_all()?;
        }
        // `create_new` used the default mode; the destination's permissions
        // carry over so `--in-place` keeps a private shader private.
        fs::set_permissions(&tmp_path, fs::metadata(path)?.permissions())?;
        fs::rename(&tmp_path, path)
    })();
    if result.is_err() {
        // Ignored when the temp was never created or already renamed.
        let _ = fs::remove_file(&tmp_path);
    }
    result
}

fn print_summary(report: &nagami::pipeline::Report) {
    let input = report.input_bytes;
    let output = report.output_bytes;
    let passes = report.pass_reports.len();

    if output <= input {
        let saved = input - output;
        let pct = if input == 0 {
            0.0
        } else {
            (saved as f64 / input as f64) * 100.0
        };
        eprintln!(
            "Minified: {} -> {} bytes (saved {} bytes, {:.2}% smaller, {} passes)",
            input, output, saved, pct, passes
        );
    } else {
        let growth = output - input;
        let pct = if input == 0 {
            0.0
        } else {
            (growth as f64 / input as f64) * 100.0
        };
        eprintln!(
            "Minified: {} -> {} bytes (grew by {} bytes, +{:.2}%, {} passes)",
            input, output, growth, pct, passes
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    #[test]
    fn dropped_constants_are_named_in_one_warning() {
        assert_eq!(dropped_constants_notice(&[]), None);
        let warning = dropped_constants_notice(&["TWO_PI".to_owned(), "SEGMENTS".to_owned()])
            .expect("a dropped constant must be announced");
        assert!(warning.starts_with("warning: "), "{warning}");
        assert!(warning.contains(": TWO_PI, SEGMENTS ("), "{warning}");
        assert!(warning.contains("give each a type"), "{warning}");
    }

    #[test]
    fn non_convergence_warns_once_unless_bisected() {
        assert_eq!(convergence_notice(true, None), None);
        assert_eq!(convergence_notice(false, Some(3)), None);
        let warning = convergence_notice(false, None).expect("a capped run must be announced");
        assert!(
            warning.starts_with("warning: passes did not converge"),
            "{warning}"
        );
    }

    #[test]
    fn strict_fallback_escalates_a_bailout_that_otherwise_only_warns() {
        assert!(matches!(bailout_notice(None, false), Ok(None)));
        assert!(matches!(bailout_notice(None, true), Ok(None)));

        let warning = bailout_notice(Some("naga cannot parse the input"), false)
            .expect("the default must not fail the run")
            .expect("a bailout must still be announced");
        assert!(
            warning.starts_with("warning: input shipped unoptimized: "),
            "{warning}"
        );
        assert!(warning.contains("naga cannot parse the input"));

        let err = bailout_notice(Some("naga cannot parse the input"), true)
            .expect_err("--strict-fallback must escalate");
        assert!(err.contains("--strict-fallback"), "{err}");
        assert!(
            err.contains("naga cannot parse the input"),
            "the reason must survive into the error: {err}"
        );
    }

    /// Arg-name drift in `conflicts_with` / `requires` otherwise panics only when a user hits it.
    #[test]
    fn args_command_definition_is_internally_consistent() {
        Args::command().debug_assert();
    }

    #[test]
    fn precision_from_cli_maps_flags_to_modes() {
        use nagami::config::{FloatPrecision, PrecisionMode};
        assert_eq!(
            precision_from_cli(Some(3), None),
            FloatPrecision::all(PrecisionMode::DecimalPlaces(3))
        );
        assert_eq!(
            precision_from_cli(None, Some(2)),
            FloatPrecision::all(PrecisionMode::SignificantFigures(2))
        );
        assert_eq!(precision_from_cli(None, None), FloatPrecision::default());
    }
}
