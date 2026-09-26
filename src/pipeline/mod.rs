//! Pipeline driver: the [`Pass`] trait, the convergence loop, and the per-pass bookkeeping
//! (validation, rollback, trace dumps, [`PassReport`]).

use std::path::PathBuf;
#[cfg(not(target_arch = "wasm32"))]
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::config::Config;
use crate::error::Error;
use crate::interface::Interface;
use crate::io;

mod context;
mod report;

pub use context::{AnalysisCache, ModuleInfoCell, PassContext, Rendered, TailRender};
pub use report::{PassReport, Report};

/// Hard cap on sweeps; real pipelines converge well under it. A run it cuts short reports
/// [`Report::converged`] `false`.
pub const MAX_PIPELINE_SWEEPS: usize = 16;

/// An IR optimization pass that mutates a naga module in place.
pub trait Pass {
    /// Short identifier for reports and trace file names; one name means one configuration,
    /// which the late ring's inherited clean state relies on.
    fn name(&self) -> &'static str;
    /// Runs against `module`; `Ok(true)` iff it changed it.  The driver may skip validating and
    /// normalizing behind `Ok(false)` and re-running a pass on an input it left unchanged, and
    /// replays accepted passes after a rollback, so a pass must be a deterministic function of the
    /// module and touch neither it nor the name log while returning `Ok(false)`.
    fn run(&mut self, module: &mut naga::Module, ctx: &PassContext<'_>) -> Result<bool, Error>;

    /// Whether this pass's changes keep the canonical form (`crate::passes::normalize` would
    /// remove nothing), so the driver skips normalizing behind it: they touch no operand
    /// compaction traces, no name it roots a declaration by (a preserved one, an override's), and
    /// no local's last reference.
    fn keeps_canonical_form(&self) -> bool {
        false
    }

    /// Whether this pass's changes touch only names of constants, overrides, globals, functions,
    /// arguments and locals (never an entry point's or a type's), which neither naga's analysis
    /// nor the shared analyses read, so the driver keeps both across it.
    fn renames_only(&self) -> bool {
        false
    }
}

/// naga's WGSL text for `module` under an `info` already computed; a stale `info` panics in the
/// backend (out-of-bounds arena indexing).
fn emit_wgsl_with_info(
    module: &naga::Module,
    info: &naga::valid::ModuleInfo,
) -> Result<String, Error> {
    if crate::module_needs_naga_baseline_skip(module) {
        return Ok("// (naga WGSL backend skipped: unsupported emit)\n".to_string());
    }
    // Catches a module left invalid, not an `info` whose arena view is stale.
    debug_assert!(
        io::validate_module(module).is_ok(),
        "emit_wgsl_with_info called with a stale ModuleInfo: module no longer validates"
    );
    naga::back::wgsl::write_string(module, info, naga::back::wgsl::WriterFlags::empty())
        .map_err(|e| Error::Emit(e.to_string()))
}

// MARK: Driver

#[derive(Clone, Copy, PartialEq, Eq)]
enum Sweeps {
    /// Until no pass reports a change, capped at `MAX_PIPELINE_SWEEPS` (reported as
    /// non-convergence).
    ToFixedPoint,
    /// For a list whose passes reach their fixed point in one application and price against the
    /// converged module.
    Once,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Validation {
    /// After every declared change, a failure rolling that pass back on the spot: trace and CI
    /// runs, whose per-pass text needs the info, and the re-run locating a lazy run's failure.
    PerPass,
    /// When a pass reads the info, and once at the end; a failure cannot name the pass at fault,
    /// so the pipeline re-runs per pass from a backup.
    Lazy,
}

struct Stages<'p> {
    ring: &'p mut [Box<dyn Pass>],
    late: &'p mut [Box<dyn Pass>],
    tail: &'p mut [Box<dyn Pass>],
}

#[derive(Clone, Copy)]
struct Shared<'a> {
    cell: &'a ModuleInfoCell,
    name_log: &'a std::cell::RefCell<crate::name_map::NameLog>,
    tail: &'a TailRender,
    analyses: &'a AnalysisCache,
    /// Accepted changes so far, across the stages of one run: the bisect limit counts them all.
    version: &'a std::cell::Cell<u64>,
}

/// Runs the IR pipeline: [`crate::passes::build_ir_passes`] to a fixed point,
/// [`crate::passes::build_late_passes`] to its own, then [`crate::passes::build_tail_passes`]
/// once.  `info` must describe `module` as passed in; the returned info describes it as
/// returned, so a caller never validates the same state twice.
pub fn run_ir_passes(
    module: &mut naga::Module,
    info: naga::valid::ModuleInfo,
    config: &Config,
    report: &mut Report,
    preamble_names: std::collections::HashSet<String>,
) -> Result<Converged, Error> {
    let tail = TailRender {
        preamble_names,
        ..TailRender::default()
    };
    let mut ring = crate::passes::build_ir_passes(config);
    let mut late = crate::passes::build_late_passes(config);
    let mut tail_passes = crate::passes::build_tail_passes(config);
    run_lists(
        module,
        info,
        config,
        report,
        &tail,
        &mut Stages {
            ring: &mut ring,
            late: &mut late,
            tail: &mut tail_passes,
        },
    )
}

/// [`run_ir_passes`] over explicit pass lists, validating per pass under trace or
/// `validate_each_pass` and lazily otherwise.  A lazy run that meets an invalid module is
/// discarded and redone per pass from a backup, which reports and rolls back the pass at fault:
/// the lazy run has no observable outcome of its own.
fn run_lists(
    module: &mut naga::Module,
    info: naga::valid::ModuleInfo,
    config: &Config,
    report: &mut Report,
    tail: &TailRender,
    stages: &mut Stages<'_>,
) -> Result<Converged, Error> {
    // Of the input's `named_expressions` only the pins stay (`crate::pins`): compaction roots a
    // named value, so a dead one would keep its slot as long as its name and every pass
    // replacing an expression would have to retire it; a pin is a root a static access needs,
    // and no pass replaces a bare `GlobalVariable`.
    let globals = &module.global_variables;
    crate::ir::visit::for_each_function_mut(
        &mut module.functions,
        &mut module.entry_points,
        &mut |f| crate::pins::retain(globals, f),
    );
    let name_log = std::cell::RefCell::new(crate::name_map::NameLog::default());
    let analyses = AnalysisCache::default();
    let version = std::cell::Cell::new(0u64);
    let per_pass = config.trace.enabled || config.trace.validate_each_pass;
    let mut cell = ModuleInfoCell::new(info);
    if !per_pass {
        let backup = module.clone();
        let reports = report.pass_reports.len();
        let converged = report.converged;
        let sweeps = report.sweeps;
        let shared = Shared {
            cell: &cell,
            name_log: &name_log,
            tail,
            analyses: &analyses,
            version: &version,
        };
        match run_stages(module, config, report, shared, stages, Validation::Lazy) {
            Err(_) if cell.failed() => {}
            outcome => {
                let info = outcome?;
                return Ok(Converged {
                    name_log: name_log.into_inner(),
                    info,
                    render: tail.render.take(),
                });
            }
        }
        // Back to the pre-run state: the report entries, renames and tail render were the
        // discarded run's.
        *module = backup;
        *name_log.borrow_mut() = crate::name_map::NameLog::default();
        report.pass_reports.truncate(reports);
        report.converged = converged;
        report.sweeps = sweeps;
        *tail.render.borrow_mut() = None;
        analyses.clear();
        version.set(0);
        cell = ModuleInfoCell::new(io::validate_module(module)?);
    }
    let shared = Shared {
        cell: &cell,
        name_log: &name_log,
        tail,
        analyses: &analyses,
        version: &version,
    };
    let info = run_stages(module, config, report, shared, stages, Validation::PerPass)?;
    Ok(Converged {
        name_log: name_log.into_inner(),
        info,
        render: tail.render.take(),
    })
}

fn run_stages(
    module: &mut naga::Module,
    config: &Config,
    report: &mut Report,
    shared: Shared<'_>,
    stages: &mut Stages<'_>,
    validation: Validation,
) -> Result<naga::valid::ModuleInfo, Error> {
    let ring_clean = run_ir_passes_with(
        module,
        config,
        report,
        stages.ring,
        shared,
        Sweeps::ToFixedPoint,
        validation,
        Entry::Normalize,
    )?;
    if !stages.late.is_empty() {
        // A pass the ring left clean at the current version is clean in the late ring too,
        // passes being deterministic in the module.
        let clean = inherit_clean(stages.ring, &ring_clean, stages.late);
        run_ir_passes_with(
            module,
            config,
            report,
            stages.late,
            shared,
            Sweeps::ToFixedPoint,
            validation,
            Entry::Canonical(clean),
        )?;
    }
    if !stages.tail.is_empty() {
        // Nothing known: the tail's rename shares the ring's pass name, not its weighing.
        run_ir_passes_with(
            module,
            config,
            report,
            stages.tail,
            shared,
            Sweeps::Once,
            validation,
            Entry::Canonical(vec![None; stages.tail.len()]),
        )?;
    }
    shared.cell.take_or_validate(module)
}

enum Entry {
    /// As handed to the pipeline: normalized before the first pass.
    Normalize,
    /// As an earlier list left it, canonical already, with the version at which each pass of
    /// the list is known clean (`None` where unknown).
    Canonical(Vec<Option<u64>>),
}

/// The late ring's clean state from the ring's: `late` is `ring` with passes inserted, both
/// built by `passes::ring`, so each late pass is the next ring pass, configured alike, or one
/// the ring never ran.
fn inherit_clean(
    ring: &[Box<dyn Pass>],
    ring_clean: &[Option<u64>],
    late: &[Box<dyn Pass>],
) -> Vec<Option<u64>> {
    let mut next = 0;
    late.iter()
        .map(|pass| {
            if ring.get(next).is_some_and(|r| r.name() == pass.name()) {
                next += 1;
                ring_clean[next - 1]
            } else {
                None
            }
        })
        .collect()
}

/// What [`run_ir_passes`] returns beside the module.
pub struct Converged {
    /// The module-scope renames, for the name map.
    pub name_log: crate::name_map::NameLog,
    /// Validation info describing the module as returned.
    pub info: naga::valid::ModuleInfo,
    /// The tail's render, if any, for the emission that ships.
    pub render: Option<Rendered>,
}

/// A hash of the module's `Debug` rendering, the under-reporting check's oracle; debug builds
/// only, since it links every naga `Debug` impl.
#[cfg(debug_assertions)]
fn module_fingerprint(module: &naga::Module) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    format!("{module:?}").hash(&mut hasher);
    hasher.finish()
}

/// One pass list's sweeps; returns the version at which each pass was last clean.
#[allow(clippy::too_many_arguments)]
fn run_ir_passes_with(
    module: &mut naga::Module,
    config: &Config,
    report: &mut Report,
    passes: &mut [Box<dyn Pass>],
    shared: Shared<'_>,
    sweep_policy: Sweeps,
    validation: Validation,
    entry: Entry,
) -> Result<Vec<Option<u64>>, Error> {
    let Shared {
        cell,
        name_log,
        tail,
        analyses,
        version,
    } = shared;
    let trace_run_dir = prepare_trace_dir(config)?;
    let mut sweeps = 0usize;
    let trace_enabled = config.trace.enabled;
    let needs_text_validation = config.trace.validate_each_pass;
    // CI mode holds every pass to the host interface the run entered with; the plain path
    // checks it once, on the shipped text.
    let entry_interface = needs_text_validation
        .then(|| Interface::of(module, crate::interface::Options::from_config(config)));
    // Trace / CI runs report every pass; the plain path skips idle ones.
    let full_fidelity = trace_enabled || needs_text_validation;
    let lazy = validation == Validation::Lazy;
    debug_assert!(
        !(lazy && full_fidelity),
        "per-pass text needs per-pass info"
    );
    let preserved = |name: &str| config.preserve_symbols.iter().any(|p| p == name);
    let normalize = Normalize {
        preserved: &preserved,
        lazy,
        trace_run_dir: trace_run_dir.as_deref(),
        interface: entry_interface.as_ref(),
    };
    // `clean_at[i]`: the version at which pass `i` last contributed nothing (no change, or
    // rejected); passes being deterministic, one clean at the current version is skipped.
    let mut clean_at = match entry {
        Entry::Normalize => {
            normalize.step(module, config, report, shared, None, "entry")?;
            vec![None; passes.len()]
        }
        Entry::Canonical(clean) => {
            debug_assert!(
                !crate::passes::normalize(&mut module.clone(), &preserved),
                "a later stage entered a module with something to cull"
            );
            clean
        }
    };
    debug_assert_eq!(clean_at.len(), passes.len());

    // Rollback state, taken once: the module and name log (a stale log would report renames the
    // shipped names lack) before the first pass this list runs, then every accepted pass, in
    // order.  A failure restores it and replays exactly those; a rejected pass never joins, so a
    // second failure cannot resurrect the first one's output.  Not under `validate_each_pass`,
    // where a failure is an `Err`, nor lazy validation, whose failure redoes the pipeline.
    let mut backup: Option<(naga::Module, crate::name_map::NameLog)> = None;
    let mut accepted: Vec<usize> = Vec::new();

    'sweeps: loop {
        let mut any_changed = false;

        for i in 0..passes.len() {
            // The sweep the bisect limit cuts short still counts, and the cut is no fixed point.
            if config
                .trace
                .opt_bisect_limit
                .is_some_and(|limit| version.get() >= limit)
            {
                sweeps += 1;
                report.converged = false;
                break 'sweeps;
            }
            if !full_fidelity && clean_at[i] == Some(version.get()) {
                continue;
            }
            if !lazy && backup.is_none() && !needs_text_validation {
                backup = Some((module.clone(), name_log.borrow().clone()));
            }

            let before_text = if trace_enabled {
                Some(emit_wgsl_with_info(module, &*cell.get(module)?)?)
            } else {
                None
            };
            let before_bytes = before_text.as_ref().map(|text| text.len());

            #[cfg(not(target_arch = "wasm32"))]
            let start = Instant::now();

            // The replay and the `clean_at` skip rest on "no declared change, no change", and
            // `changed_by_text` cannot see an orphaned expression, so debug builds hash the IR.
            #[cfg(debug_assertions)]
            let fingerprint_before = module_fingerprint(module);
            let declared_changed = passes[i].run(
                module,
                &PassContext {
                    config,
                    info: cell,
                    name_log: Some(name_log),
                    tail: Some(tail),
                    analyses,
                },
            )?;
            // A pass may swallow the error a failed lazy validation returned it; the cell
            // remembers, and the run stops rather than pile passes onto an invalid module.
            if cell.failed() {
                return Err(Error::Validation(format!(
                    "pass '{}' read an invalid module",
                    passes[i].name()
                )));
            }
            #[cfg(debug_assertions)]
            debug_assert!(
                declared_changed || module_fingerprint(module) == fingerprint_before,
                "pass '{}' under-reports: the IR changed but it returned Ok(false)",
                passes[i].name()
            );
            #[cfg(not(target_arch = "wasm32"))]
            let duration_us = start.elapsed().as_micros() as u64;
            #[cfg(target_arch = "wasm32")]
            let duration_us = 0u64;
            let mut validation_ok = true;
            let mut rolled_back = false;

            if lazy {
                if declared_changed {
                    if !passes[i].renames_only() {
                        cell.invalidate();
                        analyses.clear();
                    }
                    version.set(version.get() + 1);
                }
            } else if declared_changed || needs_text_validation {
                // Without a declared change only CI mode re-validates: the module is the state
                // the last validation blessed.
                match io::validate_module(module) {
                    Ok(info) => {
                        if let Some(interface) = &entry_interface
                            && let Err(e) = interface.check(module)
                        {
                            return Err(Error::Validation(format!(
                                "pass '{}' {e}",
                                passes[i].name()
                            )));
                        }
                        cell.set(info);
                        if declared_changed {
                            analyses.clear();
                            version.set(version.get() + 1);
                            accepted.push(i);
                        }
                    }
                    Err(e) => {
                        if needs_text_validation {
                            return Err(Error::Validation(format!(
                                "pass '{}' produced invalid IR: {}",
                                passes[i].name(),
                                e
                            )));
                        }
                        eprintln!(
                            "warning: pass '{}' produced invalid IR, rolled back: {}",
                            passes[i].name(),
                            e
                        );
                        // Re-validating behind every replayed pass hands each the info of
                        // the state it first ran on, and turns a `Pass` contract breach into
                        // an error instead of a stale `info` the backend indexes out of bounds.
                        let (saved_module, saved_log) = backup
                            .as_ref()
                            .expect("backup is taken whenever validate_each_pass is off");
                        *module = saved_module.clone();
                        *name_log.borrow_mut() = saved_log.clone();
                        analyses.clear();
                        cell.set(io::validate_module(module)?);
                        for &earlier in &accepted {
                            passes[earlier].run(
                                module,
                                &PassContext {
                                    config,
                                    info: cell,
                                    name_log: Some(name_log),
                                    tail: Some(tail),
                                    analyses,
                                },
                            )?;
                            crate::passes::normalize(module, &preserved);
                            analyses.clear();
                            cell.set(io::validate_module(module)?);
                        }
                        validation_ok = false;
                        rolled_back = true;
                    }
                }
            }
            if !declared_changed || rolled_back {
                clean_at[i] = Some(version.get());
            }

            let after_text = if rolled_back {
                // Pre-pass state again: the before text is the after text.
                if trace_enabled {
                    before_text.clone()
                } else {
                    None
                }
            } else if full_fidelity {
                Some(emit_wgsl_with_info(module, &*cell.get(module)?)?)
            } else {
                None
            };
            let after_bytes = after_text.as_ref().map(|text| text.len());

            let changed_by_text = match (before_text.as_ref(), after_text.as_ref()) {
                (Some(before), Some(after)) => before != after,
                _ => false,
            };
            // Convergence follows the declarations alone: `changed_by_text` exists only under
            // `--trace`, which must not change the sweep count.
            any_changed |= !rolled_back && declared_changed;
            #[cfg(debug_assertions)]
            if trace_enabled && !rolled_back && !declared_changed {
                debug_assert!(
                    !changed_by_text,
                    "pass '{}' under-reports: emitted text changed but it returned Ok(false)",
                    passes[i].name()
                );
            }
            let changed = !rolled_back && (declared_changed || changed_by_text);
            finish_step(
                config,
                report,
                trace_run_dir.as_deref(),
                module,
                &format!("pass '{}'", passes[i].name()),
                PassReport {
                    pass_name: passes[i].name().to_string(),
                    before_bytes,
                    after_bytes,
                    changed,
                    duration_us,
                    validation_ok,
                    text_validation_ok: None,
                    rolled_back,
                },
                before_text.as_deref(),
                after_text.as_deref(),
            )?;

            if declared_changed && !rolled_back {
                if passes[i].keeps_canonical_form() {
                    debug_assert!(
                        !crate::passes::normalize(&mut module.clone(), &preserved),
                        "pass '{}' claims the canonical form but left something to cull",
                        passes[i].name()
                    );
                } else {
                    normalize.step(module, config, report, shared, after_text, passes[i].name())?;
                }
            }
        }

        sweeps += 1;
        if sweep_policy == Sweeps::Once {
            return Ok(clean_at);
        }
        if !any_changed || sweeps >= MAX_PIPELINE_SWEEPS {
            if sweeps >= MAX_PIPELINE_SWEEPS && any_changed {
                // An invalid module can keep a lazy run busy to the cap; the per-pass re-run
                // judges that, not this warning.
                if lazy {
                    drop(cell.get(module)?);
                }
                report.converged = false;
                if config.trace.validate_each_pass {
                    // The sweep count lands first: the report is observable on `Err` too.
                    report.sweeps += sweeps;
                    return Err(Error::Validation(format!(
                        "passes did not converge in {MAX_PIPELINE_SWEEPS} sweeps"
                    )));
                }
            }
            break;
        }
    }

    report.sweeps += sweeps;
    Ok(clean_at)
}

/// The driver's normalization ([`crate::passes::normalize`]), before a list's first pass and
/// behind every accepted change that may leave the canonical form, so no pass reads another's
/// orphans.  Part of the change it follows: the version, the bisect count and the replay list
/// never see it (a replay re-normalizes behind each pass it re-runs).
struct Normalize<'a> {
    preserved: &'a dyn Fn(&str) -> bool,
    lazy: bool,
    trace_run_dir: Option<&'a std::path::Path>,
    /// CI mode: the interface the run entered with, held to behind every step.
    interface: Option<&'a Interface>,
}

impl Normalize<'_> {
    /// Normalizes `module` behind `after` (a pass name, or `entry`), reporting a `normalize`
    /// step only when it removed something; `before_text` is the triggering pass's after text.
    /// Under per-pass validation an invalid result is an `Err`, a defect of the normalization
    /// itself that no rollback can mend.
    fn step(
        &self,
        module: &mut naga::Module,
        config: &Config,
        report: &mut Report,
        shared: Shared<'_>,
        before_text: Option<String>,
        after: &str,
    ) -> Result<(), Error> {
        let Shared { cell, analyses, .. } = shared;
        let trace_enabled = config.trace.enabled;
        let before_text = match before_text {
            None if trace_enabled => Some(emit_wgsl_with_info(module, &*cell.get(module)?)?),
            text => text,
        };
        #[cfg(not(target_arch = "wasm32"))]
        let start = Instant::now();
        if !crate::passes::normalize(module, self.preserved) {
            return Ok(());
        }
        #[cfg(not(target_arch = "wasm32"))]
        let duration_us = start.elapsed().as_micros() as u64;
        #[cfg(target_arch = "wasm32")]
        let duration_us = 0u64;
        analyses.clear();
        if self.lazy {
            cell.invalidate();
        } else {
            match io::validate_module(module) {
                Ok(info) => {
                    if let Some(interface) = self.interface
                        && let Err(e) = interface.check(module)
                    {
                        return Err(Error::Validation(format!(
                            "normalization after '{after}' {e}"
                        )));
                    }
                    cell.set(info);
                }
                Err(e) => {
                    return Err(Error::Validation(format!(
                        "normalization after '{after}' produced invalid IR: {e}"
                    )));
                }
            }
        }
        let after_text = if trace_enabled || config.trace.validate_each_pass {
            Some(emit_wgsl_with_info(module, &*cell.get(module)?)?)
        } else {
            None
        };
        finish_step(
            config,
            report,
            self.trace_run_dir,
            module,
            &format!("normalization after '{after}'"),
            PassReport {
                pass_name: "normalize".to_string(),
                before_bytes: before_text.as_ref().map(|text| text.len()),
                after_bytes: after_text.as_ref().map(|text| text.len()),
                changed: true,
                duration_us,
                validation_ok: true,
                text_validation_ok: None,
                rolled_back: false,
            },
            before_text.as_deref(),
            after_text.as_deref(),
        )
    }
}

/// The bookkeeping behind one step, a pass's or the normalization's: the text verdict under
/// `validate_each_pass` (`label` names the step in a failure; a rolled-back step and a
/// baseline-skipped module, whose placeholder re-parses as an empty module, have none), then
/// the report entry, dumped where the run traces.
#[allow(clippy::too_many_arguments)]
fn finish_step(
    config: &Config,
    report: &mut Report,
    trace_run_dir: Option<&std::path::Path>,
    module: &naga::Module,
    label: &str,
    mut step: PassReport,
    before_text: Option<&str>,
    after_text: Option<&str>,
) -> Result<(), Error> {
    if config.trace.validate_each_pass
        && !step.rolled_back
        && !crate::module_needs_naga_baseline_skip(module)
    {
        let verdict = io::validate_wgsl_text(
            after_text.expect("after text must be available for text validation"),
        );
        step.text_validation_ok = Some(verdict.is_ok());
        if let Err(e) = verdict {
            return Err(Error::Validation(format!(
                "{label} produced invalid WGSL text: {e}"
            )));
        }
    }
    if let Some(run_dir) = trace_run_dir {
        dump_trace_step(
            run_dir,
            report.pass_reports.len(),
            before_text.expect("before text must be available when tracing"),
            after_text.expect("after text must be available when tracing"),
            &step,
        )?;
    }
    report.pass_reports.push(step);
    Ok(())
}

// MARK: Trace directory allocation

/// `None` when tracing is off or on wasm (no filesystem); otherwise a
/// fresh `<base>/run-{stamp}[-suffix]`.
fn prepare_trace_dir(config: &Config) -> Result<Option<PathBuf>, Error> {
    if !config.trace.enabled {
        return Ok(None);
    }

    #[cfg(target_arch = "wasm32")]
    {
        let _ = config;
        Ok(None)
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let base = config
            .trace
            .dump_dir
            .clone()
            .unwrap_or_else(|| PathBuf::from("trace"));
        std::fs::create_dir_all(&base)?;
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|e| Error::Io(e.to_string()))?
            .as_millis();
        Ok(Some(allocate_trace_run_dir(&base, stamp)?))
    }
}

/// Claims `run-{stamp}[-suffix]` under `base` through `create_dir`, not `create_dir_all`:
/// callers agreeing on a stamp get `AlreadyExists` and move to the next suffix, with no
/// check-then-act race.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn allocate_trace_run_dir(
    base: &std::path::Path,
    stamp: u128,
) -> Result<PathBuf, Error> {
    const MAX_SUFFIX_TRIES: u32 = 10_000;
    for suffix in 0..MAX_SUFFIX_TRIES {
        let candidate = if suffix == 0 {
            base.join(format!("run-{stamp}"))
        } else {
            base.join(format!("run-{stamp}-{suffix}"))
        };
        match std::fs::create_dir(&candidate) {
            Ok(()) => return Ok(candidate),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    }
    Err(Error::Io(format!(
        "failed to allocate trace run directory under {base:?} after {MAX_SUFFIX_TRIES} tries",
    )))
}

/// Write one `step-NNN-<pass>/` directory (`before.wgsl`, `after.wgsl`,
/// `meta.txt`) under `run_dir`; a no-op on wasm.
fn dump_trace_step(
    run_dir: &std::path::Path,
    step_index: usize,
    before_text: &str,
    after_text: &str,
    report: &PassReport,
) -> Result<(), Error> {
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (run_dir, step_index, before_text, after_text, report);
        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let step_dir = run_dir.join(format!("step-{step_index:03}-{}", report.pass_name));
        std::fs::create_dir_all(&step_dir)?;
        std::fs::write(step_dir.join("before.wgsl"), before_text)?;
        std::fs::write(step_dir.join("after.wgsl"), after_text)?;
        std::fs::write(
            step_dir.join("meta.txt"),
            format!(
                "pass_name={}\nbefore_bytes={}\nafter_bytes={}\nchanged={}\nduration_us={}\nvalidation_ok={}\ntext_validation_ok={}\nrolled_back={}\n",
                report.pass_name,
                report
                    .before_bytes
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "n/a".to_string()),
                report
                    .after_bytes
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "n/a".to_string()),
                report.changed,
                report.duration_us,
                report.validation_ok,
                report
                    .text_validation_ok
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "n/a".to_string()),
                report.rolled_back,
            ),
        )?;
        Ok(())
    }
}

// MARK: Trace directory tests

#[cfg(all(test, not(target_arch = "wasm32")))]
mod trace_dir_tests {
    use super::allocate_trace_run_dir;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    /// Hand-rolled so `tempfile` is not a dev-dependency for one test group.
    struct TestTempDir(PathBuf);

    impl TestTempDir {
        fn new() -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let counter = COUNTER.fetch_add(1, Ordering::Relaxed);
            let pid = std::process::id();
            let path = std::env::temp_dir().join(format!("nagami-trace-test-{pid}-{counter}"));
            std::fs::create_dir_all(&path).expect("create test tempdir");
            Self(path)
        }
        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TestTempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn allocates_plain_run_dir_when_no_collision() {
        let tmp = TestTempDir::new();
        let path = allocate_trace_run_dir(tmp.path(), 12345).expect("allocate");
        assert_eq!(path, tmp.path().join("run-12345"));
        assert!(path.exists());
    }

    #[test]
    fn adds_suffix_when_base_name_collides() {
        let tmp = TestTempDir::new();
        std::fs::create_dir(tmp.path().join("run-42")).expect("pre-create");
        let path = allocate_trace_run_dir(tmp.path(), 42).expect("allocate");
        assert_eq!(path, tmp.path().join("run-42-1"));
        assert!(path.exists());
    }

    #[test]
    fn escalates_suffix_until_available() {
        let tmp = TestTempDir::new();
        std::fs::create_dir(tmp.path().join("run-7")).expect("pre-create");
        std::fs::create_dir(tmp.path().join("run-7-1")).expect("pre-create");
        std::fs::create_dir(tmp.path().join("run-7-2")).expect("pre-create");
        let path = allocate_trace_run_dir(tmp.path(), 7).expect("allocate");
        assert_eq!(path, tmp.path().join("run-7-3"));
    }

    #[test]
    fn concurrent_claims_do_not_share_a_directory() {
        let tmp = TestTempDir::new();
        let first = allocate_trace_run_dir(tmp.path(), 99).expect("first");
        let second = allocate_trace_run_dir(tmp.path(), 99).expect("second");
        assert_ne!(first, second);
        assert!(first.exists());
        assert!(second.exists());
    }
}

// MARK: Driver tests

#[cfg(test)]
mod driver_tests {
    //! Synthetic passes, each a deterministic function of the module as `Pass::run` demands.
    use std::cell::Cell;
    use std::rc::Rc;

    use super::{
        AnalysisCache, ModuleInfoCell, Pass, PassContext, Shared, Stages, TailRender, Validation,
        run_lists, run_stages,
    };

    fn run_to_fixed_point(
        module: &mut naga::Module,
        info: naga::valid::ModuleInfo,
        config: &Config,
        report: &mut Report,
        mut passes: Vec<Box<dyn Pass>>,
    ) -> Result<naga::valid::ModuleInfo, Error> {
        let tail = TailRender::default();
        run_lists(
            module,
            info,
            config,
            report,
            &tail,
            &mut Stages {
                ring: &mut passes,
                late: &mut [],
                tail: &mut [],
            },
        )
        .map(|converged| converged.info)
    }
    use crate::config::Config;
    use crate::error::Error;
    use crate::io;
    use crate::pipeline::report::Report;

    fn first_function(module: &mut naga::Module) -> &mut naga::Function {
        match module.entry_points.first_mut() {
            Some(ep) => &mut ep.function,
            None => {
                let (_, f) = module
                    .functions
                    .iter_mut()
                    .next()
                    .expect("test module must have a function or entry point");
                f
            }
        }
    }

    /// Renames the first entry point: valid IR with a changed host interface.
    struct EntryRenamingPass;

    impl Pass for EntryRenamingPass {
        fn name(&self) -> &'static str {
            "synthetic_rename_entry"
        }
        fn run(
            &mut self,
            module: &mut naga::Module,
            _ctx: &PassContext<'_>,
        ) -> Result<bool, Error> {
            let ep = &mut module.entry_points[0];
            if ep.name == "renamed" {
                return Ok(false);
            }
            ep.name = "renamed".to_string();
            Ok(true)
        }
    }

    /// Corrupts on EVERY run: the driver's bookkeeping, not pass-side
    /// memory, must keep a rejected pass out of the replayed state.
    struct CorruptingPass;

    impl Pass for CorruptingPass {
        fn name(&self) -> &'static str {
            "synthetic_corrupt"
        }
        fn run(
            &mut self,
            module: &mut naga::Module,
            _ctx: &PassContext<'_>,
        ) -> Result<bool, Error> {
            let function = first_function(module);
            let lit = function.expressions.append(
                naga::Expression::Literal(naga::Literal::I32(0)),
                naga::Span::UNDEFINED,
            );
            // Store through a scalar literal: structurally invalid.
            function.body.push(
                naga::Statement::Store {
                    pointer: lit,
                    value: lit,
                },
                naga::Span::UNDEFINED,
            );
            Ok(true)
        }
    }

    /// Adds `var t: u32;` and a store to it when exactly `.0` locals exist: a valid, live change,
    /// stageable across sweeps.
    struct AddLocalPass(usize);

    impl Pass for AddLocalPass {
        fn name(&self) -> &'static str {
            "synthetic_add_local"
        }
        fn run(
            &mut self,
            module: &mut naga::Module,
            _ctx: &PassContext<'_>,
        ) -> Result<bool, Error> {
            if first_function(module).local_variables.len() != self.0 {
                return Ok(false);
            }
            let ty = module.types.insert(
                naga::Type {
                    name: None,
                    inner: naga::TypeInner::Scalar(naga::Scalar::U32),
                },
                naga::Span::UNDEFINED,
            );
            let function = first_function(module);
            let local = function.local_variables.append(
                naga::LocalVariable {
                    name: Some("t".to_owned()),
                    ty,
                    init: None,
                },
                naga::Span::UNDEFINED,
            );
            let pointer = function.expressions.append(
                naga::Expression::LocalVariable(local),
                naga::Span::UNDEFINED,
            );
            let value = function.expressions.append(
                naga::Expression::Literal(naga::Literal::U32(0)),
                naga::Span::UNDEFINED,
            );
            function.body.push(
                naga::Statement::Store { pointer, value },
                naga::Span::UNDEFINED,
            );
            Ok(true)
        }
    }

    /// Empties the first function's body, orphaning everything it reached.
    struct EmptyBodyPass;
    impl Pass for EmptyBodyPass {
        fn name(&self) -> &'static str {
            "synthetic_empty_body"
        }
        fn run(
            &mut self,
            module: &mut naga::Module,
            _ctx: &PassContext<'_>,
        ) -> Result<bool, Error> {
            let function = first_function(module);
            if function.body.is_empty() {
                return Ok(false);
            }
            function.body = naga::Block::new();
            Ok(true)
        }
    }

    /// Reads the module's info, counting the reads that succeed.
    struct ReadInfoPass(Rc<Cell<usize>>);

    impl Pass for ReadInfoPass {
        fn name(&self) -> &'static str {
            "synthetic_read_info"
        }
        fn run(&mut self, module: &mut naga::Module, ctx: &PassContext<'_>) -> Result<bool, Error> {
            ctx.info(module)?;
            self.0.set(self.0.get() + 1);
            Ok(false)
        }
    }

    /// Reads the shared analysis of the first body and keeps every answer, so a recomputed one
    /// cannot land at a freed address.
    struct ReadLensPass(Rc<std::cell::RefCell<Vec<super::context::AccessLens>>>);

    impl Pass for ReadLensPass {
        fn name(&self) -> &'static str {
            "synthetic_read_lens"
        }
        fn run(&mut self, module: &mut naga::Module, ctx: &PassContext<'_>) -> Result<bool, Error> {
            // The tiny module's one body, the entry point, is body 0.
            let function = &module.entry_points[0].function;
            let lens = ctx.access_lens(0, function, module);
            self.0.borrow_mut().push(lens);
            Ok(false)
        }
    }

    /// Names the first function's first local `renamed`, once: a change of names alone.
    struct RenameLocalPass;

    impl Pass for RenameLocalPass {
        fn name(&self) -> &'static str {
            "synthetic_rename_local"
        }
        fn renames_only(&self) -> bool {
            true
        }
        fn run(&mut self, module: &mut naga::Module, _: &PassContext<'_>) -> Result<bool, Error> {
            let function = first_function(module);
            let Some((_, local)) = function.local_variables.iter_mut().next() else {
                return Ok(false);
            };
            if local.name.as_deref() == Some("renamed") {
                return Ok(false);
            }
            local.name = Some("renamed".to_owned());
            Ok(true)
        }
    }

    /// Counts its runs.
    struct CountingPass(Rc<Cell<usize>>);

    impl Pass for CountingPass {
        fn name(&self) -> &'static str {
            "synthetic_count"
        }
        fn run(&mut self, _: &mut naga::Module, _: &PassContext<'_>) -> Result<bool, Error> {
            self.0.set(self.0.get() + 1);
            Ok(false)
        }
    }

    const TINY_WGSL: &str = "@compute @workgroup_size(1) fn main() { }\n";

    fn parsed_module() -> naga::Module {
        io::parse_wgsl(TINY_WGSL).expect("tiny wgsl parses")
    }

    fn baseline_config(validate_each_pass: bool) -> Config {
        let mut cfg = Config::default();
        cfg.trace.validate_each_pass = validate_each_pass;
        cfg
    }

    #[test]
    fn validate_each_pass_escalates_ir_corruption_to_err() {
        let mut module = parsed_module();
        let cfg = baseline_config(/*validate_each_pass=*/ true);
        let mut report = Report::new(0);
        let passes: Vec<Box<dyn Pass>> = vec![Box::new(CorruptingPass)];
        let info = io::validate_module(&module).expect("valid input");
        let result = run_to_fixed_point(&mut module, info, &cfg, &mut report, passes);
        match result {
            Err(Error::Validation(msg)) => {
                assert!(
                    msg.contains("synthetic_corrupt"),
                    "validation error should name the offending pass; got: {msg}"
                );
                assert!(
                    io::validate_module(&module).is_err(),
                    "escalation must not roll back"
                );
            }
            other => panic!("expected Err(Error::Validation(..)), got {other:?}"),
        }
    }

    #[test]
    fn validate_each_pass_escalates_an_interface_change_to_err() {
        let mut module = parsed_module();
        let cfg = baseline_config(/*validate_each_pass=*/ true);
        let mut report = Report::new(0);
        let passes: Vec<Box<dyn Pass>> = vec![Box::new(EntryRenamingPass)];
        let info = io::validate_module(&module).expect("valid input");
        match run_to_fixed_point(&mut module, info, &cfg, &mut report, passes) {
            Err(Error::Validation(msg)) => {
                assert!(msg.contains("synthetic_rename_entry"), "{msg}");
                assert!(msg.contains("changed the host interface"), "{msg}");
                assert!(msg.contains("- entry compute main"), "{msg}");
                assert!(msg.contains("+ entry compute renamed"), "{msg}");
            }
            other => panic!("expected Err(Error::Validation(..)), got {other:?}"),
        }
        let mut module = parsed_module();
        let cfg = baseline_config(/*validate_each_pass=*/ false);
        let mut report = Report::new(0);
        let passes: Vec<Box<dyn Pass>> = vec![Box::new(EntryRenamingPass)];
        let info = io::validate_module(&module).expect("valid input");
        run_to_fixed_point(&mut module, info, &cfg, &mut report, passes)
            .expect("the plain path leaves the verdict to the shipped text");
    }

    #[test]
    fn without_validate_each_pass_ir_corruption_is_rolled_back() {
        let mut module = parsed_module();
        let cfg = baseline_config(/*validate_each_pass=*/ false);
        let mut report = Report::new(0);
        let passes: Vec<Box<dyn Pass>> = vec![Box::new(CorruptingPass)];
        let info = io::validate_module(&module).expect("valid input");
        let result = run_to_fixed_point(&mut module, info, &cfg, &mut report, passes);
        assert!(
            result.is_ok(),
            "without the flag, rollback must keep the pipeline on the happy path; got {result:?}"
        );
        io::validate_module(&module)
            .expect("module must be restored to a valid state after rollback");
        let step = report
            .pass_reports
            .iter()
            .find(|p| p.pass_name == "synthetic_corrupt")
            .expect("synthetic_corrupt step should appear in the report");
        assert!(step.rolled_back, "step must be flagged as rolled_back");
        assert!(
            !step.validation_ok,
            "step must be flagged as validation_ok=false"
        );
    }

    #[test]
    fn rollback_replays_only_accepted_passes() {
        let mut module = parsed_module();
        let cfg = baseline_config(/*validate_each_pass=*/ false);
        let mut report = Report::new(0);
        let passes: Vec<Box<dyn Pass>> = vec![
            Box::new(CorruptingPass),
            Box::new(AddLocalPass(0)),
            Box::new(CorruptingPass),
        ];
        let info = io::validate_module(&module).expect("valid input");
        run_to_fixed_point(&mut module, info, &cfg, &mut report, passes)
            .expect("rollbacks keep the pipeline on the happy path");
        io::validate_module(&module).expect("both corruptions must be rolled back");
        let function = first_function(&mut module);
        assert_eq!(
            function.local_variables.len(),
            1,
            "the accepted pass's change must survive the later rollback"
        );
        assert!(
            function.body.iter().all(|s| !matches!(
                s,
                naga::Statement::Store { pointer, .. }
                    if matches!(function.expressions[*pointer], naga::Expression::Literal(_))
            )),
            "no corrupting store may survive"
        );
        assert!(
            report
                .pass_reports
                .iter()
                .filter(|p| p.pass_name == "synthetic_corrupt")
                .all(|p| p.rolled_back && !p.validation_ok)
        );
        assert_eq!(
            report
                .pass_reports
                .iter()
                .filter(|p| p.pass_name == "synthetic_add_local" && p.changed)
                .count(),
            1
        );
    }

    #[test]
    fn rollback_replays_accepted_passes_from_earlier_sweeps() {
        let mut module = parsed_module();
        let cfg = baseline_config(/*validate_each_pass=*/ false);
        let mut report = Report::new(0);
        // Sweep 1: the second pass adds the first local; sweep 2: the first adds the second.  The
        // corrupting pass is rejected in both.
        let passes: Vec<Box<dyn Pass>> = vec![
            Box::new(AddLocalPass(1)),
            Box::new(AddLocalPass(0)),
            Box::new(CorruptingPass),
        ];
        let info = io::validate_module(&module).expect("valid input");
        run_to_fixed_point(&mut module, info, &cfg, &mut report, passes).expect("converges");
        io::validate_module(&module).expect("both corruptions must be rolled back");
        assert_eq!(first_function(&mut module).local_variables.len(), 2);
        let adds = report
            .pass_reports
            .iter()
            .filter(|r| r.pass_name == "synthetic_add_local" && r.changed)
            .count();
        let rollbacks = report.pass_reports.iter().filter(|r| r.rolled_back).count();
        assert_eq!((adds, rollbacks, report.sweeps), (2, 2, 3));
    }

    /// Trace / CI modes keep every run.
    #[test]
    fn idle_passes_are_skipped_until_the_module_changes() {
        for (validate_each_pass, expected_runs, expected_reports) in [(false, 1, 3), (true, 2, 4)] {
            let runs = Rc::new(Cell::new(0usize));
            let mut module = parsed_module();
            let cfg = baseline_config(validate_each_pass);
            let mut report = Report::new(0);
            let passes: Vec<Box<dyn Pass>> = vec![
                Box::new(AddLocalPass(0)),
                Box::new(CountingPass(Rc::clone(&runs))),
            ];
            let info = io::validate_module(&module).expect("valid input");
            run_to_fixed_point(&mut module, info, &cfg, &mut report, passes).expect("converges");
            // Sweep 2 re-runs only the pass that changed, skipping the one clean at that version.
            assert_eq!(report.sweeps, 2, "validate_each_pass={validate_each_pass}");
            assert_eq!(
                runs.get(),
                expected_runs,
                "validate_each_pass={validate_each_pass}"
            );
            assert_eq!(
                report.pass_reports.len(),
                expected_reports,
                "validate_each_pass={validate_each_pass}"
            );
        }
    }

    /// The late ring's first sweep runs only the pass the ring never ran, and what follows a
    /// change it makes.
    #[test]
    fn the_late_ring_starts_from_the_rings_clean_state() {
        for (inserted_changes, expected_late_counts) in [(false, 0), (true, 1)] {
            let (ring_counts, late_counts) = (Rc::new(Cell::new(0usize)), Rc::new(Cell::new(0)));
            let inserted_runs = Rc::new(Cell::new(0usize));
            let inserted: Box<dyn Pass> = if inserted_changes {
                Box::new(AddLocalPass(1))
            } else {
                Box::new(ReadInfoPass(Rc::clone(&inserted_runs)))
            };
            let mut module = parsed_module();
            let cfg = baseline_config(/*validate_each_pass=*/ false);
            let mut report = Report::new(0);
            let info = io::validate_module(&module).expect("valid input");
            run_lists(
                &mut module,
                info,
                &cfg,
                &mut report,
                &TailRender::default(),
                &mut Stages {
                    ring: &mut [
                        Box::new(AddLocalPass(0)),
                        Box::new(CountingPass(Rc::clone(&ring_counts))),
                    ],
                    late: &mut [
                        Box::new(AddLocalPass(0)),
                        inserted,
                        Box::new(CountingPass(Rc::clone(&late_counts))),
                    ],
                    tail: &mut [],
                },
            )
            .expect("converges");
            assert_eq!(ring_counts.get(), 1);
            assert_eq!(
                late_counts.get(),
                expected_late_counts,
                "inserted_changes={inserted_changes}"
            );
            assert_eq!(inserted_runs.get(), usize::from(!inserted_changes));
        }
    }

    #[test]
    fn opt_bisect_limit_keeps_exactly_n_accepted_changes() {
        for (limit, expected_locals) in [(0u64, 0usize), (1, 1), (2, 2), (5, 2)] {
            let mut module = parsed_module();
            let mut cfg = baseline_config(/*validate_each_pass=*/ false);
            cfg.trace.opt_bisect_limit = Some(limit);
            let mut report = Report::new(0);
            let passes: Vec<Box<dyn Pass>> =
                vec![Box::new(AddLocalPass(0)), Box::new(AddLocalPass(1))];
            let info = io::validate_module(&module).expect("valid input");
            run_to_fixed_point(&mut module, info, &cfg, &mut report, passes).expect("runs");
            assert_eq!(
                first_function(&mut module).local_variables.len(),
                expected_locals,
                "limit={limit}"
            );
            assert_eq!(
                report.pass_reports.iter().filter(|p| p.changed).count(),
                expected_locals,
                "limit={limit}"
            );
        }
    }

    /// The report as the tests compare it: every field but the timing.
    fn report_key(report: &Report) -> impl PartialEq + std::fmt::Debug {
        (
            report.converged,
            report.sweeps,
            report
                .pass_reports
                .iter()
                .map(|p| {
                    (
                        p.pass_name.clone(),
                        p.before_bytes,
                        p.after_bytes,
                        p.changed,
                        p.validation_ok,
                        p.text_validation_ok,
                        p.rolled_back,
                    )
                })
                .collect::<Vec<_>>(),
        )
    }

    #[test]
    fn named_expressions_are_cleared_at_entry_but_the_pins() {
        let mut module = io::parse_wgsl(
            "@group(0) @binding(0) var t: texture_2d<f32>;
             @compute @workgroup_size(1) fn main() { let x = 1u; _ = x; _ = t; }",
        )
        .expect("parses");
        assert_eq!(module.entry_points[0].function.named_expressions.len(), 2);
        let cfg = baseline_config(/*validate_each_pass=*/ false);
        let mut report = Report::new(0);
        let runs = Rc::new(Cell::new(0usize));
        let passes: Vec<Box<dyn Pass>> = vec![Box::new(CountingPass(Rc::clone(&runs)))];
        let info = io::validate_module(&module).expect("valid input");
        run_to_fixed_point(&mut module, info, &cfg, &mut report, passes).expect("converges");
        let function = &module.entry_points[0].function;
        let pins = crate::pins::of(&module.global_variables, function);
        assert_eq!(function.named_expressions.len(), 1);
        assert_eq!(pins.len(), 1);
        assert!(matches!(
            function.expressions[pins[0].0],
            naga::Expression::GlobalVariable(g) if g.index() == 0
        ));
        assert_eq!(runs.get(), 1);
        io::validate_module(&module).expect("still valid");
    }

    #[test]
    fn normalization_follows_every_accepted_change() {
        let mut module =
            io::parse_wgsl("@compute @workgroup_size(1) fn main() { var t = 1u; t = t + 1u; }")
                .expect("parses");
        let cfg = baseline_config(/*validate_each_pass=*/ false);
        let mut report = Report::new(0);
        let passes: Vec<Box<dyn Pass>> = vec![Box::new(EmptyBodyPass)];
        let info = io::validate_module(&module).expect("valid input");
        run_to_fixed_point(&mut module, info, &cfg, &mut report, passes).expect("converges");
        let function = &module.entry_points[0].function;
        assert!(
            function.local_variables.is_empty() && function.expressions.is_empty(),
            "the orphaned local, its initialiser and its expressions are culled"
        );
        let changed: Vec<_> = report
            .pass_reports
            .iter()
            .filter(|p| p.changed)
            .map(|p| p.pass_name.as_str())
            .collect();
        assert_eq!(changed, ["synthetic_empty_body", "normalize"]);
        io::validate_module(&module).expect("still valid");

        // A bisect limit of one keeps the pass AND its normalization.
        let mut module =
            io::parse_wgsl("@compute @workgroup_size(1) fn main() { var t = 1u; t = t + 1u; }")
                .expect("parses");
        let mut cfg = baseline_config(/*validate_each_pass=*/ false);
        cfg.trace.opt_bisect_limit = Some(1);
        let mut report = Report::new(0);
        let info = io::validate_module(&module).expect("valid input");
        run_to_fixed_point(
            &mut module,
            info,
            &cfg,
            &mut report,
            vec![Box::new(EmptyBodyPass)],
        )
        .expect("runs");
        assert!(module.entry_points[0].function.local_variables.is_empty());
    }

    /// Module and report agree whether the run is clean, meets an invalid module a pass reads, or
    /// one nobody reads.
    #[test]
    fn lazy_and_per_pass_validation_agree() {
        type Passes = Vec<Box<dyn Pass>>;
        let lists: Vec<fn() -> Passes> = vec![
            || vec![Box::new(AddLocalPass(0)), Box::new(AddLocalPass(1))],
            || {
                vec![
                    Box::new(CorruptingPass),
                    Box::new(ReadInfoPass(Rc::new(Cell::new(0)))),
                ]
            },
            || vec![Box::new(AddLocalPass(0)), Box::new(CorruptingPass)],
            || {
                vec![
                    Box::new(AddLocalPass(1)),
                    Box::new(AddLocalPass(0)),
                    Box::new(CorruptingPass),
                    Box::new(ReadInfoPass(Rc::new(Cell::new(0)))),
                ]
            },
        ];
        let cfg = baseline_config(/*validate_each_pass=*/ false);
        for (i, list) in lists.iter().enumerate() {
            let mut lazy_module = parsed_module();
            let mut lazy_report = Report::new(0);
            let info = io::validate_module(&lazy_module).expect("valid input");
            run_to_fixed_point(&mut lazy_module, info, &cfg, &mut lazy_report, list())
                .expect("lazy run converges");

            let mut module = parsed_module();
            let mut report = Report::new(0);
            let name_log = std::cell::RefCell::new(crate::name_map::NameLog::default());
            let tail = TailRender::default();
            let cell = ModuleInfoCell::new(io::validate_module(&module).expect("valid input"));
            let analyses = AnalysisCache::default();
            let version = Cell::new(0u64);
            let shared = Shared {
                cell: &cell,
                name_log: &name_log,
                tail: &tail,
                analyses: &analyses,
                version: &version,
            };
            run_stages(
                &mut module,
                &cfg,
                &mut report,
                shared,
                &mut Stages {
                    ring: &mut list(),
                    late: &mut [],
                    tail: &mut [],
                },
                Validation::PerPass,
            )
            .expect("per-pass run converges");

            assert_eq!(report_key(&lazy_report), report_key(&report), "list {i}");
            assert_eq!(
                format!("{lazy_module:?}"),
                format!("{module:?}"),
                "list {i}"
            );
        }
    }

    /// One validation per read of a changed module, plus the final one.
    #[test]
    fn lazy_validation_pays_per_read_not_per_change() {
        let cfg = baseline_config(/*validate_each_pass=*/ false);
        for (reads, expected) in [(false, 1), (true, 2)] {
            let mut module = parsed_module();
            let mut report = Report::new(0);
            let name_log = std::cell::RefCell::new(crate::name_map::NameLog::default());
            let tail = TailRender::default();
            let cell = ModuleInfoCell::new(io::validate_module(&module).expect("valid input"));
            let analyses = AnalysisCache::default();
            let version = Cell::new(0u64);
            let shared = Shared {
                cell: &cell,
                name_log: &name_log,
                tail: &tail,
                analyses: &analyses,
                version: &version,
            };
            let mut passes: Vec<Box<dyn Pass>> = vec![Box::new(AddLocalPass(0))];
            if reads {
                passes.push(Box::new(ReadInfoPass(Rc::new(Cell::new(0)))));
            }
            passes.push(Box::new(AddLocalPass(1)));
            if reads {
                passes.push(Box::new(ReadInfoPass(Rc::new(Cell::new(0)))));
            }
            run_stages(
                &mut module,
                &cfg,
                &mut report,
                shared,
                &mut Stages {
                    ring: &mut passes,
                    late: &mut [],
                    tail: &mut [],
                },
                Validation::Lazy,
            )
            .expect("converges");
            assert_eq!(cell.validations.get(), expected, "reads={reads}");
        }
    }

    #[test]
    fn shared_analyses_survive_idle_passes_and_not_a_change() {
        let seen = Rc::new(std::cell::RefCell::new(Vec::new()));
        let mut module = parsed_module();
        let cfg = baseline_config(/*validate_each_pass=*/ false);
        let mut report = Report::new(0);
        let passes: Vec<Box<dyn Pass>> = vec![
            Box::new(ReadLensPass(Rc::clone(&seen))),
            Box::new(ReadLensPass(Rc::clone(&seen))),
            Box::new(AddLocalPass(0)),
            Box::new(ReadLensPass(Rc::clone(&seen))),
        ];
        let info = io::validate_module(&module).expect("valid input");
        run_to_fixed_point(&mut module, info, &cfg, &mut report, passes).expect("converges");
        let seen = seen.borrow();
        assert!(seen.len() >= 3, "{}", seen.len());
        assert!(
            Rc::ptr_eq(&seen[0], &seen[1]),
            "idle passes share the entry"
        );
        assert!(!Rc::ptr_eq(&seen[1], &seen[2]), "a change drops it");
    }

    #[test]
    fn a_rename_keeps_the_info_and_the_analyses() {
        let seen = Rc::new(std::cell::RefCell::new(Vec::new()));
        let mut module = parsed_module();
        let cfg = baseline_config(/*validate_each_pass=*/ false);
        let mut report = Report::new(0);
        let name_log = std::cell::RefCell::new(crate::name_map::NameLog::default());
        let tail = TailRender::default();
        let cell = ModuleInfoCell::new(io::validate_module(&module).expect("valid input"));
        let analyses = AnalysisCache::default();
        let version = Cell::new(0u64);
        let shared = Shared {
            cell: &cell,
            name_log: &name_log,
            tail: &tail,
            analyses: &analyses,
            version: &version,
        };
        let reads = || Box::new(ReadInfoPass(Rc::new(Cell::new(0))));
        run_stages(
            &mut module,
            &cfg,
            &mut report,
            shared,
            &mut Stages {
                ring: &mut [
                    Box::new(AddLocalPass(0)),
                    Box::new(ReadLensPass(Rc::clone(&seen))),
                    reads(),
                    Box::new(RenameLocalPass),
                    Box::new(ReadLensPass(Rc::clone(&seen))),
                    reads(),
                ],
                late: &mut [],
                tail: &mut [],
            },
            Validation::Lazy,
        )
        .expect("converges");
        assert_eq!(first_function(&mut module).local_variables.len(), 1);
        assert_eq!(cell.validations.get(), 1, "one read after the added local");
        let seen = seen.borrow();
        assert!(Rc::ptr_eq(&seen[0], &seen[1]), "the rename kept the entry");
    }

    #[test]
    fn a_read_of_an_invalid_module_names_the_pass_at_fault() {
        let reads = Rc::new(Cell::new(0usize));
        let mut module = parsed_module();
        let cfg = baseline_config(/*validate_each_pass=*/ false);
        let mut report = Report::new(0);
        let passes: Vec<Box<dyn Pass>> = vec![
            Box::new(CorruptingPass),
            Box::new(ReadInfoPass(Rc::clone(&reads))),
        ];
        let info = io::validate_module(&module).expect("valid input");
        run_to_fixed_point(&mut module, info, &cfg, &mut report, passes)
            .expect("the rollback keeps the pipeline on the happy path");
        io::validate_module(&module).expect("the corruption is rolled back");
        assert_eq!(
            reads.get(),
            1,
            "the reader succeeds once, after the rollback"
        );
        let names: Vec<_> = report
            .pass_reports
            .iter()
            .map(|p| (p.pass_name.as_str(), p.rolled_back, p.validation_ok))
            .collect();
        assert_eq!(
            names,
            vec![
                ("synthetic_corrupt", true, false),
                ("synthetic_read_info", false, true)
            ]
        );
    }
}
