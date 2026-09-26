//! The minifying WGSL emitter behind [`generate`]. [`crate::run`] falls back to naga's writer,
//! then to the compacted input, when a render errors or fails the self-check.

mod const_hazard;
mod core;
mod expr_emit;
mod literal_extract;
mod literal_site;
mod module_emit;
pub(crate) mod price;
mod stmt_emit;
pub(crate) mod syntax;

use crate::error::Error;
use core::Generator;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

pub use core::{GenerateOptions, TypeUses};

/// Emitter output: the WGSL source plus what the name map needs.
#[derive(Debug)]
pub struct Emission {
    /// Minified WGSL source.
    pub source: String,
    /// Wall-clock cost in microseconds; zero on wasm (no high-resolution clock).
    pub duration_us: u64,
    /// Emitted struct and member names by source struct name, host-addressable structs only: the
    /// IR keeps source names, so struct renaming lives here.
    pub structs: std::collections::BTreeMap<String, crate::name_map::StructRename>,
    /// Constants this emission declared; a constant can survive the IR with
    /// every use folded away, so the name map filters through this.
    pub live_const_names: std::collections::HashSet<String>,
    pub(crate) name_weights: crate::passes::rename::Weights,
    pub(crate) type_uses: TypeUses,
    pub(crate) options: GenerateOptions,
    pub(crate) type_plan: core::TypePlan,
    pub(crate) analyses: core::Analyses,
}

struct Timer(#[cfg(not(target_arch = "wasm32"))] Instant);

impl Timer {
    fn start() -> Self {
        Self(
            #[cfg(not(target_arch = "wasm32"))]
            Instant::now(),
        )
    }

    fn elapsed_us(&self) -> u64 {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.0.elapsed().as_micros() as u64
        }
        #[cfg(target_arch = "wasm32")]
        {
            0
        }
    }
}

fn struct_name_table(
    module: &naga::Module,
    generator: &Generator,
) -> std::collections::BTreeMap<String, crate::name_map::StructRename> {
    let mut structs = std::collections::BTreeMap::new();
    for (ty_h, ty) in module.types.iter() {
        let Some(original) = &ty.name else { continue };
        let naga::TypeInner::Struct { members, .. } = &ty.inner else {
            continue;
        };
        if !generator.map_visible_structs.contains(ty_h) {
            continue;
        }
        let Some(emitted) = generator.type_names.get(ty_h) else {
            continue;
        };
        let mut member_map = std::collections::BTreeMap::new();
        for (idx, member) in members.iter().enumerate() {
            if let Some(member_original) = &member.name {
                let member_emitted = generator
                    .member_names
                    .get(ty_h)
                    .and_then(|names| names.get(idx))
                    .cloned()
                    .unwrap_or_else(|| member_original.clone());
                member_map.insert(member_original.clone(), member_emitted);
            }
        }
        structs.insert(
            original.clone(),
            crate::name_map::StructRename {
                name: emitted.clone(),
                members: member_map,
            },
        );
    }
    structs
}

/// Minified WGSL for `module`, `info` its validation.
///
/// # Errors
///
/// [`Error::Emit`] when a construct that validates has no spelling here (an unsupported
/// `ImageClass`).
pub fn generate(
    module: &naga::Module,
    info: &naga::valid::ModuleInfo,
    options: GenerateOptions,
) -> Result<Emission, Error> {
    let timer = Timer::start();
    finish(Generator::new(module, info, options), timer)
}

/// [`generate`], taking over from `prior` what a render computes from the arenas alone. `prior`
/// is an emission of a module with these arenas (names may differ) under these options but for
/// `type_uses`; one under other options is ignored.
pub fn generate_after(
    module: &naga::Module,
    info: &naga::valid::ModuleInfo,
    options: GenerateOptions,
    prior: Emission,
) -> Result<Emission, Error> {
    let timer = Timer::start();
    let (generator, _) = generator_after(module, info, options, prior);
    finish(generator, timer)
}

/// [`generate_after`] when `prior` rendered this very module (names included) and `options`
/// carries its type spellings: those decide the type plan alone, so where the plans agree
/// `prior`'s text is this render's and ships again.
pub fn generate_reusing(
    module: &naga::Module,
    info: &naga::valid::ModuleInfo,
    options: GenerateOptions,
    prior: Emission,
) -> Result<Emission, Error> {
    let timer = Timer::start();
    let (generator, prior) = generator_after(module, info, options, prior);
    if let Some(prior) = prior
        && generator.plans_types_as(&prior.type_plan)
    {
        return Ok(Emission {
            duration_us: timer.elapsed_us(),
            ..prior
        });
    }
    finish(generator, timer)
}

/// Over `prior`'s analyses, `prior` handed back, when the options agree but for `type_uses`.
fn generator_after<'a>(
    module: &'a naga::Module,
    info: &'a naga::valid::ModuleInfo,
    options: GenerateOptions,
    mut prior: Emission,
) -> (Generator<'a>, Option<Emission>) {
    let same_options = prior.options
        == GenerateOptions {
            type_uses: None,
            ..options.clone()
        };
    if !same_options {
        return (Generator::new(module, info, options), None);
    }
    let analyses = std::mem::take(&mut prior.analyses);
    (
        Generator::with_analyses(module, info, options, Some(analyses)),
        Some(prior),
    )
}

fn finish(mut generator: Generator<'_>, timer: Timer) -> Result<Emission, Error> {
    generator.generate_module()?;
    let module = generator.module;
    let structs = struct_name_table(module, &generator);
    let live_const_names = module
        .constants
        .iter()
        .filter(|(h, c)| c.name.is_some() && generator.live_constants.contains(h))
        .filter_map(|(_, c)| c.name.clone())
        .collect();
    Ok(Emission {
        duration_us: timer.elapsed_us(),
        structs,
        live_const_names,
        name_weights: std::mem::take(&mut generator.name_weights),
        type_uses: std::mem::take(&mut generator.type_uses),
        options: std::mem::take(&mut generator.options),
        type_plan: generator.take_type_plan(),
        analyses: generator.take_analyses(),
        source: generator.into_output(),
    })
}

#[cfg(test)]
mod tests;
