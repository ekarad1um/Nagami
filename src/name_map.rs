//! The original -> final identifier map, for hosts that address a shader by its source names and
//! still want it mangled.  The rename pass renames module-scope declarations in the IR across
//! sweeps ([`NameLog`]), the generator names struct types and members at emission, and
//! [`crate::run`] joins both into the [`NameMap`].

use naga::proc::NameKey;
use std::collections::{BTreeMap, HashMap};

/// Module-scope renames composed across sweeps (`a -> b` then `b -> c` yields `a -> c`), keyed by
/// current name: module scope is one namespace.
#[derive(Debug, Default, Clone)]
pub struct NameLog {
    /// `None` for a declaration a pass minted, which gets no map entry.
    current_to_original: HashMap<String, Option<String>>,
}

impl NameLog {
    /// One sweep's renames, applied simultaneously: an old name may equal another pair's new name
    /// (`x -> a` while `a -> b`), so originals resolve against the pre-batch state.
    pub fn record_batch(&mut self, renames: &[(String, String)]) {
        let renames: Vec<&(String, String)> =
            renames.iter().filter(|(old, new)| old != new).collect();
        let originals: Vec<Option<String>> = renames
            .iter()
            .map(|(old, _)| {
                self.current_to_original
                    .remove(old)
                    .unwrap_or_else(|| Some(old.clone()))
            })
            .collect();
        for ((_, new), original) in renames.iter().zip(originals) {
            self.current_to_original.insert(new.clone(), original);
        }
    }

    /// Record a declaration a pass named `name`, which has no original.
    pub fn mint(&mut self, name: &str) {
        self.current_to_original.insert(name.to_owned(), None);
    }

    /// Whether the declaration now named `current` was made by a pass.
    pub fn is_synthetic(&self, current: &str) -> bool {
        matches!(self.current_to_original.get(current), Some(None))
    }

    /// Whether `name` was the original of a renamed declaration: a pass
    /// minting it would give the map two declarations of one key.
    pub fn is_original(&self, name: &str) -> bool {
        self.current_to_original
            .values()
            .any(|o| o.as_deref() == Some(name))
    }

    /// `None`: never renamed, or synthetic.
    pub fn original_of(&self, current: &str) -> Option<&str> {
        self.current_to_original.get(current)?.as_deref()
    }
}

/// One emitted struct: final type name plus member map.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StructRename {
    /// Emitted struct type name.
    pub name: String,
    /// Original member name -> emitted member name, identity included.
    pub members: BTreeMap<String, String>,
}

/// Original -> final names of every surviving module-scope declaration the input names, identity
/// included, so an absent key means eliminated (a constant nagami hoists has no entry).  Under the
/// naga-emitter fallback the values are as naga's writer spells them.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct NameMap {
    /// Entry-point names, always identity (pipeline-bound, never renamed).
    pub entry_points: BTreeMap<String, String>,
    /// Module-scope `var` declarations, resource bindings included.
    pub globals: BTreeMap<String, String>,
    /// Function declarations; a specialization's first clone keeps the
    /// original's name, later clones have no original and are keyed by
    /// their synthesized `<name>_sp<n>`.
    pub functions: BTreeMap<String, String>,
    /// Module-scope `const` declarations.
    pub constants: BTreeMap<String, String>,
    /// `override` declarations.
    pub overrides: BTreeMap<String, String>,
    /// Emitted struct types, keyed by original struct name.
    pub structs: BTreeMap<String, StructRename>,
}

impl NameMap {
    /// From the final module: keys resolved back through `log`, values printed by `spell`; a
    /// constant outside `live_const_names` (`None`: all live) left no declaration and no entry.
    pub(crate) fn assemble(
        module: &naga::Module,
        log: &NameLog,
        structs: BTreeMap<String, StructRename>,
        live_const_names: Option<&std::collections::HashSet<String>>,
        spell: &dyn Fn(&str, NameKey) -> String,
    ) -> Self {
        let mut map = NameMap {
            structs,
            ..Default::default()
        };
        let insert = |bucket: &mut BTreeMap<String, String>, ir: &Option<String>, key: NameKey| {
            if let Some(ir) = ir
                && !log.is_synthetic(ir)
            {
                let original = log.original_of(ir).unwrap_or(ir);
                bucket.insert(original.to_owned(), spell(ir, key));
            }
        };
        for (h, gv) in module.global_variables.iter() {
            insert(&mut map.globals, &gv.name, NameKey::GlobalVariable(h));
        }
        for (h, f) in module.functions.iter() {
            insert(&mut map.functions, &f.name, NameKey::Function(h));
        }
        for (h, c) in module.constants.iter() {
            if live_const_names
                .is_none_or(|live| c.name.as_deref().is_some_and(|n| live.contains(n)))
            {
                insert(&mut map.constants, &c.name, NameKey::Constant(h));
            }
        }
        for (h, o) in module.overrides.iter() {
            insert(&mut map.overrides, &o.name, NameKey::Override(h));
        }
        for (i, entry) in module.entry_points.iter().enumerate() {
            map.entry_points.insert(
                entry.name.clone(),
                spell(&entry.name, NameKey::EntryPoint(i as u16)),
            );
        }
        map
    }

    /// The map for naga's emitter output, spelled by [`naga_spelling`]: that emitter keeps the
    /// IR's struct names and declares every constant.
    pub(crate) fn assemble_naga_spelled(module: &naga::Module, log: &NameLog) -> Self {
        let names = naga_spelling(module);
        let spelled =
            |ir: &str, key: NameKey| names.get(&key).cloned().unwrap_or_else(|| ir.to_owned());
        let mut structs = BTreeMap::new();
        for (h, ty) in module.types.iter() {
            if let (Some(name), naga::TypeInner::Struct { members, .. }) =
                (ty.name.as_deref(), &ty.inner)
            {
                // Inserts, not `collect`: a collected `BTreeMap` sorts first, a code path nothing
                // else instantiates.
                let mut member_map = BTreeMap::new();
                for (i, m) in members.iter().enumerate() {
                    if let Some(n) = m.name.as_deref() {
                        member_map
                            .insert(n.to_owned(), spelled(n, NameKey::StructMember(h, i as u32)));
                    }
                }
                structs.insert(
                    name.to_owned(),
                    StructRename {
                        name: spelled(name, NameKey::Type(h)),
                        members: member_map,
                    },
                );
            }
        }
        Self::assemble(module, log, structs, None, &spelled)
    }
}

/// The names naga's WGSL writer prints, keyed like the IR: its `Namer` suffixes reserved words and
/// trailing digits (`fs1` -> `fs1_`) and numbers repeats.  Seeded exactly as
/// `naga::back::wgsl::Writer` seeds it.
fn naga_spelling(module: &naga::Module) -> naga::FastHashMap<NameKey, String> {
    let mut names = naga::FastHashMap::default();
    naga::proc::Namer::default().reset(
        module,
        &naga::keywords::wgsl::RESERVED_SET,
        &naga::keywords::wgsl::BUILTIN_IDENTIFIER_SET,
        naga::proc::CaseInsensitiveKeywordSet::empty(),
        &["__", "_naga"],
        &mut names,
    );
    names
}

/// The first host-addressed name naga's writer would respell, as `(ir, printed)`: an entry point,
/// an override, or a preserved global, function, constant, struct or member (`preserve_members`
/// too).  Such a fallback breaks the host's contract.  An identity log keys the map by IR name.
pub(crate) fn naga_respelled_interface_name(
    module: &naga::Module,
    preserve: &[String],
    preserve_members: &[String],
) -> Option<(String, String)> {
    let map = NameMap::assemble_naga_spelled(module, &NameLog::default());
    let differs = |(k, v): (&String, &String)| (k != v).then(|| (k.clone(), v.clone()));
    let preserved = |(k, _): &(&String, &String)| preserve.contains(k);
    let preserved_member =
        |(k, _): &(&String, &String)| preserve.contains(k) || preserve_members.contains(k);
    map.entry_points
        .iter()
        .chain(map.overrides.iter())
        .find_map(differs)
        .or_else(|| {
            map.globals
                .iter()
                .chain(map.functions.iter())
                .chain(map.constants.iter())
                .filter(preserved)
                .find_map(differs)
        })
        .or_else(|| {
            map.structs.iter().find_map(|(k, s)| {
                (preserve.contains(k) && &s.name != k)
                    .then(|| (k.clone(), s.name.clone()))
                    .or_else(|| s.members.iter().filter(preserved_member).find_map(differs))
            })
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chains_compose_across_batches() {
        let mut log = NameLog::default();
        log.record_batch(&[("longName".into(), "a".into())]);
        log.record_batch(&[("a".into(), "b".into())]);
        assert_eq!(log.original_of("b"), Some("longName"));
        assert_eq!(log.original_of("a"), None, "intermediate names vanish");
    }

    #[test]
    fn same_batch_swap_does_not_cross_link() {
        let mut log = NameLog::default();
        log.record_batch(&[("orig".into(), "a".into())]);
        log.record_batch(&[("a".into(), "b".into()), ("x".into(), "a".into())]);
        assert_eq!(log.original_of("b"), Some("orig"));
        assert_eq!(log.original_of("a"), Some("x"));
    }

    #[test]
    fn a_minted_name_stays_synthetic_through_renames() {
        let mut log = NameLog::default();
        log.record_batch(&[("_hoist1".into(), "B".into())]);
        log.mint("_hoist2");
        log.record_batch(&[("_hoist2".into(), "b".into())]);
        assert!(log.is_synthetic("b") && !log.is_synthetic("B"));
        assert_eq!(log.original_of("b"), None);
        assert_eq!(log.original_of("B"), Some("_hoist1"));
        assert!(log.is_original("_hoist1") && !log.is_original("_hoist2"));
    }

    /// A respelled host-visible name also blocks the fallback.
    #[test]
    fn naga_spelled_map_reads_the_emitter_suffixes() {
        let module = naga::front::wgsl::parse_str(
            "struct S1 { m1: f32 }\n\
             @group(0) @binding(0) var<uniform> A1: S1;\n\
             fn f1() -> f32 { return A1.m1; }\n\
             @fragment fn fs() -> @location(0) vec4f { return vec4f(f1()); }",
        )
        .expect("parses");
        let mut log = NameLog::default();
        log.record_batch(&[("tint".into(), "A1".into())]);
        let map = NameMap::assemble_naga_spelled(&module, &log);
        assert_eq!(map.globals["tint"], "A1_");
        assert_eq!(map.functions["f1"], "f1_");
        assert_eq!(map.structs["S1"].name, "S1_");
        assert_eq!(map.structs["S1"].members["m1"], "m1_");
        assert_eq!(map.entry_points["fs"], "fs");
        let info = crate::io::validate_module(&module).expect("valid");
        let text =
            naga::back::wgsl::write_string(&module, &info, naga::back::wgsl::WriterFlags::empty())
                .expect("naga prints it");
        for printed in ["A1_", "fn f1_", "struct S1_", "m1_"] {
            assert!(text.contains(printed), "{printed} in {text}");
        }
        assert_eq!(
            naga_respelled_interface_name(&module, &["A1".to_owned()], &[]),
            Some(("A1".to_owned(), "A1_".to_owned()))
        );
        assert_eq!(naga_respelled_interface_name(&module, &[], &[]), None);
    }

    #[test]
    fn identity_renames_are_not_recorded() {
        let mut log = NameLog::default();
        log.record_batch(&[("a".into(), "a".into())]);
        assert_eq!(log.original_of("a"), None);
    }
}
