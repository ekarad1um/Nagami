//! Short identifiers for renaming: bijective numeration, skipping every WGSL keyword, reserved
//! word, predeclared type and built-in function.

use rustc_hash::FxHashSet;
use std::collections::HashSet;

const RESERVED_SORTED_LEN: usize = WGSL_RESERVED.len() + WGSL_PREDECLARED.len();

/// `<str as Ord>` is not const-callable.
const fn const_str_lt(a: &str, b: &str) -> bool {
    let a = a.as_bytes();
    let b = b.as_bytes();
    let n = if a.len() < b.len() { a.len() } else { b.len() };
    let mut i = 0;
    while i < n {
        if a[i] != b[i] {
            return a[i] < b[i];
        }
        i += 1;
    }
    a.len() < b.len()
}

/// Both tables merged and sorted in const eval, so [`is_reserved`] binary-searches a `.rodata`
/// array: cheaper than hashing the short names it probes, whose compares end at the first byte.
/// The sources keep their curated order.
const RESERVED_SORTED: [&str; RESERVED_SORTED_LEN] = {
    let mut arr: [&str; RESERVED_SORTED_LEN] = [""; RESERVED_SORTED_LEN];
    let mut i = 0;
    while i < WGSL_RESERVED.len() {
        arr[i] = WGSL_RESERVED[i];
        i += 1;
    }
    let mut j = 0;
    while j < WGSL_PREDECLARED.len() {
        arr[WGSL_RESERVED.len() + j] = WGSL_PREDECLARED[j];
        j += 1;
    }
    // Insertion sort: quadratic, but at compile time.
    let mut k = 1;
    while k < RESERVED_SORTED_LEN {
        let mut m = k;
        while m > 0 && const_str_lt(arr[m], arr[m - 1]) {
            let tmp = arr[m];
            arr[m] = arr[m - 1];
            arr[m - 1] = tmp;
            m -= 1;
        }
        k += 1;
    }
    arr
};

/// Sorted and duplicate-free, or the build fails.
const _: () = {
    let mut i = 1;
    while i < RESERVED_SORTED_LEN {
        assert!(
            const_str_lt(RESERVED_SORTED[i - 1], RESERVED_SORTED[i]),
            "RESERVED_SORTED must be strictly ascending and duplicate-free"
        );
        i += 1;
    }
};

const FIRST_LETTERS: [char; 52] = [
    'A', 'a', 'B', 'b', 'C', 'c', 'D', 'd', 'E', 'e', 'F', 'f', 'G', 'g', 'H', 'h', 'I', 'i', 'J',
    'j', 'K', 'k', 'L', 'l', 'M', 'm', 'N', 'n', 'O', 'o', 'P', 'p', 'Q', 'q', 'R', 'r', 'S', 's',
    'T', 't', 'U', 'u', 'V', 'v', 'W', 'w', 'X', 'x', 'Y', 'y', 'Z', 'z',
];

const NEXT_LETTERS: [char; 63] = [
    'A', 'a', 'B', 'b', 'C', 'c', 'D', 'd', 'E', 'e', 'F', 'f', 'G', 'g', 'H', 'h', 'I', 'i', 'J',
    'j', 'K', 'k', 'L', 'l', 'M', 'm', 'N', 'n', 'O', 'o', 'P', 'p', 'Q', 'q', 'R', 'r', 'S', 's',
    'T', 't', 'U', 'u', 'V', 'v', 'W', 'w', 'X', 'x', 'Y', 'y', 'Z', 'z', '1', '2', '3', '4', '5',
    '6', '7', '8', '9', '0', '_',
];

// MARK: Reserved and predeclared tables

/// <https://www.w3.org/TR/WGSL/#keyword-summary> and
/// <https://www.w3.org/TR/WGSL/#reserved-words>.
const WGSL_RESERVED: &[&str] = &[
    // Keywords
    "alias",
    "break",
    "case",
    "const",
    "const_assert",
    "continue",
    "continuing",
    "default",
    "diagnostic",
    "discard",
    "else",
    "enable",
    "false",
    "fn",
    "for",
    "if",
    "let",
    "loop",
    "override",
    "return",
    "struct",
    "switch",
    "true",
    "var",
    "while",
    // Reserved words
    "NULL",
    "Self",
    "abstract",
    "active",
    "alignas",
    "alignof",
    "as",
    "asm",
    "asm_fragment",
    "async",
    "attribute",
    "auto",
    "await",
    "become",
    "binding_array",
    "cast",
    "catch",
    "class",
    "co_await",
    "co_return",
    "co_yield",
    "coherent",
    "column_major",
    "common",
    "compile",
    "compile_fragment",
    "concept",
    "const_cast",
    "consteval",
    "constexpr",
    "constinit",
    "crate",
    "debugger",
    "decltype",
    "delete",
    "demote",
    "demote_to_helper",
    "do",
    "dynamic_cast",
    "enum",
    "explicit",
    "export",
    "extends",
    "extern",
    "external",
    "fallthrough",
    "filter",
    "final",
    "finally",
    "friend",
    "from",
    "fxgroup",
    "get",
    "goto",
    "groupshared",
    "highp",
    "impl",
    "implements",
    "import",
    "in",
    "inline",
    "instanceof",
    "interface",
    "layout",
    "lowp",
    "macro",
    "macro_rules",
    "match",
    "mediump",
    "meta",
    "mod",
    "module",
    "move",
    "mut",
    "mutable",
    "namespace",
    "new",
    "nil",
    "noexcept",
    "noinline",
    "nointerpolation",
    "non_coherent",
    "noncoherent",
    "noperspective",
    "null",
    "nullptr",
    "of",
    "operator",
    "package",
    "packoffset",
    "partition",
    "pass",
    "patch",
    "pixelfragment",
    "precise",
    "precision",
    "premerge",
    "priv",
    "private",
    "protected",
    "pub",
    "public",
    "readonly",
    "ref",
    "regardless",
    "register",
    "reinterpret_cast",
    "require",
    "requires",
    "resource",
    "restrict",
    "self",
    "set",
    "shared",
    "sizeof",
    "smooth",
    "snorm",
    "static",
    "static_assert",
    "static_cast",
    "std",
    "subroutine",
    "super",
    "target",
    "template",
    "this",
    "thread_local",
    "throw",
    "trait",
    "try",
    "type",
    "typedef",
    "typeid",
    "typename",
    "typeof",
    "union",
    "unless",
    "unorm",
    "unsafe",
    "unsized",
    "use",
    "using",
    "varying",
    "virtual",
    "volatile",
    "wgsl",
    "where",
    "with",
    "writeonly",
    "yield",
];

/// Predeclared types and built-in functions a generated identifier must not
/// shadow: <https://www.w3.org/TR/WGSL/#predeclared-types> and
/// <https://www.w3.org/TR/WGSL/#builtin-functions>.
const WGSL_PREDECLARED: &[&str] = &[
    // Scalar types
    "bool",
    "f16",
    "f32",
    "f64",
    "i32",
    "i64",
    "u32",
    "u64",
    // Vector / matrix constructor types
    "vec2",
    "vec3",
    "vec4",
    "mat2x2",
    "mat2x3",
    "mat2x4",
    "mat3x2",
    "mat3x3",
    "mat3x4",
    "mat4x2",
    "mat4x3",
    "mat4x4",
    // Convenience type aliases
    "vec2i",
    "vec2u",
    "vec2f",
    "vec2h",
    "vec3i",
    "vec3u",
    "vec3f",
    "vec3h",
    "vec4i",
    "vec4u",
    "vec4f",
    "vec4h",
    "mat2x2f",
    "mat2x2h",
    "mat2x3f",
    "mat2x3h",
    "mat2x4f",
    "mat2x4h",
    "mat3x2f",
    "mat3x2h",
    "mat3x3f",
    "mat3x3h",
    "mat3x4f",
    "mat3x4h",
    "mat4x2f",
    "mat4x2h",
    "mat4x3f",
    "mat4x3h",
    "mat4x4f",
    "mat4x4h",
    // Composite / pointer types
    "array",
    "atomic",
    "ptr",
    // Sampler types
    "sampler",
    "sampler_comparison",
    // Texture types
    "texture_1d",
    "texture_2d",
    "texture_2d_array",
    "texture_3d",
    "texture_cube",
    "texture_cube_array",
    "texture_multisampled_2d",
    "texture_storage_1d",
    "texture_storage_2d",
    "texture_storage_2d_array",
    "texture_storage_3d",
    "texture_depth_2d",
    "texture_depth_2d_array",
    "texture_depth_cube",
    "texture_depth_cube_array",
    "texture_depth_multisampled_2d",
    "texture_external",
    // Built-in functions - value constructors / conversion
    "bitcast",
    // Built-in functions - logical
    "all",
    "any",
    "select",
    // Built-in functions - numeric
    "abs",
    "acos",
    "acosh",
    "asin",
    "asinh",
    "atan",
    "atan2",
    "atanh",
    "ceil",
    "clamp",
    "cos",
    "cosh",
    "countLeadingZeros",
    "countOneBits",
    "countTrailingZeros",
    "cross",
    "degrees",
    "determinant",
    "distance",
    "dot",
    "dot4I8Packed",
    "dot4U8Packed",
    "exp",
    "exp2",
    "extractBits",
    "faceForward",
    "firstLeadingBit",
    "firstTrailingBit",
    "floor",
    "fma",
    "fract",
    "frexp",
    "insertBits",
    "inverseSqrt",
    "ldexp",
    "length",
    "log",
    "log2",
    "max",
    "min",
    "mix",
    "modf",
    "normalize",
    "pow",
    "quantizeToF16",
    "radians",
    "reflect",
    "refract",
    "reverseBits",
    "round",
    "saturate",
    "sign",
    "sin",
    "sinh",
    "smoothstep",
    "sqrt",
    "step",
    "tan",
    "tanh",
    "transpose",
    "trunc",
    // Built-in functions - derivative
    "dpdx",
    "dpdxCoarse",
    "dpdxFine",
    "dpdy",
    "dpdyCoarse",
    "dpdyFine",
    "fwidth",
    "fwidthCoarse",
    "fwidthFine",
    // Built-in functions - texture
    "textureDimensions",
    "textureGather",
    "textureGatherCompare",
    "textureLoad",
    "textureNumLayers",
    "textureNumLevels",
    "textureNumSamples",
    "textureSample",
    "textureSampleBaseClampToEdge",
    "textureSampleBias",
    "textureSampleCompare",
    "textureSampleCompareLevel",
    "textureSampleGrad",
    "textureSampleLevel",
    "textureStore",
    // Built-in functions - data packing / unpacking
    "pack2x16float",
    "pack2x16snorm",
    "pack2x16unorm",
    "pack4x8snorm",
    "pack4x8unorm",
    "pack4xI8",
    "pack4xI8Clamp",
    "pack4xU8",
    "pack4xU8Clamp",
    "unpack2x16float",
    "unpack2x16snorm",
    "unpack2x16unorm",
    "unpack4x8snorm",
    "unpack4x8unorm",
    "unpack4xI8",
    "unpack4xU8",
    // Built-in functions - synchronization
    "storageBarrier",
    "textureBarrier",
    "workgroupBarrier",
    "workgroupUniformLoad",
    // Built-in functions - array
    "arrayLength",
    // Built-in functions - atomic
    "atomicAdd",
    "atomicAnd",
    "atomicCompareExchangeWeak",
    "atomicExchange",
    "atomicLoad",
    "atomicMax",
    "atomicMin",
    "atomicOr",
    "atomicStore",
    "atomicSub",
    "atomicXor",
    // Built-in functions - texture atomics
    "textureAtomicAdd",
    "textureAtomicAnd",
    "textureAtomicMax",
    "textureAtomicMin",
    "textureAtomicOr",
    "textureAtomicXor",
    // Built-in functions - subgroup
    "subgroupAdd",
    "subgroupAll",
    "subgroupAnd",
    "subgroupAny",
    "subgroupBallot",
    "subgroupBarrier",
    "subgroupBroadcast",
    "subgroupBroadcastFirst",
    "subgroupElect",
    "subgroupExclusiveAdd",
    "subgroupExclusiveMul",
    "subgroupInclusiveAdd",
    "subgroupInclusiveMul",
    "subgroupMax",
    "subgroupMin",
    "subgroupMul",
    "subgroupOr",
    "subgroupShuffle",
    "subgroupShuffleDown",
    "subgroupShuffleUp",
    "subgroupShuffleXor",
    "subgroupXor",
    // Built-in functions - quad
    "quadBroadcast",
    "quadSwapDiagonal",
    "quadSwapX",
    "quadSwapY",
    // Built-in functions - ray query
    "rayQueryConfirmIntersection",
    "rayQueryGenerateIntersection",
    "rayQueryGetCandidateIntersection",
    "rayQueryGetCommittedIntersection",
    "rayQueryInitialize",
    "rayQueryProceed",
    "rayQueryTerminate",
    // Predeclared ray-query / acceleration structure types
    "ray_query",
    "acceleration_structure",
    "RayDesc",
    "RayIntersection",
];

// MARK: Module name census

/// Every named module-scope declaration the rename pass owns, then with `types` every type name
/// (the generator's namespace).  A callback, not an iterator: each caller's adapters would
/// instantiate the chain again.
pub(crate) fn for_each_module_name<'m>(
    module: &'m naga::Module,
    types: bool,
    name: &mut dyn FnMut(&'m str),
) {
    let names = module.constants.iter().map(|(_, c)| &c.name);
    let names = names.chain(module.overrides.iter().map(|(_, o)| &o.name));
    let names = names.chain(module.global_variables.iter().map(|(_, g)| &g.name));
    let names = names.chain(module.functions.iter().map(|(_, f)| &f.name));
    for n in names.flatten() {
        name(n);
    }
    for ep in &module.entry_points {
        name(&ep.name);
    }
    if types {
        for (_, ty) in module.types.iter() {
            if let Some(n) = &ty.name {
                name(n);
            }
        }
    }
}

pub(crate) fn for_each_struct_member_name<'m>(
    module: &'m naga::Module,
    name: &mut dyn FnMut(&'m str),
) {
    for (_, ty) in module.types.iter() {
        if let naga::TypeInner::Struct { members, .. } = &ty.inner {
            for n in members.iter().filter_map(|m| m.name.as_deref()) {
                name(n);
            }
        }
    }
}

/// Argument and local names, which shadow a module-scope name minted equal to one.
pub(crate) fn for_each_local_name<'f>(func: &'f naga::Function, name: &mut dyn FnMut(&'f str)) {
    for n in func.arguments.iter().filter_map(|a| a.name.as_deref()) {
        name(n);
    }
    for (_, local) in func.local_variables.iter() {
        if let Some(n) = local.name.as_deref() {
            name(n);
        }
    }
}

// MARK: Name generation

/// Bijective numeration over [`FIRST_LETTERS`], then [`NEXT_LETTERS`]: distinct counters give
/// distinct names.
fn name_from_counter(counter: usize) -> String {
    let mut id = counter;
    let mut name = String::from(FIRST_LETTERS[id % FIRST_LETTERS.len()]);
    id /= FIRST_LETTERS.len();
    while id > 0 {
        id -= 1;
        name.push(NEXT_LETTERS[id % NEXT_LETTERS.len()]);
        id /= NEXT_LETTERS.len();
    }
    name
}

fn is_reserved(name: &str) -> bool {
    RESERVED_SORTED.binary_search(&name).is_ok()
}

/// Advance `counter` to the next identifier that is neither a WGSL
/// reserved nor a predeclared name.
pub fn next_name(counter: &mut usize) -> String {
    loop {
        let name = name_from_counter(*counter);
        *counter += 1;
        if !is_reserved(&name) {
            return name;
        }
    }
}

/// [`next_name`] skipping `used` as well; the result is not inserted.
pub fn next_name_unique(counter: &mut usize, used: &HashSet<String>) -> String {
    loop {
        let name = next_name(counter);
        if !used.contains(&name) {
            return name;
        }
    }
}

/// [`next_name_unique`] that also claims the name in `used`.
pub fn next_name_insert(counter: &mut usize, used: &mut HashSet<String>) -> String {
    loop {
        let name = next_name(counter);
        if used.insert(name.clone()) {
            return name;
        }
    }
}

// MARK: Short-name scope

/// How many of the generator's first names a [`ShortNames`] tracks: the single letters and the
/// two-letter names through the `..i` series, more than a module and its locals hold.
const SHORT_NAMES: usize = 1024;

/// Which of the generator's first [`SHORT_NAMES`] names a scope holds, so the shortest free name
/// is a word scan, not a hash probe per name walked past.  Exact: the first clear bit that is not
/// a reserved word is what [`next_name_unique`] returns.
#[derive(Clone, Copy, Default)]
pub(crate) struct ShortNames([u64; SHORT_NAMES / 64]);

impl ShortNames {
    fn insert(&mut self, name: &str) {
        if let Some(counter) = short_counter(name) {
            self.set(counter);
        }
    }

    fn set(&mut self, counter: usize) {
        self.0[counter / 64] |= 1 << (counter % 64);
    }

    fn union_with(&mut self, other: &Self) {
        for (word, more) in self.0.iter_mut().zip(&other.0) {
            *word |= more;
        }
    }

    fn first_free(mut self) -> Option<String> {
        loop {
            let (word, bits) = self
                .0
                .iter()
                .enumerate()
                .find(|(_, bits)| **bits != u64::MAX)?;
            let counter = word * 64 + (!bits).trailing_zeros() as usize;
            let name = name_from_counter(counter);
            if !is_reserved(&name) {
                return Some(name);
            }
            self.set(counter);
        }
    }
}

/// The counter [`name_from_counter`] maps to `name`, when below [`SHORT_NAMES`]; a longer name or
/// one outside the alphabet (a leading `_`) has no bit.
fn short_counter(name: &str) -> Option<usize> {
    let mut chars = name.chars();
    let first = chars
        .next()
        .and_then(|c| FIRST_LETTERS.iter().position(|&l| l == c))?;
    let counter = match chars.next() {
        None => first,
        Some(second) if chars.next().is_none() => {
            let next = NEXT_LETTERS.iter().position(|&l| l == second)?;
            first + FIRST_LETTERS.len() * (next + 1)
        }
        Some(_) => return None,
    };
    (counter < SHORT_NAMES).then_some(counter)
}

/// The names a module-scope minting must dodge: [`ShortNames`] for the
/// scan and the full set for the search past them.
#[derive(Clone, Default)]
pub(crate) struct NameScope {
    short: ShortNames,
    all: HashSet<String>,
    /// The counter below which every name past the short ones is in `all`, where the search past
    /// them resumes; names are only added, so it only rises (restarting would be quadratic).
    long_floor: std::cell::Cell<usize>,
}

impl NameScope {
    pub(crate) fn insert(&mut self, name: String) {
        self.short.insert(&name);
        self.all.insert(name);
    }

    pub(crate) fn contains(&self, name: &str) -> bool {
        self.all.contains(name)
    }
}

impl Extend<String> for NameScope {
    fn extend<I: IntoIterator<Item = String>>(&mut self, names: I) {
        for name in names {
            self.insert(name);
        }
    }
}

impl FromIterator<String> for NameScope {
    fn from_iter<I: IntoIterator<Item = String>>(names: I) -> Self {
        let mut scope = Self::default();
        scope.extend(names);
        scope
    }
}

/// One function's argument and local names.
pub(crate) struct LocalNames<'a> {
    short: ShortNames,
    /// Every name, merged into one set per search past the short names.
    names: Vec<&'a str>,
}

impl<'a> LocalNames<'a> {
    pub(crate) fn of(func: &'a naga::Function) -> Self {
        let mut names: Vec<&str> = Vec::new();
        for_each_local_name(func, &mut |name| names.push(name));
        let mut short = ShortNames::default();
        for name in &names {
            short.insert(name);
        }
        Self { short, names }
    }
}

/// The shortest name free in `scope` and the `locals` of every function `in_scope` selects: the
/// first clear bit of their [`ShortNames`], else the first longer name no set holds.
pub(crate) fn shortest_free_name(
    scope: &NameScope,
    locals: &[LocalNames<'_>],
    in_scope: &dyn Fn(usize) -> bool,
) -> String {
    let mut short = scope.short;
    let selected = || locals.iter().enumerate().filter(|(i, _)| in_scope(*i));
    for (_, function) in selected() {
        short.union_with(&function.short);
    }
    if let Some(name) = short.first_free() {
        return name;
    }
    // One merged set: a probe per candidate, not one per function per candidate.
    let taken: FxHashSet<&str> = selected()
        .flat_map(|(_, function)| function.names.iter().copied())
        .collect();
    let mut counter = scope.long_floor.get().max(SHORT_NAMES);
    // The floor passes only names the scope itself holds: a local's name is
    // free for another selection of functions.
    let mut raise_floor = true;
    loop {
        let name = next_name(&mut counter);
        if scope.all.contains(&name) {
            if raise_floor {
                scope.long_floor.set(counter);
            }
            continue;
        }
        if taken.contains(name.as_str()) {
            raise_floor = false;
            continue;
        }
        return name;
    }
}

// MARK: Tests

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_names_are_single_letters() {
        let mut counter = 0;
        assert_eq!(next_name(&mut counter), "A");
        assert_eq!(next_name(&mut counter), "a");
        assert_eq!(next_name(&mut counter), "B");
        assert_eq!(next_name(&mut counter), "b");
    }

    #[test]
    fn never_produces_wgsl_reserved_words() {
        let mut counter = 0;
        for _ in 0..5000 {
            let name = next_name(&mut counter);
            assert!(
                !is_reserved(&name),
                "generated name \"{name}\" at counter {} is a WGSL reserved word",
                counter - 1
            );
        }
    }

    #[test]
    fn unique_skips_used_names() {
        let mut counter = 0;
        let mut used = HashSet::new();
        used.insert("A".to_string());
        let name = next_name_unique(&mut counter, &used);
        assert_eq!(name, "a", "should skip 'A' which is in used set");
    }

    #[test]
    fn insert_adds_to_used_set() {
        let mut counter = 0;
        let mut used = HashSet::new();
        let name = next_name_insert(&mut counter, &mut used);
        assert_eq!(name, "A");
        assert!(used.contains("A"));
    }

    /// `if`, a reserved short name, is skipped as `next_name` skips it.
    #[test]
    fn short_names_mirror_the_counter() {
        for counter in 0..SHORT_NAMES {
            let name = name_from_counter(counter);
            assert_eq!(short_counter(&name), Some(counter), "{name}");
        }
        assert_eq!(short_counter(&name_from_counter(SHORT_NAMES)), None);
        assert_eq!(short_counter("_A"), None);
        assert_eq!(short_counter("AAA"), None);
        assert_eq!(short_counter(""), None);

        let reserved = short_counter("if").expect("a two-letter reserved word in range");
        let mut scope = NameScope::default();
        scope.extend((0..reserved).map(name_from_counter));
        assert_eq!(
            shortest_free_name(&scope, &[], &|_| false),
            name_from_counter(reserved + 1)
        );
    }

    #[test]
    fn the_shortest_free_name_scans_then_searches() {
        let module = naga::front::wgsl::parse_str(&format!(
            "fn f(a: i32) {{ var {}: i32; }}",
            name_from_counter(SHORT_NAMES)
        ))
        .expect("parse failed");
        let locals: Vec<LocalNames> = module
            .functions
            .iter()
            .map(|(_, f)| LocalNames::of(f))
            .collect();
        let mut scope = NameScope::default();
        assert_eq!(shortest_free_name(&scope, &locals, &|_| true), "A");
        scope.insert("A".into());
        assert_eq!(shortest_free_name(&scope, &locals, &|_| false), "a");
        assert_eq!(shortest_free_name(&scope, &locals, &|_| true), "B");
        scope.extend((0..SHORT_NAMES).map(name_from_counter));
        assert_eq!(
            shortest_free_name(&scope, &[], &|_| true),
            name_from_counter(SHORT_NAMES)
        );
        assert_eq!(
            shortest_free_name(&scope, &locals, &|_| true),
            name_from_counter(SHORT_NAMES + 1)
        );
    }

    #[test]
    fn predeclared_type_names_are_reserved() {
        for name in &[
            "bool", "f32", "i32", "u32", "vec2", "vec3", "vec4", "mat4x4", "array", "atomic",
            "ptr", "sampler",
        ] {
            assert!(
                is_reserved(name),
                "predeclared type name \"{name}\" should be reserved"
            );
        }
    }

    #[test]
    fn predeclared_builtin_names_are_reserved() {
        for name in &[
            "abs", "sin", "cos", "dot", "min", "max", "mix", "pow", "exp", "log", "select", "clamp",
        ] {
            assert!(
                is_reserved(name),
                "predeclared built-in function name \"{name}\" should be reserved"
            );
        }
    }

    /// Every pass treats [`is_reserved`] as the sole cannot-shadow oracle.
    #[test]
    fn extended_builtin_names_are_reserved() {
        for name in &[
            "atomicAdd",
            "atomicAnd",
            "atomicCompareExchangeWeak",
            "atomicExchange",
            "atomicLoad",
            "atomicMax",
            "atomicMin",
            "atomicOr",
            "atomicStore",
            "atomicSub",
            "atomicXor",
            "textureAtomicAdd",
            "textureAtomicAnd",
            "textureAtomicMax",
            "textureAtomicMin",
            "textureAtomicOr",
            "textureAtomicXor",
            "subgroupAdd",
            "subgroupAll",
            "subgroupAnd",
            "subgroupAny",
            "subgroupBallot",
            "subgroupBarrier",
            "subgroupBroadcast",
            "subgroupBroadcastFirst",
            "subgroupElect",
            "subgroupExclusiveAdd",
            "subgroupExclusiveMul",
            "subgroupInclusiveAdd",
            "subgroupInclusiveMul",
            "subgroupMax",
            "subgroupMin",
            "subgroupMul",
            "subgroupOr",
            "subgroupShuffle",
            "subgroupShuffleDown",
            "subgroupShuffleUp",
            "subgroupShuffleXor",
            "subgroupXor",
            "quadBroadcast",
            "quadSwapDiagonal",
            "quadSwapX",
            "quadSwapY",
            "rayQueryConfirmIntersection",
            "rayQueryGenerateIntersection",
            "rayQueryGetCandidateIntersection",
            "rayQueryGetCommittedIntersection",
            "rayQueryInitialize",
            "rayQueryProceed",
            "rayQueryTerminate",
            "ray_query",
            "acceleration_structure",
            "RayDesc",
            "RayIntersection",
            "textureBarrier",
            "pack4xI8",
            "pack4xI8Clamp",
            "pack4xU8",
            "pack4xU8Clamp",
            "unpack4xI8",
            "unpack4xU8",
            "textureSampleBaseClampToEdge",
        ] {
            assert!(
                is_reserved(name),
                "extended built-in name \"{name}\" must be reserved",
            );
        }
    }

    #[test]
    fn predeclared_list_has_no_duplicates() {
        let mut seen = HashSet::new();
        for &name in WGSL_PREDECLARED {
            assert!(
                seen.insert(name),
                "duplicate entry in WGSL_PREDECLARED: {name:?}",
            );
        }
    }

    #[test]
    fn reserved_list_has_no_duplicates() {
        let mut seen = HashSet::new();
        for &name in WGSL_RESERVED {
            assert!(
                seen.insert(name),
                "duplicate entry in WGSL_RESERVED: {name:?}",
            );
        }
    }

    /// Checks the const sort against `str`'s own `Ord`, which the `const _`
    /// assertion (built on `const_str_lt`) cannot.
    #[test]
    fn reserved_table_is_sorted_and_unique() {
        let table: &[&str] = &RESERVED_SORTED;
        assert_eq!(
            table.len(),
            WGSL_RESERVED.len() + WGSL_PREDECLARED.len(),
            "merged table length must equal sum of source lists",
        );
        for window in table.windows(2) {
            assert!(
                window[0] < window[1],
                "RESERVED_SORTED is not strictly ascending: {:?} >= {:?}",
                window[0],
                window[1],
            );
        }
    }

    #[test]
    fn is_reserved_matches_source_lists() {
        for &name in WGSL_RESERVED.iter().chain(WGSL_PREDECLARED.iter()) {
            assert!(is_reserved(name), "{name:?} should be reserved");
        }
        for name in &["A", "a", "B", "b", "Aa", "zz", "x_1"] {
            assert!(!is_reserved(name), "{name:?} should NOT be reserved");
        }
    }
}
