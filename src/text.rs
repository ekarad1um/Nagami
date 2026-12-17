//! Lexical WGSL scans (comments, directives, whole tokens, tint's depth limits) and the
//! parser-free compaction the bailout paths ship; nothing here touches naga.

use std::borrow::Cow;
use std::ops::Range;

/// Lone `\r` to `\n`, `\r\n` kept.  Byte-level: `0x0D` never occurs inside a multi-byte UTF-8
/// sequence, so every match is a char boundary.
pub(crate) fn normalize_line_endings(source: &str) -> Cow<'_, str> {
    let bytes = source.as_bytes();
    let lone_cr_at = |i: usize| bytes[i] == b'\r' && bytes.get(i + 1) != Some(&b'\n');
    if !source.contains('\r') || !(0..bytes.len()).any(lone_cr_at) {
        return Cow::Borrowed(source);
    }
    let mut out = String::with_capacity(source.len());
    let mut i = 0;
    while i < bytes.len() {
        if lone_cr_at(i) {
            out.push('\n');
            i += 1;
        } else {
            let start = i;
            while i < bytes.len() && !lone_cr_at(i) {
                i += 1;
            }
            out.push_str(&source[start..i]);
        }
    }
    Cow::Owned(out)
}

fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Token<'a> {
    /// `_`, ASCII alphanumerics and any non-blankspace non-ASCII char: WGSL identifiers are XID,
    /// and outside comments no other token holds a non-ASCII char.
    Word(&'a str),
    /// Any other char, which is ASCII, one per token; blankspace only separates.
    Punct(u8),
}

/// The one lexer of the scans over comment-stripped text, so they agree on where a word ends.
struct Tokens<'a> {
    text: &'a str,
    pos: usize,
}

impl<'a> Tokens<'a> {
    fn new(cleaned: &'a str) -> Self {
        Self {
            text: cleaned,
            pos: 0,
        }
    }
}

impl<'a> Iterator for Tokens<'a> {
    type Item = Token<'a>;

    /// Decodes only non-ASCII chars; inlined, as the self-check scans every text.
    #[inline(always)]
    fn next(&mut self) -> Option<Token<'a>> {
        let bytes = self.text.as_bytes();
        let mut pos = self.pos;
        let token = loop {
            let Some(&b) = bytes.get(pos) else {
                self.pos = pos;
                return None;
            };
            let start = pos;
            if is_ident_char(b) {
                pos += 1;
            } else if b.is_ascii() {
                pos += 1;
                if matches!(b, b' ' | b'\t'..=b'\r') {
                    continue;
                }
                break Token::Punct(b);
            } else {
                let c = self.text[pos..].chars().next()?;
                pos += c.len_utf8();
                if is_wgsl_blankspace(c) {
                    continue;
                }
            }
            while let Some(&b) = bytes.get(pos) {
                if is_ident_char(b) {
                    pos += 1;
                } else if b.is_ascii() {
                    break;
                } else {
                    let Some(c) = self.text[pos..].chars().next() else {
                        break;
                    };
                    if is_wgsl_blankspace(c) {
                        break;
                    }
                    pos += c.len_utf8();
                }
            }
            break Token::Word(&self.text[start..pos]);
        };
        self.pos = pos;
        Some(token)
    }
}

/// WGSL line breaks: LF, VT, FF, CR, and NEL (U+0085), LS (U+2028), PS (U+2029) in UTF-8.
fn wgsl_line_break_at(bytes: &[u8], i: usize) -> bool {
    match bytes[i] {
        0x0A..=0x0D => true,
        0xC2 => bytes.get(i + 1) == Some(&0x85),
        0xE2 => {
            bytes.get(i + 1) == Some(&0x80) && matches!(bytes.get(i + 2), Some(&0xA8) | Some(&0xA9))
        }
        _ => false,
    }
}

/// Comments, and the content of a string literal (`debugPrintf`'s format, whose slashes and words
/// are no code), blanked to spaces: what stays is code alone, a string its two quotes.  Byte
/// offsets and `\n`s are kept for positional diagnostics.
pub(crate) fn strip_wgsl_comments(source: &str) -> Cow<'_, str> {
    if !source.contains("//") && !source.contains("/*") && !source.contains('"') {
        return Cow::Borrowed(source);
    }
    let bytes = source.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let stop = bytes[i..]
            .iter()
            .position(|&b| b == b'/' || b == b'"')
            .map_or(bytes.len(), |p| i + p);
        out.extend_from_slice(&bytes[i..stop]);
        i = stop;
        if i >= bytes.len() {
            break;
        }
        if bytes[i] == b'"' {
            // A string ends at the next quote no backslash escapes, as naga lexes it; an unclosed
            // one, an error there, runs to the end.
            out.push(b'"');
            i += 1;
            let mut escaped = false;
            while i < bytes.len() {
                let b = bytes[i];
                i += 1;
                if b == b'"' && !escaped {
                    out.push(b'"');
                    break;
                }
                escaped = b == b'\\' && !escaped;
                out.push(if b == b'\n' { b'\n' } else { b' ' });
            }
        } else if bytes.get(i + 1) == Some(&b'/') {
            // Any WGSL line break ends it: stopping at `\n` alone would blank live code after a
            // lone `\r`.
            while i < bytes.len() && !wgsl_line_break_at(bytes, i) {
                out.push(b' ');
                i += 1;
            }
        } else if bytes.get(i + 1) == Some(&b'*') {
            // Block comments nest: closing at the inner `*/` would expose commented text.
            out.extend_from_slice(b"  ");
            i += 2;
            let mut depth: u32 = 1;
            while i + 1 < bytes.len() && depth > 0 {
                if bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    depth += 1;
                    out.extend_from_slice(b"  ");
                    i += 2;
                } else if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    depth -= 1;
                    out.extend_from_slice(b"  ");
                    i += 2;
                } else {
                    out.push(if bytes[i] == b'\n' { b'\n' } else { b' ' });
                    i += 1;
                }
            }
            if depth > 0 {
                // Unterminated: blank the rest, keeping the byte count.
                while i < bytes.len() {
                    out.push(if bytes[i] == b'\n' { b'\n' } else { b' ' });
                    i += 1;
                }
            }
        } else {
            out.push(b'/');
            i += 1;
        }
    }
    // Blanked bytes turn ASCII and the rest is copied in runs cut at ASCII bytes: valid UTF-8.
    Cow::Owned(String::from_utf8(out).expect("comment stripping preserves UTF-8"))
}

/// Each needs `enable f16;`, though only `f16` contains the substring.
fn is_f16_type_token(tok: &[u8]) -> bool {
    matches!(
        tok,
        b"f16"
            | b"vec2h"
            | b"vec3h"
            | b"vec4h"
            | b"mat2x2h"
            | b"mat2x3h"
            | b"mat2x4h"
            | b"mat3x2h"
            | b"mat3x3h"
            | b"mat3x4h"
            | b"mat4x2h"
            | b"mat4x3h"
            | b"mat4x4h"
    )
}

#[cfg(test)]
pub(crate) fn references_f16_token(source: &str) -> bool {
    float_types_referenced(&strip_wgsl_comments(source)).f16
}

/// The enable-gated float types a text spells.
#[derive(Default)]
pub(crate) struct FloatTypes {
    pub(crate) f16: bool,
    pub(crate) f64: bool,
}

/// What comment-stripped `cleaned` spells, found in one pass because a source can be megabytes:
/// `f16`, a half-precision alias (`vec2h` .. `mat4x4h`) or an `h`-suffixed literal (`1.0h`,
/// `0x1p2h`); `f64` or an `lf`-suffixed literal (`1.0lf`).  Whole words only (`myf16var` and
/// `mesh` never trigger).  A false positive is harmless before naga's parse (the emitter drops an
/// unused directive) but a hard error at a preamble's guard.
pub(crate) fn float_types_referenced(cleaned: &str) -> FloatTypes {
    let mut found = FloatTypes::default();
    // A numeric literal splits at `.` and an exponent sign, so its last word
    // carries the suffix: a digit-led word, or one right after the `.` of a
    // digit-led word (`1.h`, `1.e4h`).  No identifier starts with a digit.
    let mut number_before = false;
    let mut dot_after_number = false;
    for token in Tokens::new(cleaned) {
        match token {
            Token::Word(word) => {
                let bytes = word.as_bytes();
                let literal = bytes[0].is_ascii_digit() || dot_after_number;
                found.f16 |= is_f16_type_token(bytes) || (literal && word.ends_with('h'));
                found.f64 |= bytes == b"f64" || (literal && word.ends_with("lf"));
                if found.f16 && found.f64 {
                    break;
                }
                number_before = bytes[0].is_ascii_digit();
                dot_after_number = false;
            }
            Token::Punct(c) => {
                dot_after_number = c == b'.' && number_before;
                number_before = false;
            }
        }
    }
    found
}

#[cfg(test)]
pub(crate) fn has_enable_f16_directive(source: &str) -> bool {
    has_enable_directive(source, "f16")
}

#[cfg(test)]
fn has_enable_directive(source: &str, ext: &str) -> bool {
    cleaned_has_enable_directive(&strip_wgsl_comments(source), ext)
}

/// WGSL blankspace, VT included, which `is_ascii_whitespace` omits (`enable<VT>f16;` is valid).
pub(crate) fn is_wgsl_blankspace(c: char) -> bool {
    matches!(c, '\u{20}' | '\u{09}'..='\u{0D}')
        || matches!(
            c,
            '\u{85}' | '\u{200E}' | '\u{200F}' | '\u{2028}' | '\u{2029}'
        )
}

/// Whether comment-stripped `cleaned` enables `ext`, alone or in a list, in any directive however
/// laid out: a false negative is a hard error on valid input at a preamble's guard.
pub(crate) fn cleaned_has_enable_directive(cleaned: &str, ext: &str) -> bool {
    for segment in cleaned.split(';') {
        let Some(list) = segment
            .trim_start_matches(is_wgsl_blankspace)
            .strip_prefix("enable")
        else {
            continue;
        };
        // Blankspace, line breaks included, ends the keyword (`enablef16` is an identifier).
        if !list.starts_with(is_wgsl_blankspace) {
            continue;
        }
        if list
            .split(',')
            .any(|e| e.trim_matches(is_wgsl_blankspace) == ext)
        {
            return true;
        }
    }
    false
}

/// Byte spans to blank so every entry `blank` names leaves each `requires` of comment-stripped
/// `cleaned`'s leading directive block (one after a declaration is naga's to reject): the whole
/// directive when it lists nothing else, else each such entry up to the next entry (a last one
/// from the previous entry to the `;`).
pub(crate) fn requires_entry_spans(
    cleaned: &str,
    blank: &dyn Fn(&str) -> bool,
) -> Vec<Range<usize>> {
    if !cleaned.contains("requires") {
        return Vec::new();
    }
    let directives = split_directives(cleaned).0;
    let mut spans = Vec::new();
    let mut start = 0;
    for (semi, _) in directives.match_indices(';') {
        let segment = &directives[start..semi];
        let trimmed = segment.trim_start_matches(is_wgsl_blankspace);
        let keyword = start + (segment.len() - trimmed.len());
        start = semi + 1;
        let Some(list) = trimmed.strip_prefix("requires") else {
            continue;
        };
        if !list.starts_with(is_wgsl_blankspace) {
            continue;
        }
        // Trimmed bounds of each entry; an empty one is a trailing comma.
        let mut entries: Vec<(usize, usize)> = Vec::new();
        let mut pos = semi - list.len();
        for raw in list.split(',') {
            let s = pos + (raw.len() - raw.trim_start_matches(is_wgsl_blankspace).len());
            let e = s + raw.trim_matches(is_wgsl_blankspace).len();
            if s < e {
                entries.push((s, e));
            }
            pos += raw.len() + 1;
        }
        let blanked = |&(s, e): &(usize, usize)| blank(&directives[s..e]);
        if !entries.is_empty() && entries.iter().all(blanked) {
            spans.push(keyword..semi + 1);
            continue;
        }
        // Some entry stays (else the whole directive was blanked), so a
        // last blanked entry always has a predecessor.
        for (k, entry) in entries.iter().enumerate().filter(|(_, e)| blanked(e)) {
            spans.push(match entries.get(k + 1) {
                Some(&(next, _)) => entry.0..next,
                None => entries[k - 1].1..semi,
            });
        }
    }
    spans
}

/// Comments stripped and whitespace runs collapsed, for text that bypasses the generator (the
/// bailouts, naga's fallback).  A space stays only between two identifier chars (every non-ASCII
/// char counts: some XID members, U+2118, fail `is_alphanumeric`, and a spare space is harmless)
/// or where maximal munch would fuse two tokens: `- -x`, `+ +`, `& &x`, `| |`, `x / *p`; `> >`
/// joins, as template-list disambiguation reads nested `>>`.  Idempotent.  Text holding a string
/// literal, the one token whose blanks are content, comes back as it stands.
pub(crate) fn compact_wgsl_text(source: &str) -> String {
    let stripped = strip_wgsl_comments(source);
    if stripped.contains('"') {
        return source.to_owned();
    }
    let ident_ish = |c: char| c.is_ascii_alphanumeric() || c == '_' || !c.is_ascii();
    let mut out = String::with_capacity(stripped.len());
    let mut prev_char: Option<char> = None;
    for chunk in stripped.split_ascii_whitespace() {
        if let (Some(prev), Some(next)) = (prev_char, chunk.chars().next()) {
            let keep = (ident_ish(prev) && ident_ish(next))
                || (prev == next && matches!(prev, '-' | '+' | '&' | '|'))
                || (prev == '/' && matches!(next, '*' | '/'));
            if keep {
                out.push(' ');
            }
        }
        out.push_str(chunk);
        prev_char = chunk.chars().next_back();
    }
    out
}

/// Whether `token` is a whole word of comment-stripped `cleaned` (`my_binding_array` is not
/// `binding_array`).
pub(crate) fn cleaned_references_whole_token(cleaned: &str, token: &str) -> bool {
    cleaned.contains(token) && Tokens::new(cleaned).any(|t| t == Token::Word(token))
}

/// Index just past the `//` or nesting `/* */` comment at `i` (`len` when unterminated), else
/// `None`.
fn skip_comment(bytes: &[u8], i: usize, len: usize) -> Option<usize> {
    if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'/' {
        // Any WGSL line break ends it, or a directive after a `\r`-ended comment would be
        // swallowed and ship past a preamble's declarations.
        let mut j = i + 2;
        while j < len && !wgsl_line_break_at(bytes, j) {
            j += 1;
        }
        return Some(j);
    }
    if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'*' {
        let mut j = i + 2;
        let mut depth = 1usize;
        while j + 1 < len && depth > 0 {
            if bytes[j] == b'/' && bytes[j + 1] == b'*' {
                depth += 1;
                j += 2;
            } else if bytes[j] == b'*' && bytes[j + 1] == b'/' {
                depth -= 1;
                j += 2;
            } else {
                j += 1;
            }
        }
        return Some(if depth > 0 { len } else { j });
    }
    None
}

/// `source`'s leading `enable` / `requires` / `diagnostic` block, and the body after it.
pub(crate) fn split_directives(source: &str) -> (&str, &str) {
    let bytes = source.as_bytes();
    let len = bytes.len();
    // `boundary` moves only past a `;`-terminated directive: by `;`, not by line, as compact
    // output is one line (`enable f16;@fragment ...`).
    let mut boundary = 0usize;
    let mut pos = 0usize;
    loop {
        // Trivia is skipped without committing `boundary` (trivia before a declaration stays in
        // the body), by char through WGSL's non-ASCII blankspace.
        let mut scan = pos;
        loop {
            while let Some(c) = source[scan..].chars().next()
                && is_wgsl_blankspace(c)
            {
                scan += c.len_utf8();
            }
            if let Some(next) = skip_comment(bytes, scan, len) {
                scan = next;
                continue;
            }
            break;
        }
        if scan >= len {
            // Trivia-only source counts as all directives (harmless: no decls).
            boundary = len;
            break;
        }
        // The keyword ends at blankspace or a comment (`enable/**/f16;`), `diagnostic` also at
        // `(`; `enablef16` is an identifier.
        let rest = &source[scan..];
        let ends = |a: &str| {
            a.starts_with(is_wgsl_blankspace) || a.starts_with("//") || a.starts_with("/*")
        };
        let is_directive = if let Some(a) = rest.strip_prefix("enable") {
            ends(a)
        } else if let Some(a) = rest.strip_prefix("requires") {
            ends(a)
        } else if let Some(a) = rest.strip_prefix("diagnostic") {
            a.starts_with('(') || ends(a)
        } else {
            false
        };
        if !is_directive {
            break;
        }
        // Through the terminating `;`; a `;` inside a comment does not count.
        let mut j = scan;
        while j < len && bytes[j] != b';' {
            if let Some(next) = skip_comment(bytes, j, len) {
                j = next;
                continue;
            }
            j += 1;
        }
        if j >= len {
            // Unterminated directive (already-invalid WGSL): commit the rest.
            boundary = len;
            break;
        }
        // One trailing line break and the blank lines after it join the block.
        let mut k = j + 1;
        while k < len && (bytes[k] == b' ' || bytes[k] == b'\t') {
            k += 1;
        }
        let mut m = k;
        if m < len && bytes[m] == b'\r' {
            m += 1;
        }
        if m < len && bytes[m] == b'\n' {
            k = m + 1;
            loop {
                let mut x = k;
                while x < len && (bytes[x] == b' ' || bytes[x] == b'\t') {
                    x += 1;
                }
                let mut y = x;
                if y < len && bytes[y] == b'\r' {
                    y += 1;
                }
                if y < len && bytes[y] == b'\n' {
                    k = y + 1;
                } else {
                    break;
                }
            }
        }
        boundary = k;
        pos = k;
    }
    (&source[..boundary], &source[boundary..])
}

/// tint's statement nesting limit, which also bounds `else if` chains (`resolver.cc`
/// `kMaxStatementDepth`); naga has none.
pub(crate) const TINT_MAX_STATEMENT_DEPTH: usize = 127;

/// The deepest statement scope of `source`'s function bodies as tint's resolver counts it: a body
/// block is 1, a statement or block one more than its holder.  An `else` resolves inside its
/// `if`'s scope (an `else if` link costs one level, `else{if..}` two); a `continuing` block sits
/// at its loop body's statement level, a `case` one inside its `switch`, and `break if` is one
/// statement opening no body.  Lexical: in a function body every brace is a block (WGSL
/// expressions and statement headers hold none).
pub(crate) fn statement_depth(source: &str) -> usize {
    enum Frame {
        /// A block whose statements sit at `inner`; `if_depth` for the body
        /// of an `if` at that depth, which an `else` may follow.
        Block {
            inner: usize,
            if_depth: Option<usize>,
        },
        Switch {
            case_depth: usize,
        },
        /// A module-scope brace (a `struct`), not counted.
        Skip,
    }
    /// What the next `{` opens: a block at this depth, or the body of an `if` / `switch` at it.
    enum Pending {
        Block(usize),
        IfBody(usize),
        Switch(usize),
    }
    let cleaned = strip_wgsl_comments(source);
    let mut stack: Vec<Frame> = Vec::new();
    let mut pending: Option<Pending> = None;
    // Depths of the `if` whose body just closed and of the `else` read after it.
    let mut after_if: Option<usize> = None;
    let mut after_else: Option<usize> = None;
    let mut after_break = false;
    let mut max = 0;
    for token in Tokens::new(&cleaned) {
        let (word, punct) = match token {
            Token::Word(word) => (Some(word), None),
            Token::Punct(c) => (None, Some(c)),
        };
        let breaking = std::mem::replace(&mut after_break, word == Some("break"));
        if let Some(depth) = after_if.take()
            && word == Some("else")
        {
            after_else = Some(depth + 1);
            continue;
        }
        let chained = after_else.take();
        match (word, punct, stack.last()) {
            (Some("fn"), _, None) => pending = Some(Pending::Block(1)),
            (_, Some(b'{'), top) => {
                let frame = match (pending.take(), chained, top) {
                    (Some(Pending::IfBody(d)), _, _) => Frame::Block {
                        inner: d + 2,
                        if_depth: Some(d),
                    },
                    (Some(Pending::Block(d)), _, _) | (None, Some(d), _) => Frame::Block {
                        inner: d + 1,
                        if_depth: None,
                    },
                    (Some(Pending::Switch(d)), _, _) => Frame::Switch { case_depth: d + 1 },
                    (None, None, Some(Frame::Block { inner, .. })) => Frame::Block {
                        inner: inner + 1,
                        if_depth: None,
                    },
                    (None, None, _) => Frame::Skip,
                };
                if let Frame::Block { inner, .. } = frame {
                    max = max.max(inner - 1);
                }
                stack.push(frame);
            }
            (_, Some(b'}'), _) => {
                if let Some(Frame::Block {
                    if_depth: Some(d), ..
                }) = stack.pop()
                {
                    after_if = Some(d);
                }
            }
            (_, _, Some(Frame::Block { inner, .. })) if pending.is_none() => {
                let s = *inner;
                max = max.max(s);
                match word {
                    Some("if") if !breaking => {
                        let d = chained.unwrap_or(s);
                        max = max.max(d);
                        pending = Some(Pending::IfBody(d));
                    }
                    Some("loop" | "for" | "while") => pending = Some(Pending::Block(s + 1)),
                    Some("continuing") => pending = Some(Pending::Block(s)),
                    Some("switch") => pending = Some(Pending::Switch(s)),
                    _ => {}
                }
            }
            (Some("case" | "default"), _, Some(&Frame::Switch { case_depth }))
                if pending.is_none() =>
            {
                max = max.max(case_depth);
                pending = Some(Pending::Block(case_depth + 1));
            }
            _ => {}
        }
    }
    max
}

/// tint's parser recursion limit (`parser.cc` `kMaxParseDepth`); naga has none.
pub(crate) const TINT_MAX_PARSE_DEPTH: usize = 128;

/// Whether a `<` after `word` opens a template list: the predeclared generic types, `bitcast`
/// and `var`.  Exact names, as a user's may share a prefix (`texture_scale`).
fn takes_template(word: &str) -> bool {
    let b = word.as_bytes();
    matches!(
        word,
        "array"
            | "atomic"
            | "binding_array"
            | "bitcast"
            | "ptr"
            | "var"
            | "vec2"
            | "vec3"
            | "vec4"
            | "texture_1d"
            | "texture_2d"
            | "texture_2d_array"
            | "texture_3d"
            | "texture_cube"
            | "texture_cube_array"
            | "texture_multisampled_2d"
            | "texture_storage_1d"
            | "texture_storage_2d"
            | "texture_storage_2d_array"
            | "texture_storage_3d"
    ) || (b.len() == 6
        && word.starts_with("mat")
        && b[4] == b'x'
        && matches!(b[3], b'2'..=b'4')
        && matches!(b[5], b'2'..=b'4'))
}

/// The deepest parser recursion tint reaches on `source`, in frames: one for the statement or
/// declaration being read (tint's `sync`), one per open `{` `(` `[` or template list, one per
/// prefix operator until its operand ends, none for a binary operator (tint loops).  Braces and
/// expressions share this budget, which [`statement_depth`] and the generator's expression cap
/// each bound alone.  `-` `!` `~` `*` `&` is prefix unless an operand ends right before it, an `&`
/// after a binary one completes `&&`, and `{` ends every operand (`if !c {`).  Over by one where
/// the deepest expression sits in a block statement's header, which tint reads outside the
/// statement's frame; never under.  A template list still open at `)` `]` `}` `;` was a
/// comparison after a name read as a type (`t.texture_size < n`): one frame for that statement.
pub(crate) fn parse_depth(source: &str) -> usize {
    #[derive(Clone, Copy, PartialEq)]
    enum Frame {
        Bracket,
        Template,
        /// A prefix operator whose operand is still being read.
        Unary,
    }
    /// Any token but a bracket, a `.`, a name or a template list's `<` ends
    /// the operand of the prefix operators open on top.
    fn end_unary(stack: &mut Vec<Frame>) {
        while stack.last() == Some(&Frame::Unary) {
            stack.pop();
        }
    }
    /// A closing bracket or a `;` closes what a misread `<` left open too.
    fn end_templates(stack: &mut Vec<Frame>) {
        end_unary(stack);
        while stack.last() == Some(&Frame::Template) {
            stack.pop();
        }
    }
    let cleaned = strip_wgsl_comments(source);
    let mut stack: Vec<Frame> = Vec::new();
    let mut max = 0;
    let mut after_operand = false;
    let mut after_binary_amp = false;
    let mut prev_word: Option<&str> = None;
    for token in Tokens::new(&cleaned) {
        let c = match token {
            Token::Word(word) => {
                after_operand = !matches!(word, "return" | "if" | "while" | "switch" | "case");
                after_binary_amp = false;
                prev_word = Some(word);
                continue;
            }
            Token::Punct(c) => c,
        };
        let word = prev_word.take();
        let operand_before = std::mem::replace(&mut after_operand, false);
        let amp_pair = std::mem::replace(&mut after_binary_amp, false) && c == b'&';
        let opened = match c {
            b'-' | b'!' | b'~' | b'*' | b'&' if !operand_before && !amp_pair => Frame::Unary,
            b'(' | b'[' => Frame::Bracket,
            // WGSL's template discovery never spans a `{`: a `<` after a type-named member
            // (`u.vec2 < x {`) opened no list.
            b'{' => {
                end_templates(&mut stack);
                Frame::Bracket
            }
            b'<' if word.is_some_and(takes_template) => Frame::Template,
            b'>' if stack.last() == Some(&Frame::Template) => {
                stack.pop();
                after_operand = true;
                continue;
            }
            b')' | b']' | b'}' => {
                end_templates(&mut stack);
                if stack.last() == Some(&Frame::Bracket) {
                    stack.pop();
                }
                after_operand = c != b'}';
                continue;
            }
            b'.' => continue,
            b';' => {
                end_templates(&mut stack);
                continue;
            }
            _ => {
                end_unary(&mut stack);
                after_binary_amp = c == b'&' && !amp_pair;
                continue;
            }
        };
        stack.push(opened);
        max = max.max(1 + stack.len());
    }
    max
}

/// The names of `source`'s module-scope `const`s, in order; lexical, as a module-scope brace opens
/// only a function or struct body.
pub(crate) fn module_const_names(source: &str) -> Vec<String> {
    let cleaned = strip_wgsl_comments(source);
    let mut names = Vec::new();
    let mut depth = 0usize;
    let mut after_const = false;
    for token in Tokens::new(&cleaned) {
        match token {
            Token::Word(word) => {
                if std::mem::take(&mut after_const) {
                    names.push(word.to_owned());
                } else {
                    after_const = depth == 0 && word == "const";
                }
            }
            Token::Punct(c) => {
                after_const = false;
                match c {
                    b'{' => depth += 1,
                    b'}' => depth = depth.saturating_sub(1),
                    _ => {}
                }
            }
        }
    }
    names
}

/// `fragments` concatenated, each non-empty one `\n`-terminated.
pub(crate) fn join_with_newline(fragments: &[&str]) -> String {
    let cap: usize = fragments.iter().map(|f| f.len()).sum::<usize>() + fragments.len();
    let mut out = String::with_capacity(cap);
    for fragment in fragments {
        if fragment.is_empty() {
            continue;
        }
        out.push_str(fragment);
        if !out.ends_with('\n') {
            out.push('\n');
        }
    }
    out
}

#[cfg(test)]
#[path = "text_tests.rs"]
mod tests;
