use super::helpers::*;

#[test]
fn a_value_spelled_twice_binds_once() {
    let out = compact(
        "fn f(x: f32, y: f32) -> f32 { let a = sqrt(x * x + y * y) * 0.5; let b = sqrt(x * x + y * y) * 0.25; return a + b; }\
         @fragment fn main(@location(0) p: vec2f) -> @location(0) vec4f { return vec4f(f(p.x, p.y)); }",
    );
    assert!(
        out.contains("let A=sqrt(x*x+y*y);return A*.5+A*.25;"),
        "{out}"
    );
}

#[test]
fn two_spellings_of_a_short_value_stay_inline() {
    let out = compact(
        "fn f(x: f32, y: f32) -> f32 { let a = x * y + 1; let b = x * y + 1; return a * b; }\
         @fragment fn main(@location(0) p: vec2f) -> @location(0) vec4f { return vec4f(f(p.x, p.y)); }",
    );
    assert!(out.contains("return (x*y+1)*(x*y+1);"), "{out}");
}

#[test]
fn a_twin_takes_the_name_only_where_the_first_is_in_scope() {
    let nested = compact(
        "fn f(x: f32, y: f32, c: bool) -> f32 { var r = sqrt(x * x + y * y); if c { r = sqrt(x * x + y * y) * 2; } return r; }\
         @fragment fn main(@location(0) p: vec2f) -> @location(0) vec4f { return vec4f(f(p.x, p.y, p.x > 0)); }",
    );
    assert!(
        nested.contains("let A=sqrt(x*x+y*y);var r=A;if c{r=A*2;}"),
        "{nested}"
    );
    let sibling = compact(
        "fn f(x: f32, y: f32, c: bool) -> f32 { var r = 0.0; if c { r = sqrt(x * x + y * y) * 2; } else { r = sqrt(x * x + y * y) * 3; } return r; }\
         @fragment fn main(@location(0) p: vec2f) -> @location(0) vec4f { return vec4f(f(p.x, p.y, p.x > 0)); }",
    );
    assert!(
        sibling.contains("if c{r=sqrt(x*x+y*y)*2;}else{r=sqrt(x*x+y*y)*3;}"),
        "{sibling}"
    );
    assert_valid_wgsl(&sibling);
}

#[test]
fn a_twin_in_the_continuing_block_does_not_see_the_body() {
    let out = compact(
        "@group(0) @binding(0) var<storage, read_write> o: array<f32>;\
         @compute @workgroup_size(1) fn main(@builtin(local_invocation_index) x: u32) {\
           for (var i = 0u; i < 8u; i += u32(sqrt(f32(x * x + 3))) + 1) { o[i] = sqrt(f32(x * x + 3)) * f32(i); } }",
    );
    assert!(
        out.contains("i+=u32(sqrt(f32(x*x+3)))+1){o[i]=sqrt(f32(x*x+3))*f32(i);}"),
        "{out}"
    );
    assert_valid_wgsl(&out);
}

#[test]
fn a_spelling_over_a_later_load_is_not_a_twin() {
    let out = compact(
        "fn f(x: f32) -> f32 { var v = x; let a = sqrt(v * 2 + 1); v = 3; let b = sqrt(v * 2 + 1); return a + b; }\
         @fragment fn main(@location(0) p: f32) -> @location(0) vec4f { return vec4f(f(p)); }",
    );
    assert!(
        out.contains("let A=v;v=3;return sqrt(A*2+1)+sqrt(v*2+1);"),
        "{out}"
    );
}

#[test]
fn a_splat_under_a_mixed_operator_is_not_a_candidate() {
    let out = compact(
        "fn f(c: vec2i, b: i32) -> vec2u { return vec2u((c % b + b) % b); }\
         @fragment fn main(@location(0) p: vec2f) -> @location(0) vec4f { return vec4f(vec2f(f(vec2i(p), 3)), 0, 1); }",
    );
    assert!(out.contains("return vec2u((c%b+b)%b);"), "{out}");
}

#[test]
fn lanes_read_off_twins_of_a_vector_fold_to_the_vector() {
    let out = compact(
        "fn f(m: mat2x4f) -> mat2x4f { return mat2x4f(vec4f(m[0].x, m[0].y, m[0].z, m[0].w), vec4f(m[1].x, m[1].y, m[1].z, m[1].w)); }\
         @fragment fn main(@location(0) p: vec4f) -> @location(0) vec4f { return f(mat2x4f(p, p))[0]; }",
    );
    assert!(out.contains("return mat2x4f(m[0],m[1]);"), "{out}");
}
