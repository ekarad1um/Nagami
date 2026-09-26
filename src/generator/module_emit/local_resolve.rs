//! Whether statements reference a given function-local.

use crate::passes::expr_util::root_local_var;

/// Whether any of `stmts` references `local`, nested blocks included: the `[Store, Loop]`
/// absorption scopes the local to the loop, so nothing outside may reference it.
#[inline(never)]
pub(in crate::generator) fn local_var_in_stmts(
    stmts: &[&naga::Statement],
    local: naga::Handle<naga::LocalVariable>,
    expressions: &naga::Arena<naga::Expression>,
) -> bool {
    stmts.iter().any(|s| {
        crate::ir::visit::any_in_statement(s, &mut |s| statement_names_local(s, local, expressions))
    })
}

/// Whether `stmt`'s own fields reference `local`: a `Load` in an `Emit` range, or a pointer
/// operand `root_local_var` roots.
fn statement_names_local(
    stmt: &naga::Statement,
    local: naga::Handle<naga::LocalVariable>,
    expressions: &naga::Arena<naga::Expression>,
) -> bool {
    if let naga::Statement::Emit(range) = stmt {
        return range.clone().any(|h| {
            matches!(&expressions[h], naga::Expression::Load { pointer }
                    if root_local_var(*pointer, expressions) == Some(local))
        });
    }
    let mut hit = false;
    crate::ir::visit::visit_statement_operands(stmt, false, &mut |h| {
        hit |= root_local_var(h, expressions) == Some(local);
    });
    hit
}
