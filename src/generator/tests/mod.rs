//! Generator unit tests, asserting on the emitted text; shared fixtures in [`helpers`].

mod helpers;

mod binding;

mod compound_assign;
mod const_hazard;
mod dead_code;
mod expressions;
mod miscompile_regressions;
mod names_and_output;
mod pins;
mod pipeline;
mod precedence;
mod price;
mod reuse;
mod roundtrip;
mod statements;
mod textures;
mod twins;
mod type_alias;
mod type_elision;
