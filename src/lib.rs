//! Pure-Rust, fuel-bounded, Python-semantics Jinja2 engine for LLM chat
//! templates.
//!
//! This `0.0.0` release reserves the `jnjr` crate name on crates.io while the
//! engine is under active development.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod ast;
pub mod compiler;
pub mod env;
pub mod error;
pub mod filters;
pub mod format;
pub mod globals;
pub mod lexer;
pub mod limits;
pub mod map;
pub mod methods;
pub mod ops;
pub mod parser;
pub mod pynum;
pub mod pystr;
#[cfg(feature = "serde")]
pub mod serde_bridge;
pub mod tests;
pub mod tojson;
pub mod value;
pub mod vm;

pub use ast::TemplateAst;
pub use compiler::{
    CompiledTemplate,
    compile,
    compile_named,
    compile_named_source,
    compile_source,
};
pub use env::{
    Context,
    Environment,
    FilterFn,
    Template,
    TestFn,
};
pub use error::{
    Error,
    ErrorKind,
    Span,
};
pub use lexer::WhitespaceConfig;
pub use limits::Limits;
pub use map::Map;
pub use parser::ParseOptions;
pub use pystr::{
    float_repr,
    is_py_space,
    py_repr,
    py_str,
};
#[cfg(feature = "serde")]
pub use serde_bridge::{
    to_value,
    to_value_with_limits,
};
pub use value::{
    Callable,
    GroupTuple,
    LoopContext,
    Namespace,
    PyIterator,
    PyStr,
    Range,
    SharedIter,
    SharedList,
    SharedMap,
    Value,
};
pub use vm::{
    DefaultHost,
    Host,
    RenderOutput,
    render,
    render_with_spans,
};

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
