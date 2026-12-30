//! Pure-Rust, fuel-bounded, Python-semantics Jinja2 engine for LLM chat
//! templates.
//!
//! This `0.0.0` release reserves the `jnjr` crate name on crates.io while the
//! engine is under active development.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod ast;
pub mod error;
pub mod lexer;
pub mod limits;
pub mod map;
pub mod parser;
pub mod pystr;
pub mod value;

pub use ast::TemplateAst;

pub use error::{
    Error,
    ErrorKind,
    Span,
};
pub use lexer::WhitespaceConfig;
pub use limits::Limits;
pub use map::Map;
pub use pystr::{
    float_repr,
    is_py_space,
    py_repr,
    py_str,
};
pub use value::{
    Callable,
    Namespace,
    PyIterator,
    PyStr,
    Range,
    SharedIter,
    SharedList,
    SharedMap,
    Value,
};
