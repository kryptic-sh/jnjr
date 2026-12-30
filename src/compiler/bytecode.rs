//! Immutable, `Send + Sync` bytecode representation for compiled Jinja2 templates.

use std::sync::Arc;

use crate::error::Span;
use crate::value::Value;

/// Immutable compiled Jinja2 template ready for concurrent execution.
#[derive(Debug, Clone)]
pub struct CompiledTemplate {
    chunks: Arc<[Chunk]>,
}

// Guarantee at compile time that CompiledTemplate can be cached and rendered
// concurrently across threads.
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<CompiledTemplate>();
};

impl CompiledTemplate {
    /// Construct a [`CompiledTemplate`] from its compiled bytecode chunks.
    #[must_use]
    pub fn new(chunks: Vec<Chunk>) -> Self {
        Self {
            chunks: Arc::from(chunks),
        }
    }

    /// Borrow all compiled bytecode chunks (chunk `0` is the main template body).
    #[must_use]
    pub fn chunks(&self) -> &[Chunk] {
        &self.chunks
    }

    /// Borrow the main template chunk (`chunks[0]`).
    ///
    /// # Panics
    ///
    /// Panics if the template was constructed with zero chunks.
    #[must_use]
    pub fn main_chunk(&self) -> &Chunk {
        &self.chunks[0]
    }
}

/// A single compiled bytecode unit (template body, macro body, caller body, or recursive loop).
#[derive(Debug, Clone)]
pub struct Chunk {
    /// Human-readable chunk label (`"<template>"`, macro name, `"<caller>"`, `"<loop>"`).
    pub name: Arc<str>,
    /// Linear instruction stream.
    pub code: Box<[Op]>,
    /// Source [`Span`] for each instruction (same length as `code`).
    pub spans: Box<[Span]>,
    /// Constant literal pool.
    pub constants: Box<[ConstValue]>,
    /// Interned identifier, attribute, filter, and test names.
    pub names: Box<[Arc<str>]>,
    /// Call-argument layouts referenced by call/filter/test instructions.
    pub arg_specs: Box<[ArgSpec]>,
    /// Metadata for macros and caller blocks defined within this chunk.
    pub macros: Box<[MacroDef]>,
}

impl Chunk {
    /// Look up the source [`Span`] for instruction `ip`.
    #[must_use]
    pub fn span_at(&self, ip: usize) -> Option<Span> {
        self.spans.get(ip).copied()
    }
}

/// Constant value stored in a [`Chunk`]'s constant pool.
#[derive(Debug, Clone, PartialEq)]
pub enum ConstValue {
    /// Python `None`.
    None,
    /// Python `bool`.
    Bool(bool),
    /// Signed 128-bit integer.
    Int(i128),
    /// IEEE-754 double-precision float.
    Float(f64),
    /// UTF-8 string literal.
    Str(Arc<str>),
}

impl ConstValue {
    /// Materialize this constant as a runtime [`Value`].
    #[must_use]
    pub fn to_value(&self) -> Value {
        match self {
            Self::None => Value::None,
            Self::Bool(b) => Value::Bool(*b),
            Self::Int(i) => Value::Int(*i),
            Self::Float(f) => Value::Float(*f),
            Self::Str(s) => Value::str(Arc::clone(s)),
        }
    }
}

/// Argument kind within a compiled [`ArgSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArgKind {
    /// Positional argument (`expr`).
    Positional,
    /// Keyword argument (`names[name_idx]=expr`).
    Keyword(u32),
    /// Starred positional unpacking (`*expr`).
    StarArgs,
    /// Double-starred keyword unpacking (`**expr`).
    KwArgs,
}

/// Sequence of argument kinds evaluated on the stack before a call/filter/test.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArgSpec {
    /// Ordered argument descriptors matching the values pushed on the VM stack.
    pub args: Box<[ArgKind]>,
}

/// Metadata for a single formal parameter in a macro or caller signature.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MacroParamMeta {
    /// Parameter name.
    pub name: Arc<str>,
    /// Whether a default expression is evaluated when creating the macro.
    pub has_default: bool,
}

/// Metadata describing a compiled macro or `{% call %}` body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MacroDef {
    /// Macro name (or `"caller"` for `{% call %}` bodies).
    pub name: Arc<str>,
    /// Chunk index in [`CompiledTemplate::chunks`].
    pub chunk_id: usize,
    /// Formal parameters in declaration order.
    pub params: Box<[MacroParamMeta]>,
    /// Whether this macro captures enclosing non-root lexical scopes (`true` for `{% call %}`).
    pub capture_locals: bool,
}

/// Bytecode instruction executed by the iterative stack VM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    /// Push `constants[idx]` onto the value stack.
    LoadConst(u32),
    /// Push [`Value::Undefined`] onto the value stack.
    LoadUndefined,
    /// Pop and discard the top of the value stack.
    Pop,
    /// Duplicate the top of the value stack (`[a] -> [a, a]`).
    Dup,
    /// Duplicate the top item underneath the second item (`[a, b] -> [b, a, b]`).
    ///
    /// Used by chained comparisons (`a < b < c`) so `b` is evaluated once.
    DupUnder,

    /// Emit literal string `constants[idx]` directly to the active output buffer.
    EmitText(u32),
    /// Pop a value, format with `py_str`, and write to the active output buffer.
    EmitValue,

    /// Look up `names[idx]` in lexical scopes -> root scope -> context -> host globals.
    LoadVar(u32),
    /// Pop a value and bind `names[idx]` in the current lexical scope.
    StoreVar(u32),
    /// Pop a value and assign `ns.attr = value` on an existing [`crate::value::Namespace`].
    SetNsAttr {
        /// Variable name index for the namespace.
        ns: u32,
        /// Attribute name index.
        attr: u32,
    },
    /// Push a new empty lexical scope onto the active frame.
    PushScope,
    /// Pop the innermost lexical scope from the active frame.
    PopScope,

    /// Pop `n` values and push a `Value::List`.
    BuildList(u32),
    /// Pop `n` values and push a `Value::Tuple`.
    BuildTuple(u32),
    /// Pop `n` `(key, value)` pairs and push a `Value::Map`.
    BuildMap(u32),
    /// Pop an iterable, verify it has `n` items, and push them in reverse order.
    Unpack(u32),

    /// Logical negation (`not x`).
    UnaryNot,
    /// Numeric negation (`-x`).
    UnaryNeg,
    /// Numeric unary plus (`+x`).
    UnaryPos,
    /// Jinja2 string concatenation (`~`).
    BinConcat,
    /// Addition / sequence concatenation (`+`).
    BinAdd,
    /// Subtraction (`-`).
    BinSub,
    /// Multiplication / bounded repetition (`*`).
    BinMul,
    /// True division (`/`).
    BinDiv,
    /// Python floor division (`//`).
    BinFloorDiv,
    /// Python modulo or printf `%`.
    BinMod,
    /// Bounded exponentiation (`**`).
    BinPow,

    /// Equality (`==`).
    CmpEq,
    /// Inequality (`!=`).
    CmpNe,
    /// Less than (`<`).
    CmpLt,
    /// Less than or equal (`<=`).
    CmpLe,
    /// Greater than (`>`).
    CmpGt,
    /// Greater than or equal (`>=`).
    CmpGe,
    /// Membership (`in`).
    CmpIn,
    /// Negated membership (`not in`).
    CmpNotIn,

    /// Attribute lookup (`obj.names[idx]`).
    GetAttr(u32),
    /// Subscript lookup (`obj[index]`).
    GetItem,
    /// Slice lookup (`obj[start:stop:step]`; stack order: `obj, start, stop, step`).
    Slice,

    /// Unconditional jump to instruction `target`.
    Jump(u32),
    /// Pop condition; jump to `target` if falsy.
    JumpIfFalse(u32),
    /// Peek top of stack; if falsy jump to `target`, otherwise pop (`and`).
    JumpIfFalseOrPop(u32),
    /// Peek top of stack; if truthy jump to `target`, otherwise pop (`or`).
    JumpIfTrueOrPop(u32),

    /// Pop an iterable and begin a filter-collection pass for `for ... if ...`.
    PushFilterIter,
    /// Advance the active filter pass: push next item, or jump to `target` when done.
    FilterIterNext(u32),
    /// Pop filter condition; if truthy, append the current candidate item to the filtered list.
    FilterIterKeep,
    /// Pop the active filter pass and push the collected `Value::List`.
    FinishFilterIter,

    /// Pop an iterable and push a `for` loop frame onto the active call frame.
    PushLoop {
        /// Chunk index when the loop is declared `recursive`.
        recursive_chunk: Option<u32>,
    },
    /// Advance the top loop frame: update `loop` and push the next item, or jump to `target`.
    LoopNext(u32),
    /// Jump to `target` if the top loop frame executed at least one iteration.
    JumpIfLoopIterated(u32),
    /// Pop the top loop frame.
    PopLoop,
    /// Pop an iterable and enter recursive loop chunk `chunk_id` at depth 0, writing to output.
    RunRecursiveLoop(u32),

    /// Call a callable on the stack using `arg_specs[arg_spec_idx]`.
    Call {
        /// Index into `Chunk::arg_specs`.
        arg_spec_idx: u32,
    },
    /// Invoke `receiver.names[method_name](args...)`.
    CallMethod {
        /// Index into `Chunk::names`.
        method_name: u32,
        /// Index into `Chunk::arg_specs`.
        arg_spec_idx: u32,
    },
    /// Apply filter `names[filter_name]` to the value below its arguments.
    ApplyFilter {
        /// Index into `Chunk::names`.
        filter_name: u32,
        /// Index into `Chunk::arg_specs`.
        arg_spec_idx: u32,
    },
    /// Apply test `names[test_name]` to the value below its arguments.
    ApplyTest {
        /// Index into `Chunk::names`.
        test_name: u32,
        /// Index into `Chunk::arg_specs`.
        arg_spec_idx: u32,
        /// Whether `is not` was specified.
        negated: bool,
    },
    /// Pop `num_defaults` evaluated defaults and push a macro `Value::Callable`.
    MakeMacro {
        /// Index into `Chunk::macros`.
        macro_idx: u32,
        /// Number of default values pushed on the stack.
        num_defaults: u32,
    },
    /// Execute a `{% call %}` invocation with a compiled `caller` macro.
    CallWithCaller {
        /// Index into `Chunk::macros` for the `caller` body.
        caller_macro_idx: u32,
        /// Number of default values pushed for `caller`.
        num_caller_defaults: u32,
        /// Index into `Chunk::arg_specs` for the callee's arguments.
        arg_spec_idx: u32,
    },

    /// Push a fresh string capture buffer onto the VM output stack.
    PushCapture,
    /// Pop the active capture buffer and push its text as `Value::Str`.
    PopCapture,
    /// Enter a `{% generation %}` block (new scope + track output start byte).
    EnterGeneration,
    /// Exit a `{% generation %}` block (pop scope + record output byte span).
    ExitGeneration,

    /// Return from the current chunk.
    Return,
}
