//! Dynamic Python-semantics template values.

mod objects;
#[cfg(test)]
mod tests;

use std::fmt;
use std::hash::{
    Hash,
    Hasher,
};
use std::sync::Arc;

pub use objects::{
    Callable,
    GroupTuple,
    LoopContext,
    Namespace,
    NativeFn,
    PyIterator,
    PyStr,
    Range,
    SharedIter,
    SharedList,
    SharedMap,
};

use crate::error::{
    Error,
    ErrorKind,
};
use crate::limits::DEFAULT_MAX_NESTING_DEPTH;
use crate::map::Map;
use crate::pystr;

/// Dynamic runtime value with Python 3 / Jinja2 3.1.6 semantics.
#[derive(Debug, Clone)]
pub enum Value {
    /// Undefined Jinja2 variable or attribute.
    Undefined,
    /// Python `None`.
    None,
    /// Python `bool` (`True` / `False`), distinct from `Int` in `str`/`repr` and type tests.
    Bool(bool),
    /// Signed 128-bit integer.
    Int(i128),
    /// IEEE-754 double-precision float.
    Float(f64),
    /// UTF-8 string with an optional HTML-safe marker.
    Str(PyStr),
    /// Immutable byte sequence (`bytes`).
    Bytes(Arc<[u8]>),
    /// Mutable sequence (`list`).
    List(SharedList),
    /// Immutable sequence (`tuple`).
    Tuple(Arc<[Self]>),
    /// Named 2-tuple returned by `groupby` exposing `.grouper` and `.list`.
    GroupTuple(GroupTuple),
    /// Mutable insertion-ordered mapping (`dict`).
    Map(SharedMap),
    /// Lazy integer range (`range(start, stop, step)`).
    Range(Range),
    /// Mutable attribute bag (`namespace(...)`).
    Namespace(Namespace),
    /// Lazy one-shot iterator (`reverse`, `map`, etc.).
    Iterator(SharedIter),
    /// Function or compiled macro.
    Callable(Callable),
    /// Active `for` loop context (`loop`).
    Loop(LoopContext),
}

impl Value {
    /// Construct a normal UTF-8 string value.
    #[must_use]
    pub fn str(s: impl Into<Arc<str>>) -> Self {
        Self::Str(PyStr::new(s))
    }

    /// Construct an HTML-safe string value (`| safe`).
    #[must_use]
    pub fn safe_str(s: impl Into<Arc<str>>) -> Self {
        Self::Str(PyStr::safe(s))
    }

    /// Construct an immutable tuple value from `items`.
    #[must_use]
    pub fn tuple(items: impl Into<Arc<[Self]>>) -> Self {
        Self::Tuple(items.into())
    }

    /// Construct a mutable list value from `items`.
    #[must_use]
    pub fn list(items: Vec<Self>) -> Self {
        Self::List(SharedList::new(items))
    }

    /// Construct a mutable map value from `map`.
    #[must_use]
    pub fn map(map: Map) -> Self {
        Self::Map(SharedMap::new(map))
    }

    /// Python type name for error messages.
    #[must_use]
    pub const fn kind_name(&self) -> &'static str {
        match self {
            Self::Undefined => "undefined",
            Self::None => "NoneType",
            Self::Bool(_) => "bool",
            Self::Int(_) => "int",
            Self::Float(_) => "float",
            Self::Str(_) => "str",
            Self::Bytes(_) => "bytes",
            Self::List(_) => "list",
            Self::Tuple(_) | Self::GroupTuple(_) => "tuple",
            Self::Map(_) => "dict",
            Self::Range(_) => "range",
            Self::Namespace(_) => "Namespace",
            Self::Iterator(_) => "iterator",
            Self::Callable(Callable::Native { .. } | Callable::BuiltinGlobal { .. }) => "function",
            Self::Callable(Callable::Macro { .. }) => "macro",
            Self::Callable(Callable::BoundMethod { .. }) => "builtin_function_or_method",
            Self::Loop(_) => "LoopContext",
        }
    }

    /// Whether this value is [`Self::Undefined`].
    #[must_use]
    pub const fn is_undefined(&self) -> bool {
        matches!(self, Self::Undefined)
    }

    /// Whether this value is [`Self::None`].
    #[must_use]
    pub const fn is_none(&self) -> bool {
        matches!(self, Self::None)
    }

    /// Whether this value is an HTML-safe string (`| safe`).
    #[must_use]
    pub const fn is_safe(&self) -> bool {
        match self {
            Self::Str(s) => s.is_safe(),
            _ => false,
        }
    }

    /// Python truthiness (`bool(value)`).
    #[must_use]
    pub fn is_truthy(&self) -> bool {
        match self {
            Self::Undefined | Self::None => false,
            Self::Bool(b) => *b,
            Self::Int(i) => *i != 0,
            // In Python, bool(float('nan')) is True while 0.0 and -0.0 are False.
            Self::Float(f) => *f != 0.0,
            Self::Str(s) => !s.is_empty(),
            Self::Bytes(b) => !b.is_empty(),
            Self::List(list) => !list.is_empty(),
            Self::Tuple(items) => !items.is_empty(),
            Self::GroupTuple(_) => true,
            Self::Map(map) => !map.is_empty(),
            Self::Range(range) => !range.is_empty(),
            Self::Namespace(_) | Self::Iterator(_) | Self::Callable(_) | Self::Loop(_) => true,
        }
    }

    /// Extract a boolean if this value is [`Self::Bool`].
    #[must_use]
    pub const fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Extract an integer if this value is strictly [`Self::Int`] (not `Bool`).
    #[must_use]
    pub const fn as_int(&self) -> Option<i128> {
        match self {
            Self::Int(i) => Some(*i),
            _ => None,
        }
    }

    /// Extract an integer, coercing Python `bool` (`True` -> `1`, `False` -> `0`).
    #[must_use]
    pub const fn as_int_coerced(&self) -> Option<i128> {
        match self {
            Self::Int(i) => Some(*i),
            Self::Bool(b) => Some(if *b { 1 } else { 0 }),
            _ => None,
        }
    }

    /// Extract a float if this value is strictly [`Self::Float`].
    #[must_use]
    pub const fn as_float(&self) -> Option<f64> {
        match self {
            Self::Float(f) => Some(*f),
            _ => None,
        }
    }

    /// Extract a numeric value coerced to `f64` (`Bool`, `Int`, or `Float`).
    #[must_use]
    pub const fn as_float_coerced(&self) -> Option<f64> {
        match self {
            Self::Float(f) => Some(*f),
            Self::Int(i) => Some(*i as f64),
            Self::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
            _ => None,
        }
    }

    /// Borrow the underlying UTF-8 slice if this value is [`Self::Str`].
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Borrow the underlying [`PyStr`] if this value is [`Self::Str`].
    #[must_use]
    pub const fn as_pystr(&self) -> Option<&PyStr> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }

    /// Borrow the underlying byte slice if this value is [`Self::Bytes`].
    #[must_use]
    pub fn as_bytes(&self) -> Option<&[u8]> {
        match self {
            Self::Bytes(b) => Some(b),
            _ => None,
        }
    }

    /// Borrow the list handle if this value is [`Self::List`].
    #[must_use]
    pub const fn as_list(&self) -> Option<&SharedList> {
        match self {
            Self::List(list) => Some(list),
            _ => None,
        }
    }

    /// Borrow the tuple slice if this value is [`Self::Tuple`] or [`Self::GroupTuple`].
    #[must_use]
    pub fn as_tuple(&self) -> Option<&[Self]> {
        match self {
            Self::Tuple(items) => Some(items),
            Self::GroupTuple(group) => Some(group.as_slice()),
            _ => None,
        }
    }

    /// Borrow the map handle if this value is [`Self::Map`].
    #[must_use]
    pub const fn as_map(&self) -> Option<&SharedMap> {
        match self {
            Self::Map(map) => Some(map),
            _ => None,
        }
    }

    /// Extract the range if this value is [`Self::Range`].
    #[must_use]
    pub const fn as_range(&self) -> Option<Range> {
        match self {
            Self::Range(range) => Some(*range),
            _ => None,
        }
    }

    /// Borrow the namespace handle if this value is [`Self::Namespace`].
    #[must_use]
    pub const fn as_namespace(&self) -> Option<&Namespace> {
        match self {
            Self::Namespace(ns) => Some(ns),
            _ => None,
        }
    }

    /// Borrow the iterator handle if this value is [`Self::Iterator`].
    #[must_use]
    pub const fn as_iter(&self) -> Option<&SharedIter> {
        match self {
            Self::Iterator(iter) => Some(iter),
            _ => None,
        }
    }

    /// Borrow the callable if this value is [`Self::Callable`].
    #[must_use]
    pub const fn as_callable(&self) -> Option<&Callable> {
        match self {
            Self::Callable(callable) => Some(callable),
            _ => None,
        }
    }

    /// Borrow the loop context if this value is [`Self::Loop`].
    #[must_use]
    pub const fn as_loop(&self) -> Option<&LoopContext> {
        match self {
            Self::Loop(loop_ctx) => Some(loop_ctx),
            _ => None,
        }
    }

    /// Compare two values using Python `==` semantics with the default nesting bound.
    #[must_use]
    pub fn py_eq(&self, other: &Self) -> bool {
        let mut active = Vec::new();
        self.py_eq_inner(other, 0, DEFAULT_MAX_NESTING_DEPTH, &mut active)
            .unwrap_or(false)
    }

    /// Compare two values using Python `==` semantics, returning [`ErrorKind::MaxDepthExceeded`]
    /// if container nesting exceeds `max_nesting_depth`.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::MaxDepthExceeded`] if non-cyclic nesting reaches `max_nesting_depth`.
    pub fn try_py_eq(&self, other: &Self, max_nesting_depth: usize) -> Result<bool, Error> {
        let mut active = Vec::new();
        self.py_eq_inner(other, 0, max_nesting_depth, &mut active)
    }

    fn py_eq_inner(
        &self,
        other: &Self,
        depth: usize,
        max_depth: usize,
        active_pairs: &mut Vec<(usize, usize)>,
    ) -> Result<bool, Error> {
        match (self, other) {
            (Self::Undefined, Self::Undefined) | (Self::None, Self::None) => Ok(true),
            (Self::Bool(a), Self::Bool(b)) => Ok(a == b),
            (Self::Bool(b), Self::Int(i)) | (Self::Int(i), Self::Bool(b)) => {
                Ok(i128::from(*b) == *i)
            }
            (Self::Bool(b), Self::Float(f)) | (Self::Float(f), Self::Bool(b)) => {
                Ok((if *b { 1.0 } else { 0.0 }) == *f)
            }
            (Self::Int(a), Self::Int(b)) => Ok(a == b),
            (Self::Int(i), Self::Float(f)) | (Self::Float(f), Self::Int(i)) => {
                Ok(int_eq_float(*i, *f))
            }
            (Self::Float(a), Self::Float(b)) => Ok(a == b),
            (Self::Str(a), Self::Str(b)) => Ok(a.as_str() == b.as_str()),
            (Self::Bytes(a), Self::Bytes(b)) => Ok(a == b),
            (Self::Range(a), Self::Range(b)) => Ok(a == b),
            (Self::Namespace(a), Self::Namespace(b)) => Ok(a.ptr_eq(b)),
            (Self::Iterator(a), Self::Iterator(b)) => Ok(a.ptr_eq(b)),
            (Self::Callable(a), Self::Callable(b)) => Ok(a.same_target(b)),
            (Self::Loop(a), Self::Loop(b)) => Ok(a.ptr_eq(b)),
            (Self::Tuple(_) | Self::GroupTuple(_), Self::Tuple(_) | Self::GroupTuple(_)) => {
                let a = self.as_tuple().unwrap_or(&[]);
                let b = other.as_tuple().unwrap_or(&[]);
                if a.len() != b.len() {
                    return Ok(false);
                }
                if depth >= max_depth {
                    return Err(Error::new(
                        ErrorKind::MaxDepthExceeded,
                        format!("value is nested more than {max_depth} levels deep"),
                    ));
                }
                for (lhs, rhs) in a.iter().zip(b.iter()) {
                    if !lhs.py_eq_inner(rhs, depth + 1, max_depth, active_pairs)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            (Self::List(a), Self::List(b)) => {
                if a.ptr_eq(b) {
                    return Ok(true);
                }
                let pair = (a.ptr_id(), b.ptr_id());
                if active_pairs.contains(&pair) {
                    return Ok(true);
                }
                if depth >= max_depth {
                    return Err(Error::new(
                        ErrorKind::MaxDepthExceeded,
                        format!("value is nested more than {max_depth} levels deep"),
                    ));
                }
                let lhs_items = a.snapshot();
                let rhs_items = b.snapshot();
                if lhs_items.len() != rhs_items.len() {
                    return Ok(false);
                }
                active_pairs.push(pair);
                let result = (|| {
                    for (lhs, rhs) in lhs_items.iter().zip(rhs_items.iter()) {
                        if !lhs.py_eq_inner(rhs, depth + 1, max_depth, active_pairs)? {
                            return Ok(false);
                        }
                    }
                    Ok(true)
                })();
                active_pairs.pop();
                result
            }
            (Self::Map(a), Self::Map(b)) => {
                if a.ptr_eq(b) {
                    return Ok(true);
                }
                let pair = (a.ptr_id(), b.ptr_id());
                if active_pairs.contains(&pair) {
                    return Ok(true);
                }
                if depth >= max_depth {
                    return Err(Error::new(
                        ErrorKind::MaxDepthExceeded,
                        format!("value is nested more than {max_depth} levels deep"),
                    ));
                }
                let lhs_entries = a.snapshot_entries();
                if lhs_entries.len() != b.len() {
                    return Ok(false);
                }
                active_pairs.push(pair);
                let result = (|| {
                    for (key, lhs_val) in &lhs_entries {
                        let rhs_val = b.lock().get(key)?.cloned();
                        let Some(rhs_val) = rhs_val else {
                            return Ok(false);
                        };
                        if !lhs_val.py_eq_inner(&rhs_val, depth + 1, max_depth, active_pairs)? {
                            return Ok(false);
                        }
                    }
                    Ok(true)
                })();
                active_pairs.pop();
                result
            }
            _ => Ok(false),
        }
    }

    pub(crate) fn py_hash_into<H: Hasher>(
        &self,
        state: &mut H,
        depth: usize,
        max_depth: usize,
    ) -> Result<(), Error> {
        if depth >= max_depth {
            return Err(Error::new(
                ErrorKind::MaxDepthExceeded,
                format!("value is nested more than {max_depth} levels deep"),
            ));
        }
        match self {
            Self::None => 0_u8.hash(state),
            Self::Bool(b) => hash_int_key(i128::from(*b), state),
            Self::Int(i) => hash_int_key(*i, state),
            Self::Float(f) => {
                if let Some(exact) = exact_float_as_i128(*f) {
                    hash_int_key(exact, state);
                } else if f.is_nan() {
                    2_u8.hash(state);
                    0x7ff8_0000_0000_0000_u64.hash(state);
                } else {
                    2_u8.hash(state);
                    f.to_bits().hash(state);
                }
            }
            Self::Str(s) => {
                3_u8.hash(state);
                s.as_str().hash(state);
            }
            Self::Bytes(b) => {
                4_u8.hash(state);
                b.as_ref().hash(state);
            }
            Self::Tuple(items) => {
                5_u8.hash(state);
                items.len().hash(state);
                for item in items.iter() {
                    item.py_hash_into(state, depth + 1, max_depth)?;
                }
            }
            Self::GroupTuple(group) => {
                5_u8.hash(state);
                2_usize.hash(state);
                for item in group.as_slice() {
                    item.py_hash_into(state, depth + 1, max_depth)?;
                }
            }
            Self::Range(range) => {
                6_u8.hash(state);
                range.hash(state);
            }
            Self::Undefined => 7_u8.hash(state),
            Self::Namespace(ns) => {
                8_u8.hash(state);
                ns.ptr_id().hash(state);
            }
            Self::Iterator(iter) => {
                9_u8.hash(state);
                iter.ptr_id().hash(state);
            }
            Self::Callable(Callable::Native { func, .. }) => {
                10_u8.hash(state);
                Arc::as_ptr(func).addr().hash(state);
            }
            Self::Callable(Callable::Macro { name, chunk_id, .. }) => {
                11_u8.hash(state);
                name.hash(state);
                chunk_id.hash(state);
            }
            Self::Callable(Callable::BoundMethod { receiver, method }) => {
                13_u8.hash(state);
                method.hash(state);
                match receiver.as_ref() {
                    Self::List(list) => list.ptr_id().hash(state),
                    Self::Map(map) => map.ptr_id().hash(state),
                    other => other.py_hash_into(state, depth + 1, max_depth)?,
                }
            }
            Self::Callable(Callable::BuiltinGlobal { name }) => {
                14_u8.hash(state);
                name.hash(state);
            }
            Self::Loop(loop_ctx) => {
                12_u8.hash(state);
                loop_ctx.ptr_id().hash(state);
            }
            Self::List(_) | Self::Map(_) => {
                return Err(Error::new(
                    ErrorKind::Type,
                    format!("unhashable type: '{}'", self.kind_name()),
                ));
            }
        }
        Ok(())
    }
}

impl PartialEq for Value {
    fn eq(&self, other: &Self) -> bool {
        self.py_eq(other)
    }
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match pystr::py_str(self) {
            Ok(text) => f.write_str(&text),
            Err(_) => f.write_str("<unprintable value>"),
        }
    }
}

impl From<()> for Value {
    fn from((): ()) -> Self {
        Self::None
    }
}

impl From<bool> for Value {
    fn from(b: bool) -> Self {
        Self::Bool(b)
    }
}

macro_rules! impl_int_from {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl From<$ty> for Value {
                fn from(value: $ty) -> Self {
                    Self::Int(value as i128)
                }
            }
        )+
    };
}

impl_int_from!(i8, i16, i32, i64, isize, i128, u8, u16, u32, u64, usize);

impl From<f32> for Value {
    fn from(f: f32) -> Self {
        Self::Float(f64::from(f))
    }
}

impl From<f64> for Value {
    fn from(f: f64) -> Self {
        Self::Float(f)
    }
}

impl From<&str> for Value {
    fn from(s: &str) -> Self {
        Self::str(s)
    }
}

impl From<String> for Value {
    fn from(s: String) -> Self {
        Self::str(s)
    }
}

impl From<Arc<str>> for Value {
    fn from(s: Arc<str>) -> Self {
        Self::str(s)
    }
}

impl From<PyStr> for Value {
    fn from(s: PyStr) -> Self {
        Self::Str(s)
    }
}

impl From<&[u8]> for Value {
    fn from(b: &[u8]) -> Self {
        Self::Bytes(Arc::from(b))
    }
}

impl From<Vec<u8>> for Value {
    fn from(b: Vec<u8>) -> Self {
        Self::Bytes(Arc::from(b))
    }
}

impl From<Arc<[u8]>> for Value {
    fn from(b: Arc<[u8]>) -> Self {
        Self::Bytes(b)
    }
}

impl From<Vec<Self>> for Value {
    fn from(items: Vec<Self>) -> Self {
        Self::list(items)
    }
}

impl From<SharedList> for Value {
    fn from(list: SharedList) -> Self {
        Self::List(list)
    }
}

impl From<Map> for Value {
    fn from(map: Map) -> Self {
        Self::map(map)
    }
}

impl From<SharedMap> for Value {
    fn from(map: SharedMap) -> Self {
        Self::Map(map)
    }
}

impl From<Range> for Value {
    fn from(range: Range) -> Self {
        Self::Range(range)
    }
}

impl From<Namespace> for Value {
    fn from(ns: Namespace) -> Self {
        Self::Namespace(ns)
    }
}

impl From<SharedIter> for Value {
    fn from(iter: SharedIter) -> Self {
        Self::Iterator(iter)
    }
}

impl From<Callable> for Value {
    fn from(callable: Callable) -> Self {
        Self::Callable(callable)
    }
}

impl<T: Into<Self>> From<Option<T>> for Value {
    fn from(opt: Option<T>) -> Self {
        match opt {
            Some(v) => v.into(),
            None => Self::None,
        }
    }
}

fn hash_int_key<H: Hasher>(value: i128, state: &mut H) {
    1_u8.hash(state);
    value.hash(state);
}

fn exact_float_as_i128(f: f64) -> Option<i128> {
    if !f.is_finite() || f.fract() != 0.0 {
        return None;
    }
    let min = i128::MIN as f64;
    let upper = -min;
    if f < min || f >= upper {
        return None;
    }
    Some(f as i128)
}

fn int_eq_float(i: i128, f: f64) -> bool {
    exact_float_as_i128(f) == Some(i)
}
