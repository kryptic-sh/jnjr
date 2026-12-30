//! Supporting object, container, range, iterator, and callable types for [`super::Value`].

use std::fmt;
use std::hash::{
    Hash,
    Hasher,
};
use std::ops::Deref;
use std::sync::{
    Arc,
    Mutex,
    MutexGuard,
    PoisonError,
};

use crate::error::{
    Error,
    ErrorKind,
};
use crate::globals;
use crate::limits::Limits;
use crate::map::Map;
use crate::methods;
use crate::value::Value;
use crate::vm::DefaultHost;

/// Immutable shared string value with an HTML/XML safety flag (`| safe`).
#[derive(Debug, Clone, Eq)]
pub struct PyStr {
    text: Arc<str>,
    safe: bool,
}

impl PyStr {
    /// Create a normal (unescaped) string value.
    #[must_use]
    pub fn new(text: impl Into<Arc<str>>) -> Self {
        Self {
            text: text.into(),
            safe: false,
        }
    }

    /// Create a safe string value marked as already escaped.
    #[must_use]
    pub fn safe(text: impl Into<Arc<str>>) -> Self {
        Self {
            text: text.into(),
            safe: true,
        }
    }

    /// Borrow the underlying UTF-8 text.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.text
    }

    /// Borrow the underlying shared `Arc<str>`.
    #[must_use]
    pub const fn as_arc(&self) -> &Arc<str> {
        &self.text
    }

    /// Whether this string has been marked safe (`| safe`).
    #[must_use]
    pub const fn is_safe(&self) -> bool {
        self.safe
    }

    /// Return a copy of this string with the `safe` flag set to `safe`.
    #[must_use]
    pub fn with_safe(&self, safe: bool) -> Self {
        Self {
            text: Arc::clone(&self.text),
            safe,
        }
    }
}

impl Deref for PyStr {
    type Target = str;

    fn deref(&self) -> &Self::Target {
        &self.text
    }
}

impl PartialEq for PyStr {
    fn eq(&self, other: &Self) -> bool {
        self.text == other.text
    }
}

impl From<&str> for PyStr {
    fn from(s: &str) -> Self {
        Self::new(s)
    }
}

impl From<String> for PyStr {
    fn from(s: String) -> Self {
        Self::new(s)
    }
}

impl From<Arc<str>> for PyStr {
    fn from(s: Arc<str>) -> Self {
        Self::new(s)
    }
}

/// Immutable 2-tuple returned by Jinja2's `groupby` filter, exposing both
/// tuple indexing/unpacking and `.grouper` / `.list` attributes.
#[derive(Debug, Clone)]
pub struct GroupTuple(Arc<[Value; 2]>);

impl GroupTuple {
    /// Create a new `(grouper, list)` group tuple.
    #[must_use]
    pub fn new(grouper: Value, list: SharedList) -> Self {
        Self(Arc::new([grouper, Value::List(list)]))
    }

    /// Borrow the group key (`group.grouper`).
    #[must_use]
    pub fn grouper(&self) -> &Value {
        &self.0[0]
    }

    /// Borrow the group items list (`group.list`).
    #[must_use]
    pub fn list(&self) -> &Value {
        &self.0[1]
    }

    /// Borrow the 2-element tuple slice `[grouper, list]`.
    #[must_use]
    pub fn as_slice(&self) -> &[Value] {
        &self.0[..]
    }

    /// Whether two handles point to the exact same group tuple object (`is`).
    #[must_use]
    pub fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// Shared mutable list handle (`Value::List`).
#[derive(Debug, Clone, Default)]
pub struct SharedList(Arc<Mutex<Vec<Value>>>);

impl SharedList {
    /// Create a new list from `items`.
    #[must_use]
    pub fn new(items: Vec<Value>) -> Self {
        Self(Arc::new(Mutex::new(items)))
    }

    /// Lock the underlying vector for reading or mutation.
    pub fn lock(&self) -> MutexGuard<'_, Vec<Value>> {
        lock_unpoison(&self.0)
    }

    /// Snapshot all elements into a fresh `Vec<Value>`.
    #[must_use]
    pub fn snapshot(&self) -> Vec<Value> {
        self.lock().clone()
    }

    /// Number of elements currently in the list.
    #[must_use]
    pub fn len(&self) -> usize {
        self.lock().len()
    }

    /// Whether the list is currently empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.lock().is_empty()
    }

    /// Raw identity address used for cycle detection.
    #[must_use]
    pub fn ptr_id(&self) -> usize {
        Arc::as_ptr(&self.0).addr()
    }

    /// Whether two handles point to the exact same underlying list object (`is`).
    #[must_use]
    pub fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl From<Vec<Value>> for SharedList {
    fn from(items: Vec<Value>) -> Self {
        Self::new(items)
    }
}

/// Shared mutable insertion-ordered mapping handle (`Value::Map`).
#[derive(Debug, Clone, Default)]
pub struct SharedMap(Arc<Mutex<Map>>);

impl SharedMap {
    /// Create a shared handle wrapping `map`.
    #[must_use]
    pub fn new(map: Map) -> Self {
        Self(Arc::new(Mutex::new(map)))
    }

    /// Lock the underlying [`Map`] for reading or mutation.
    pub fn lock(&self) -> MutexGuard<'_, Map> {
        lock_unpoison(&self.0)
    }

    /// Snapshot the map's `(key, value)` pairs in insertion order.
    #[must_use]
    pub fn snapshot_entries(&self) -> Vec<(Value, Value)> {
        self.lock()
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect()
    }

    /// Number of entries currently in the map.
    #[must_use]
    pub fn len(&self) -> usize {
        self.lock().len()
    }

    /// Whether the map is currently empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.lock().is_empty()
    }

    /// Raw identity address used for cycle detection.
    #[must_use]
    pub fn ptr_id(&self) -> usize {
        Arc::as_ptr(&self.0).addr()
    }

    /// Whether two handles point to the exact same underlying map object (`is`).
    #[must_use]
    pub fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl From<Map> for SharedMap {
    fn from(map: Map) -> Self {
        Self::new(map)
    }
}

/// Mutable Jinja2 `namespace(...)` object whose attributes persist across loop scopes.
#[derive(Debug, Clone, Default)]
pub struct Namespace(Arc<Mutex<Map>>);

impl Namespace {
    /// Create an empty namespace.
    #[must_use]
    pub fn new() -> Self {
        Self(Arc::new(Mutex::new(Map::new())))
    }

    /// Create a namespace initialized from an insertion-ordered [`Map`].
    #[must_use]
    pub fn from_map(map: Map) -> Self {
        Self(Arc::new(Mutex::new(map)))
    }

    /// Look up an attribute by name.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<Value> {
        self.lock().get_str(name).cloned()
    }

    /// Set an attribute by name, preserving insertion order.
    pub fn set(&self, name: impl Into<Arc<str>>, value: Value) {
        self.lock().insert_str(name, value);
    }

    /// Lock the underlying attribute map.
    pub fn lock(&self) -> MutexGuard<'_, Map> {
        lock_unpoison(&self.0)
    }

    /// Snapshot the namespace's `(name, value)` attributes in insertion order.
    #[must_use]
    pub fn snapshot_entries(&self) -> Vec<(Value, Value)> {
        self.lock()
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect()
    }

    /// Raw identity address used for cycle detection and hashing.
    #[must_use]
    pub fn ptr_id(&self) -> usize {
        Arc::as_ptr(&self.0).addr()
    }

    /// Whether two handles point to the exact same namespace (`is`).
    #[must_use]
    pub fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// Python `range(start, stop, step)` value.
#[derive(Debug, Clone, Copy, Eq)]
pub struct Range {
    start: i128,
    stop: i128,
    step: i128,
}

impl Range {
    /// Construct a range, rejecting `step == 0`.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidOperation`] if `step == 0`.
    pub fn new(start: i128, stop: i128, step: i128) -> Result<Self, Error> {
        if step == 0 {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                "range() arg 3 must not be zero",
            ));
        }
        Ok(Self { start, stop, step })
    }

    /// Inclusive bound where iteration begins.
    #[must_use]
    pub const fn start(&self) -> i128 {
        self.start
    }

    /// Exclusive bound where iteration stops.
    #[must_use]
    pub const fn stop(&self) -> i128 {
        self.stop
    }

    /// Non-zero step increment.
    #[must_use]
    pub const fn step(&self) -> i128 {
        self.step
    }

    /// Exact number of elements in the range as `u128`.
    #[must_use]
    pub const fn len_u128(&self) -> u128 {
        if self.step > 0 {
            if self.start >= self.stop {
                0
            } else {
                (self.stop.abs_diff(self.start) - 1) / self.step.unsigned_abs() + 1
            }
        } else if self.start <= self.stop {
            0
        } else {
            (self.start.abs_diff(self.stop) - 1) / self.step.unsigned_abs() + 1
        }
    }

    /// Whether the range yields zero elements.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len_u128() == 0
    }

    /// Canonical `(len, start, step)` tuple matching Python's range equality and hashing.
    #[must_use]
    pub const fn canonical(&self) -> (u128, i128, i128) {
        let len = self.len_u128();
        if len == 0 {
            (0, 0, 0)
        } else if len == 1 {
            (1, self.start, 0)
        } else {
            (len, self.start, self.step)
        }
    }
}

impl PartialEq for Range {
    fn eq(&self, other: &Self) -> bool {
        self.canonical() == other.canonical()
    }
}

impl Hash for Range {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.canonical().hash(state);
    }
}

/// Trait implemented by lazy Python/Jinja2 iterators (`reverse`, `map`, etc.).
pub trait PyIterator: Send {
    /// Yield the next item, or `Ok(None)` when exhausted.
    ///
    /// # Errors
    ///
    /// Returns an [`Error`] if producing the next element fails.
    fn next_item(&mut self) -> Result<Option<Value>, Error>;

    /// Known remaining length if available without consuming items.
    fn remaining_len(&self) -> Option<usize> {
        None
    }

    /// Python type label shown by `repr()`.
    fn kind_name(&self) -> &'static str {
        "iterator"
    }
}

struct VecIter {
    items: std::vec::IntoIter<Value>,
}

impl PyIterator for VecIter {
    fn next_item(&mut self) -> Result<Option<Value>, Error> {
        Ok(self.items.next())
    }

    fn remaining_len(&self) -> Option<usize> {
        Some(self.items.len())
    }
}

/// Shared lazy iterator handle (`Value::Iterator`).
#[derive(Clone)]
pub struct SharedIter(Arc<Mutex<Box<dyn PyIterator>>>);

impl SharedIter {
    /// Wrap any [`PyIterator`] implementation into a shared handle.
    #[must_use]
    pub fn new<I: PyIterator + 'static>(iter: I) -> Self {
        Self(Arc::new(Mutex::new(Box::new(iter))))
    }

    /// Wrap an owned `Vec<Value>` as a lazy iterator.
    #[must_use]
    pub fn from_vec(items: Vec<Value>) -> Self {
        Self::new(VecIter {
            items: items.into_iter(),
        })
    }

    /// Advance the iterator by one item.
    ///
    /// # Errors
    ///
    /// Propagates any error returned by the underlying iterator.
    pub fn next_item(&self) -> Result<Option<Value>, Error> {
        lock_unpoison(&self.0).next_item()
    }

    /// Known remaining length without consuming elements, if available.
    #[must_use]
    pub fn remaining_len(&self) -> Option<usize> {
        lock_unpoison(&self.0).remaining_len()
    }

    /// Python type label shown by `repr()`.
    #[must_use]
    pub fn kind_name(&self) -> &'static str {
        lock_unpoison(&self.0).kind_name()
    }

    /// Raw identity address used for hashing.
    #[must_use]
    pub fn ptr_id(&self) -> usize {
        Arc::as_ptr(&self.0).addr()
    }

    /// Whether two handles refer to the exact same iterator object (`is`).
    #[must_use]
    pub fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl fmt::Debug for SharedIter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SharedIter({})", self.kind_name())
    }
}

/// Snapshot of captured lexical bindings carried by a closure or recursive loop.
pub type CapturedLocals = Arc<[(Arc<str>, Value)]>;

/// Callback signature for a native Rust function exposed to templates.
pub type NativeFn = Arc<dyn Fn(&[Value], &Map) -> Result<Value, Error> + Send + Sync>;

/// Callable value (`Value::Callable`), either a native function or a compiled macro.
#[derive(Clone)]
pub enum Callable {
    /// Built-in or host-provided Rust function.
    Native {
        /// Function name for `repr()` and diagnostics.
        name: Arc<str>,
        /// Underlying callback taking positional arguments and keyword arguments.
        func: NativeFn,
    },
    /// Compiled template macro referencing a bytecode chunk.
    Macro {
        /// Macro name for `repr()` and diagnostics.
        name: Arc<str>,
        /// Bytecode chunk index in the compiled template.
        chunk_id: usize,
        /// Evaluated default parameter values aligned with the macro's formal parameters.
        defaults: Arc<[Option<Value>]>,
        /// Captured enclosing local bindings (e.g. for `{% call %}` bodies inside loops).
        captured: CapturedLocals,
    },
    /// Built-in Python method bound to a runtime receiver (`receiver.method`).
    BoundMethod {
        /// Receiver value the method is bound to.
        receiver: Arc<Value>,
        /// Built-in method name.
        method: Arc<str>,
    },
    /// Built-in Jinja2 global function dispatched with active VM [`Limits`].
    BuiltinGlobal {
        /// Global function name.
        name: Arc<str>,
    },
}

impl Callable {
    /// Construct a native callable from a name and closure.
    #[must_use]
    pub fn native<F>(name: impl Into<Arc<str>>, func: F) -> Self
    where
        F: Fn(&[Value], &Map) -> Result<Value, Error> + Send + Sync + 'static,
    {
        Self::Native {
            name: name.into(),
            func: Arc::new(func),
        }
    }

    /// Construct a compiled macro callable.
    #[must_use]
    pub fn macro_def(
        name: impl Into<Arc<str>>,
        chunk_id: usize,
        defaults: Arc<[Option<Value>]>,
        captured: CapturedLocals,
    ) -> Self {
        Self::Macro {
            name: name.into(),
            chunk_id,
            defaults,
            captured,
        }
    }

    /// Construct a bound built-in method callable.
    #[must_use]
    pub fn bound_method(receiver: Value, method: impl Into<Arc<str>>) -> Self {
        Self::BoundMethod {
            receiver: Arc::new(receiver),
            method: method.into(),
        }
    }

    /// Construct a built-in global function callable.
    #[must_use]
    pub fn builtin_global(name: impl Into<Arc<str>>) -> Self {
        Self::BuiltinGlobal { name: name.into() }
    }

    /// Callable's display name.
    #[must_use]
    pub fn name(&self) -> &str {
        match self {
            Self::Native { name, .. } | Self::Macro { name, .. } | Self::BuiltinGlobal { name } => {
                name
            }
            Self::BoundMethod { method, .. } => method,
        }
    }

    /// Invoke a native or bound built-in callable directly.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidOperation`] if called on a template [`Self::Macro`]
    /// outside the VM, or propagates errors returned by the callback or method.
    pub fn call(&self, args: &[Value], kwargs: &Map) -> Result<Value, Error> {
        match self {
            Self::Native { func, .. } => func(args, kwargs),
            Self::Macro { name, .. } => Err(Error::new(
                ErrorKind::InvalidOperation,
                format!("macro '{name}' cannot be invoked outside template execution"),
            )),
            Self::BoundMethod { receiver, method } => methods::call_builtin_method(
                receiver,
                method,
                args,
                kwargs,
                &Limits::default(),
                &DefaultHost,
            )
            .unwrap_or_else(|| {
                Err(Error::new(
                    ErrorKind::InvalidOperation,
                    format!("'{}' object has no method '{method}'", receiver.kind_name()),
                ))
            }),
            Self::BuiltinGlobal { name } => {
                globals::call_builtin_global(name, args, kwargs, &Limits::default()).unwrap_or_else(
                    || {
                        Err(Error::new(
                            ErrorKind::InvalidOperation,
                            format!("unknown built-in global '{name}'"),
                        ))
                    },
                )
            }
        }
    }

    /// Whether two callables refer to the same underlying function, macro, or bound method.
    #[must_use]
    pub fn same_target(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Native { func: a, .. }, Self::Native { func: b, .. }) => Arc::ptr_eq(a, b),
            (
                Self::Macro {
                    name: n1,
                    chunk_id: c1,
                    ..
                },
                Self::Macro {
                    name: n2,
                    chunk_id: c2,
                    ..
                },
            ) => c1 == c2 && n1 == n2,
            (
                Self::BoundMethod {
                    receiver: r1,
                    method: m1,
                },
                Self::BoundMethod {
                    receiver: r2,
                    method: m2,
                },
            ) => {
                m1 == m2
                    && match (r1.as_ref(), r2.as_ref()) {
                        (Value::List(a), Value::List(b)) => a.ptr_eq(b),
                        (Value::Map(a), Value::Map(b)) => a.ptr_eq(b),
                        (Value::Str(a), Value::Str(b)) => a.as_str() == b.as_str(),
                        (a, b) => a.py_eq(b),
                    }
            }
            (Self::BuiltinGlobal { name: n1 }, Self::BuiltinGlobal { name: n2 }) => n1 == n2,
            _ => false,
        }
    }
}

impl fmt::Debug for Callable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Native { name, .. } | Self::BuiltinGlobal { name } => {
                write!(f, "<function {name}>")
            }
            Self::Macro { name, chunk_id, .. } => write!(f, "<macro {name}#{chunk_id}>"),
            Self::BoundMethod { receiver, method } => {
                write!(
                    f,
                    "<built-in method {method} of {} object>",
                    receiver.kind_name()
                )
            }
        }
    }
}

#[derive(Debug)]
struct LoopInner {
    index0: usize,
    length: usize,
    depth0: usize,
    previtem: Value,
    nextitem: Value,
    last_changed: Option<Vec<Value>>,
    recursive_chunk: Option<usize>,
    captured: CapturedLocals,
}

/// Runtime `loop` context object exposed inside `{% for %}` bodies.
#[derive(Clone)]
pub struct LoopContext(Arc<Mutex<LoopInner>>);

impl LoopContext {
    /// Create a new `loop` context for a `for` loop.
    #[must_use]
    pub fn new(
        length: usize,
        depth0: usize,
        recursive_chunk: Option<usize>,
        captured: CapturedLocals,
    ) -> Self {
        Self(Arc::new(Mutex::new(LoopInner {
            index0: 0,
            length,
            depth0,
            previtem: Value::Undefined,
            nextitem: Value::Undefined,
            last_changed: None,
            recursive_chunk,
            captured,
        })))
    }

    /// Update the loop state for the current iteration.
    pub fn set_iteration(&self, index0: usize, previtem: Value, nextitem: Value) {
        let mut inner = lock_unpoison(&self.0);
        inner.index0 = index0;
        inner.previtem = previtem;
        inner.nextitem = nextitem;
    }

    /// 1-based iteration index (`loop.index`).
    #[must_use]
    pub fn index(&self) -> usize {
        lock_unpoison(&self.0).index0.saturating_add(1)
    }

    /// Total number of items in the loop (`loop.length`).
    #[must_use]
    pub fn length(&self) -> usize {
        lock_unpoison(&self.0).length
    }

    /// Look up a `loop.<attr>` attribute.
    #[must_use]
    pub fn get_attr(&self, name: &str) -> Value {
        let inner = lock_unpoison(&self.0);
        match name {
            "index" => Value::Int((inner.index0 + 1) as i128),
            "index0" => Value::Int(inner.index0 as i128),
            "revindex" => Value::Int(inner.length.saturating_sub(inner.index0) as i128),
            "revindex0" => Value::Int(inner.length.saturating_sub(inner.index0 + 1) as i128),
            "first" => Value::Bool(inner.index0 == 0),
            "last" => Value::Bool(inner.index0 + 1 >= inner.length),
            "length" => Value::Int(inner.length as i128),
            "previtem" => inner.previtem.clone(),
            "nextitem" => inner.nextitem.clone(),
            "depth" => Value::Int((inner.depth0 + 1) as i128),
            "depth0" => Value::Int(inner.depth0 as i128),
            _ => Value::Undefined,
        }
    }

    /// Implement `loop.cycle(*args)`.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidOperation`] if no arguments are supplied.
    pub fn cycle(&self, args: &[Value]) -> Result<Value, Error> {
        if args.is_empty() {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                "loop.cycle() requires at least one argument",
            ));
        }
        let idx = lock_unpoison(&self.0).index0 % args.len();
        Ok(args[idx].clone())
    }

    /// Implement `loop.changed(*args)`.
    ///
    /// # Errors
    ///
    /// Propagates [`ErrorKind::MaxDepthExceeded`] if comparing values exceeds
    /// `max_nesting_depth`.
    pub fn changed(&self, args: &[Value], max_nesting_depth: usize) -> Result<bool, Error> {
        let mut inner = lock_unpoison(&self.0);
        let unchanged = match &inner.last_changed {
            Some(prev) if prev.len() == args.len() => {
                let mut all_eq = true;
                for (a, b) in prev.iter().zip(args.iter()) {
                    if !a.try_py_eq(b, max_nesting_depth)? {
                        all_eq = false;
                        break;
                    }
                }
                all_eq
            }
            _ => false,
        };
        if unchanged {
            Ok(false)
        } else {
            inner.last_changed = Some(args.to_vec());
            Ok(true)
        }
    }

    /// Return `(chunk_id, next_depth0, captured)` if this loop is `recursive`.
    #[must_use]
    pub fn recursive_target(&self) -> Option<(usize, usize, CapturedLocals)> {
        let inner = lock_unpoison(&self.0);
        inner
            .recursive_chunk
            .map(|chunk_id| (chunk_id, inner.depth0 + 1, Arc::clone(&inner.captured)))
    }

    /// Raw identity address used for hashing and equality.
    #[must_use]
    pub fn ptr_id(&self) -> usize {
        Arc::as_ptr(&self.0).addr()
    }

    /// Whether two handles point to the exact same loop context (`is`).
    #[must_use]
    pub fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl fmt::Debug for LoopContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let inner = lock_unpoison(&self.0);
        write!(f, "<LoopContext {}/{}>", inner.index0 + 1, inner.length)
    }
}

fn lock_unpoison<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}
