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
use crate::map::Map;
use crate::value::Value;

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

    /// Callable's display name.
    #[must_use]
    pub fn name(&self) -> &str {
        match self {
            Self::Native { name, .. } | Self::Macro { name, .. } => name,
        }
    }

    /// Invoke a native callable directly.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidOperation`] if called on a template [`Self::Macro`]
    /// outside the VM, or propagates errors returned by the native callback.
    pub fn call(&self, args: &[Value], kwargs: &Map) -> Result<Value, Error> {
        match self {
            Self::Native { func, .. } => func(args, kwargs),
            Self::Macro { name, .. } => Err(Error::new(
                ErrorKind::InvalidOperation,
                format!("macro '{name}' cannot be invoked outside template execution"),
            )),
        }
    }

    /// Whether two callables refer to the same underlying function or macro.
    #[must_use]
    pub fn same_target(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Native { func: a, .. }, Self::Native { func: b, .. }) => Arc::ptr_eq(a, b),
            (
                Self::Macro {
                    name: n1,
                    chunk_id: c1,
                },
                Self::Macro {
                    name: n2,
                    chunk_id: c2,
                },
            ) => c1 == c2 && n1 == n2,
            _ => false,
        }
    }
}

impl fmt::Debug for Callable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Native { name, .. } => write!(f, "<function {name}>"),
            Self::Macro { name, chunk_id } => write!(f, "<macro {name}#{chunk_id}>"),
        }
    }
}

fn lock_unpoison<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}
