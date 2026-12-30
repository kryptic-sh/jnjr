//! Deterministic insertion-ordered map with Python key equivalence.

use std::collections::hash_map::DefaultHasher;
use std::hash::{
    Hash,
    Hasher,
};
use std::sync::Arc;

use crate::error::Error;
use crate::limits::DEFAULT_MAX_NESTING_DEPTH;
use crate::value::Value;

const EMPTY_SLOT: usize = usize::MAX;
const TOMBSTONE_SLOT: usize = usize::MAX - 1;
const MIN_TABLE_SLOTS: usize = 8;

#[derive(Debug, Clone)]
struct Entry {
    hash: u64,
    key: Value,
    value: Value,
}

/// Insertion-ordered mapping from hashable [`Value`] keys to [`Value`]s.
///
/// Key matching follows Python dictionary semantics: `1 == True == 1.0`,
/// `0 == False == 0.0 == -0.0`, and unhashable containers (`list`, `dict`)
/// are rejected with [`crate::error::ErrorKind::Type`]. Updating an existing
/// key replaces its value in place without changing its position.
#[derive(Debug, Clone, Default)]
pub struct Map {
    entries: Vec<Option<Entry>>,
    slots: Vec<usize>,
    len: usize,
    tombstones: usize,
}

impl Map {
    /// Create an empty insertion-ordered map without allocating.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
            slots: Vec::new(),
            len: 0,
            tombstones: 0,
        }
    }

    /// Create an empty map pre-sized for at least `capacity` entries.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        if capacity == 0 {
            return Self::new();
        }
        let slots_len = table_size_for(capacity);
        Self {
            entries: Vec::with_capacity(capacity),
            slots: vec![EMPTY_SLOT; slots_len],
            len: 0,
            tombstones: 0,
        }
    }

    /// Number of live entries in the map.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether the map contains zero entries.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Look up `key` using Python key equivalence.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::ErrorKind::Type`] if `key` is unhashable.
    pub fn get(&self, key: &Value) -> Result<Option<&Value>, Error> {
        let hash = py_hash(key)?;
        let Some(slot) = self.find_slot_hashed(hash, key) else {
            return Ok(None);
        };
        let idx = self.slots[slot];
        Ok(self.entries[idx].as_ref().map(|entry| &entry.value))
    }

    /// Look up a mutable reference for `key` using Python key equivalence.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::ErrorKind::Type`] if `key` is unhashable.
    pub fn get_mut(&mut self, key: &Value) -> Result<Option<&mut Value>, Error> {
        let hash = py_hash(key)?;
        let Some(slot) = self.find_slot_hashed(hash, key) else {
            return Ok(None);
        };
        let idx = self.slots[slot];
        Ok(self.entries[idx].as_mut().map(|entry| &mut entry.value))
    }

    /// Infallible lookup for a string key.
    #[must_use]
    pub fn get_str(&self, key: &str) -> Option<&Value> {
        if self.len == 0 {
            return None;
        }
        let hash = hash_str(key);
        let mask = self.slots.len() - 1;
        let mut slot = (hash as usize) & mask;
        loop {
            let idx = self.slots[slot];
            if idx == EMPTY_SLOT {
                return None;
            }
            if idx != TOMBSTONE_SLOT {
                if let Some(entry) = &self.entries[idx] {
                    if entry.hash == hash && entry.key.as_str() == Some(key) {
                        return Some(&entry.value);
                    }
                }
            }
            slot = (slot + 1) & mask;
        }
    }

    /// Whether `key` is present in the map.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::ErrorKind::Type`] if `key` is unhashable.
    pub fn contains_key(&self, key: &Value) -> Result<bool, Error> {
        self.get(key).map(|found| found.is_some())
    }

    /// Insert or update `key` with `value`, returning any previous value.
    ///
    /// Updating an existing key keeps its original insertion position.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::ErrorKind::Type`] if `key` is unhashable.
    pub fn insert(&mut self, key: Value, value: Value) -> Result<Option<Value>, Error> {
        let hash = py_hash(&key)?;
        Ok(self.insert_hashed(hash, key, value))
    }

    /// Infallibly insert or update a string key, returning any previous value.
    pub fn insert_str(&mut self, key: impl Into<Arc<str>>, value: Value) -> Option<Value> {
        let key: Arc<str> = key.into();
        let hash = hash_str(&key);
        self.insert_hashed(hash, Value::from(key), value)
    }

    /// Remove `key` if present, preserving the insertion order of remaining entries.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::ErrorKind::Type`] if `key` is unhashable.
    pub fn remove(&mut self, key: &Value) -> Result<Option<Value>, Error> {
        let hash = py_hash(key)?;
        let Some(slot) = self.find_slot_hashed(hash, key) else {
            return Ok(None);
        };
        let idx = self.slots[slot];
        self.slots[slot] = TOMBSTONE_SLOT;
        self.len -= 1;
        self.tombstones += 1;
        let removed = self.entries[idx].take().map(|entry| entry.value);
        if self.entries.len() > self.len.saturating_mul(2).max(16) {
            self.rehash(table_size_for(self.len));
        }
        Ok(removed)
    }

    /// Remove all entries from the map.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.slots.fill(EMPTY_SLOT);
        self.len = 0;
        self.tombstones = 0;
    }

    /// Iterate over `(key, value)` pairs in insertion order.
    pub fn iter(&self) -> impl Iterator<Item = (&Value, &Value)> {
        self.entries
            .iter()
            .flatten()
            .map(|entry| (&entry.key, &entry.value))
    }

    /// Iterate over keys in insertion order.
    pub fn keys(&self) -> impl Iterator<Item = &Value> {
        self.entries.iter().flatten().map(|entry| &entry.key)
    }

    /// Iterate over values in insertion order.
    pub fn values(&self) -> impl Iterator<Item = &Value> {
        self.entries.iter().flatten().map(|entry| &entry.value)
    }

    fn insert_hashed(&mut self, hash: u64, key: Value, value: Value) -> Option<Value> {
        if self.slots.is_empty() {
            self.rehash(MIN_TABLE_SLOTS);
        } else if (self.len + self.tombstones + 1) * 4 >= self.slots.len() * 3 {
            let next_size = if self.len * 2 >= self.slots.len() {
                self.slots.len() * 2
            } else {
                self.slots.len()
            };
            self.rehash(next_size);
        }

        let mask = self.slots.len() - 1;
        let mut slot = (hash as usize) & mask;
        let mut first_tombstone = None;

        loop {
            let idx = self.slots[slot];
            if idx == EMPTY_SLOT {
                let target_slot = first_tombstone.unwrap_or(slot);
                if first_tombstone.is_some() {
                    self.tombstones -= 1;
                }
                let entry_idx = self.entries.len();
                self.entries.push(Some(Entry { hash, key, value }));
                self.slots[target_slot] = entry_idx;
                self.len += 1;
                return None;
            }
            if idx == TOMBSTONE_SLOT {
                if first_tombstone.is_none() {
                    first_tombstone = Some(slot);
                }
            } else if let Some(entry) = &mut self.entries[idx] {
                if entry.hash == hash && entry.key.py_eq(&key) {
                    return Some(std::mem::replace(&mut entry.value, value));
                }
            }
            slot = (slot + 1) & mask;
        }
    }

    fn find_slot_hashed(&self, hash: u64, key: &Value) -> Option<usize> {
        if self.len == 0 || self.slots.is_empty() {
            return None;
        }
        let mask = self.slots.len() - 1;
        let mut slot = (hash as usize) & mask;
        loop {
            let idx = self.slots[slot];
            if idx == EMPTY_SLOT {
                return None;
            }
            if idx != TOMBSTONE_SLOT {
                if let Some(entry) = &self.entries[idx] {
                    if entry.hash == hash && entry.key.py_eq(key) {
                        return Some(slot);
                    }
                }
            }
            slot = (slot + 1) & mask;
        }
    }

    fn rehash(&mut self, new_slots_len: usize) {
        let slots_len = new_slots_len.max(MIN_TABLE_SLOTS).next_power_of_two();
        let mut compacted = Vec::with_capacity(self.len);
        let mut new_slots = vec![EMPTY_SLOT; slots_len];
        let mask = slots_len - 1;

        for entry in self.entries.drain(..).flatten() {
            let mut slot = (entry.hash as usize) & mask;
            while new_slots[slot] != EMPTY_SLOT {
                slot = (slot + 1) & mask;
            }
            new_slots[slot] = compacted.len();
            compacted.push(Some(entry));
        }

        self.entries = compacted;
        self.slots = new_slots;
        self.len = self.entries.len();
        self.tombstones = 0;
    }
}

impl PartialEq for Map {
    fn eq(&self, other: &Self) -> bool {
        if self.len != other.len {
            return false;
        }
        for (key, value) in self.iter() {
            match other.get(key) {
                Ok(Some(other_val)) if value.py_eq(other_val) => {}
                _ => return false,
            }
        }
        true
    }
}

impl<'a> IntoIterator for &'a Map {
    type Item = (&'a Value, &'a Value);
    type IntoIter = MapIter<'a>;

    fn into_iter(self) -> Self::IntoIter {
        MapIter {
            inner: self.entries.iter(),
        }
    }
}

/// Borrowing iterator over [`Map`] entries in insertion order.
pub struct MapIter<'a> {
    inner: std::slice::Iter<'a, Option<Entry>>,
}

impl<'a> Iterator for MapIter<'a> {
    type Item = (&'a Value, &'a Value);

    fn next(&mut self) -> Option<Self::Item> {
        self.inner
            .by_ref()
            .flatten()
            .next()
            .map(|entry| (&entry.key, &entry.value))
    }
}

impl IntoIterator for Map {
    type Item = (Value, Value);
    type IntoIter = MapIntoIter;

    fn into_iter(self) -> Self::IntoIter {
        MapIntoIter {
            inner: self.entries.into_iter(),
        }
    }
}

/// Owning iterator over [`Map`] entries in insertion order.
pub struct MapIntoIter {
    inner: std::vec::IntoIter<Option<Entry>>,
}

impl Iterator for MapIntoIter {
    type Item = (Value, Value);

    fn next(&mut self) -> Option<Self::Item> {
        self.inner
            .by_ref()
            .flatten()
            .next()
            .map(|entry| (entry.key, entry.value))
    }
}

impl<K: Into<Arc<str>>> FromIterator<(K, Value)> for Map {
    fn from_iter<T: IntoIterator<Item = (K, Value)>>(iter: T) -> Self {
        let iter = iter.into_iter();
        let (lower, _) = iter.size_hint();
        let mut map = Self::with_capacity(lower);
        for (k, v) in iter {
            map.insert_str(k, v);
        }
        map
    }
}

fn table_size_for(entries: usize) -> usize {
    let needed = (entries.saturating_mul(4) / 3).saturating_add(1);
    needed.max(MIN_TABLE_SLOTS).next_power_of_two()
}

pub(crate) fn py_hash(value: &Value) -> Result<u64, Error> {
    let mut hasher = DefaultHasher::new();
    value.py_hash_into(&mut hasher, 0, DEFAULT_MAX_NESTING_DEPTH)?;
    Ok(hasher.finish())
}

pub(crate) fn hash_str(s: &str) -> u64 {
    let mut hasher = DefaultHasher::new();
    3u8.hash(&mut hasher);
    s.hash(&mut hasher);
    hasher.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::ErrorKind;

    #[test]
    fn preserves_insertion_order_across_updates_and_deletes() {
        let mut map = Map::new();
        map.insert_str("first", Value::from(1));
        map.insert_str("second", Value::from(2));
        map.insert_str("third", Value::from(3));
        assert_eq!(
            map.insert_str("second", Value::from(20)),
            Some(Value::from(2))
        );

        let removed = map.remove(&Value::from("first")).unwrap();
        assert_eq!(removed, Some(Value::from(1)));
        map.insert_str("fourth", Value::from(4));

        let items: Vec<(&str, i128)> = map
            .iter()
            .map(|(k, v)| (k.as_str().unwrap(), v.as_int().unwrap()))
            .collect();
        assert_eq!(items, vec![("second", 20), ("third", 3), ("fourth", 4)]);
    }

    #[test]
    fn numeric_keys_follow_python_equivalence() {
        let mut map = Map::new();
        map.insert(Value::from(1), Value::from("one")).unwrap();
        assert_eq!(
            map.get(&Value::from(true)).unwrap(),
            Some(&Value::from("one"))
        );
        assert_eq!(
            map.get(&Value::from(1.0)).unwrap(),
            Some(&Value::from("one"))
        );

        let prev = map.insert(Value::from(true), Value::from("true")).unwrap();
        assert_eq!(prev, Some(Value::from("one")));
        assert_eq!(map.len(), 1);
        // Updating with an equivalent key keeps the original key object (`Int(1)`).
        assert!(matches!(map.keys().next(), Some(Value::Int(1))));
        assert_eq!(
            map.get(&Value::from(1.0)).unwrap(),
            Some(&Value::from("true"))
        );

        map.insert(Value::from(-0.0), Value::from("zero")).unwrap();
        assert_eq!(
            map.get(&Value::from(false)).unwrap(),
            Some(&Value::from("zero"))
        );
        assert_eq!(
            map.get(&Value::from(0)).unwrap(),
            Some(&Value::from("zero"))
        );

        // Large exact `i128` keys match their exact `f64` powers of two.
        for shift in [60_u32, 100_u32] {
            let big = 1_i128 << shift;
            map.insert(Value::from(big), Value::from(shift)).unwrap();
            assert_eq!(
                map.get(&Value::from(big as f64)).unwrap(),
                Some(&Value::from(shift))
            );
        }
        map.insert(Value::from(i128::MIN), Value::from("min"))
            .unwrap();
        assert_eq!(
            map.get(&Value::from(i128::MIN as f64)).unwrap(),
            Some(&Value::from("min"))
        );

        // Tuple keys compare recursively under Python numeric equivalence.
        let tuple_a = Value::tuple(vec![Value::from(1), Value::from(0.0)]);
        let tuple_b = Value::tuple(vec![Value::from(true), Value::from(-0.0)]);
        map.insert(tuple_a, Value::from("pair")).unwrap();
        assert_eq!(map.get(&tuple_b).unwrap(), Some(&Value::from("pair")));
    }

    #[test]
    fn nan_keys_do_not_match_or_loop_forever() {
        let mut a = Map::new();
        assert_eq!(
            a.insert(Value::from(f64::NAN), Value::from(1)).unwrap(),
            None
        );
        assert_eq!(
            a.insert(Value::from(f64::NAN), Value::from(2)).unwrap(),
            None
        );
        assert_eq!(a.len(), 2);
        assert_eq!(a.get(&Value::from(f64::NAN)).unwrap(), None);

        let mut b = Map::new();
        b.insert(Value::from(f64::NAN), Value::from(1)).unwrap();
        b.insert(Value::from(f64::NAN), Value::from(2)).unwrap();
        assert_ne!(a, b);
    }

    #[test]
    fn unhashable_keys_are_rejected() {
        let mut map = Map::new();
        let list_key = Value::from(vec![Value::from(1)]);
        assert_eq!(
            map.insert(list_key.clone(), Value::from(1))
                .unwrap_err()
                .kind(),
            &ErrorKind::Type
        );
        assert_eq!(map.get(&list_key).unwrap_err().kind(), &ErrorKind::Type);

        let tuple_with_list = Value::tuple(vec![list_key]);
        assert_eq!(
            map.insert(tuple_with_list, Value::from(1))
                .unwrap_err()
                .kind(),
            &ErrorKind::Type
        );
    }

    #[test]
    fn map_equality_ignores_insertion_order() {
        let mut a = Map::new();
        a.insert_str("x", Value::from(1));
        a.insert_str("y", Value::from(2));

        let mut b = Map::new();
        b.insert_str("y", Value::from(2.0));
        b.insert_str("x", Value::from(true));

        assert_eq!(a, b);
    }

    #[test]
    fn tombstones_compact_across_many_insert_remove_cycles() {
        let mut map = Map::new();
        for i in 0..200_i128 {
            map.insert(Value::from(i), Value::from(i * 10)).unwrap();
        }
        for i in 0..180_i128 {
            assert_eq!(
                map.remove(&Value::from(i)).unwrap(),
                Some(Value::from(i * 10))
            );
        }
        assert_eq!(map.len(), 20);
        let keys: Vec<i128> = map.keys().map(|k| k.as_int().unwrap()).collect();
        assert_eq!(keys, (180..200).collect::<Vec<_>>());
    }
}
