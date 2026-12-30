//! Direct `serde::Serialize` to [`Value`] conversion preserving map insertion
//! order and enforcing [`Limits`].

#[cfg(test)]
mod tests;

use std::fmt;
use std::sync::Arc;

use serde::ser::{
    self,
    Serialize,
    SerializeMap,
    SerializeSeq,
    SerializeStruct,
    SerializeStructVariant,
    SerializeTuple,
    SerializeTupleStruct,
    SerializeTupleVariant,
    Serializer,
};

use crate::error::{
    Error,
    ErrorKind,
};
use crate::limits::Limits;
use crate::map::Map;
use crate::methods::{
    check_map_bytes,
    check_seq_bytes,
};
use crate::value::Value;

const MAX_PREALLOC_HINT: usize = 1024;

/// Convert any [`serde::Serialize`] value into a [`Value`] under
/// [`Limits::default`], preserving map and struct field insertion order.
///
/// # Errors
///
/// Returns [`ErrorKind::MaxDepthExceeded`] if container nesting reaches
/// [`Limits::max_nesting_depth`], [`ErrorKind::LimitExceeded`] if a string,
/// byte slice, sequence, or map exceeds [`Limits::max_repeated_bytes`],
/// [`ErrorKind::Type`] if a map uses an unhashable key, or
/// [`ErrorKind::InvalidOperation`] on serializer failures (such as a `u128`
/// exceeding `i128::MAX`).
pub fn to_value<T: Serialize + ?Sized>(value: &T) -> Result<Value, Error> {
    to_value_with_limits(value, &Limits::default())
}

/// Convert any [`serde::Serialize`] value into a [`Value`] under explicit
/// [`Limits`], preserving map and struct field insertion order.
///
/// # Errors
///
/// Returns [`ErrorKind::MaxDepthExceeded`] if container nesting reaches
/// `limits.max_nesting_depth`, [`ErrorKind::LimitExceeded`] if a string, byte
/// slice, sequence, or map exceeds `limits.max_repeated_bytes`,
/// [`ErrorKind::Type`] if a map uses an unhashable key, or
/// [`ErrorKind::InvalidOperation`] on serializer failures.
pub fn to_value_with_limits<T: Serialize + ?Sized>(
    value: &T,
    limits: &Limits,
) -> Result<Value, Error> {
    let serializer = ValueSerializer { limits, depth: 0 };
    value.serialize(serializer).map_err(|err| err.0)
}

impl Value {
    /// Convert any [`serde::Serialize`] value into a [`Value`] under
    /// [`Limits::default`], preserving map insertion order.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::MaxDepthExceeded`], [`ErrorKind::LimitExceeded`],
    /// [`ErrorKind::Type`], or [`ErrorKind::InvalidOperation`] on
    /// serialization failure.
    pub fn from_serialize<T: Serialize + ?Sized>(value: &T) -> Result<Self, Error> {
        to_value(value)
    }

    /// Convert any [`serde::Serialize`] value into a [`Value`] under explicit
    /// [`Limits`], preserving map insertion order.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::MaxDepthExceeded`], [`ErrorKind::LimitExceeded`],
    /// [`ErrorKind::Type`], or [`ErrorKind::InvalidOperation`] on
    /// serialization failure.
    pub fn from_serialize_with_limits<T: Serialize + ?Sized>(
        value: &T,
        limits: &Limits,
    ) -> Result<Self, Error> {
        to_value_with_limits(value, limits)
    }
}

#[derive(Debug)]
struct SerdeError(Error);

impl fmt::Display for SerdeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, f)
    }
}

impl std::error::Error for SerdeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        std::error::Error::source(&self.0)
    }
}

impl ser::Error for SerdeError {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        Self(Error::new(ErrorKind::InvalidOperation, msg.to_string()))
    }
}

impl From<Error> for SerdeError {
    fn from(err: Error) -> Self {
        Self(err)
    }
}

#[derive(Clone, Copy)]
struct ValueSerializer<'a> {
    limits: &'a Limits,
    depth: usize,
}

impl<'a> ValueSerializer<'a> {
    fn child(self) -> Result<Self, SerdeError> {
        self.limits.check_nesting_depth(self.depth)?;
        Ok(Self {
            limits: self.limits,
            depth: self.depth + 1,
        })
    }
}

fn bounded_hint(len: Option<usize>) -> usize {
    len.map_or(0, |n| n.min(MAX_PREALLOC_HINT))
}

impl<'a> Serializer for ValueSerializer<'a> {
    type Ok = Value;
    type Error = SerdeError;

    type SerializeSeq = SeqSerializer<'a>;
    type SerializeTuple = TupleSerializer<'a>;
    type SerializeTupleStruct = TupleSerializer<'a>;
    type SerializeTupleVariant = TupleVariantSerializer<'a>;
    type SerializeMap = MapSerializer<'a>;
    type SerializeStruct = StructSerializer<'a>;
    type SerializeStructVariant = StructVariantSerializer<'a>;

    fn serialize_bool(self, v: bool) -> Result<Value, SerdeError> {
        Ok(Value::Bool(v))
    }

    fn serialize_i8(self, v: i8) -> Result<Value, SerdeError> {
        Ok(Value::Int(i128::from(v)))
    }

    fn serialize_i16(self, v: i16) -> Result<Value, SerdeError> {
        Ok(Value::Int(i128::from(v)))
    }

    fn serialize_i32(self, v: i32) -> Result<Value, SerdeError> {
        Ok(Value::Int(i128::from(v)))
    }

    fn serialize_i64(self, v: i64) -> Result<Value, SerdeError> {
        Ok(Value::Int(i128::from(v)))
    }

    fn serialize_i128(self, v: i128) -> Result<Value, SerdeError> {
        Ok(Value::Int(v))
    }

    fn serialize_u8(self, v: u8) -> Result<Value, SerdeError> {
        Ok(Value::Int(i128::from(v)))
    }

    fn serialize_u16(self, v: u16) -> Result<Value, SerdeError> {
        Ok(Value::Int(i128::from(v)))
    }

    fn serialize_u32(self, v: u32) -> Result<Value, SerdeError> {
        Ok(Value::Int(i128::from(v)))
    }

    fn serialize_u64(self, v: u64) -> Result<Value, SerdeError> {
        Ok(Value::Int(i128::from(v)))
    }

    fn serialize_u128(self, v: u128) -> Result<Value, SerdeError> {
        let int = i128::try_from(v).map_err(|_| {
            SerdeError(Error::new(
                ErrorKind::InvalidOperation,
                format!("u128 value {v} exceeds i128::MAX"),
            ))
        })?;
        Ok(Value::Int(int))
    }

    fn serialize_f32(self, v: f32) -> Result<Value, SerdeError> {
        Ok(Value::Float(f64::from(v)))
    }

    fn serialize_f64(self, v: f64) -> Result<Value, SerdeError> {
        Ok(Value::Float(v))
    }

    fn serialize_char(self, v: char) -> Result<Value, SerdeError> {
        let mut buf = [0_u8; 4];
        Ok(Value::str(v.encode_utf8(&mut buf)))
    }

    fn serialize_str(self, v: &str) -> Result<Value, SerdeError> {
        self.limits.check_repeated_bytes(v.len())?;
        Ok(Value::str(v))
    }

    fn serialize_bytes(self, v: &[u8]) -> Result<Value, SerdeError> {
        self.limits.check_repeated_bytes(v.len())?;
        Ok(Value::Bytes(Arc::from(v)))
    }

    fn serialize_none(self) -> Result<Value, SerdeError> {
        Ok(Value::None)
    }

    fn serialize_some<T: Serialize + ?Sized>(self, value: &T) -> Result<Value, SerdeError> {
        value.serialize(self)
    }

    fn serialize_unit(self) -> Result<Value, SerdeError> {
        Ok(Value::None)
    }

    fn serialize_unit_struct(self, _name: &'static str) -> Result<Value, SerdeError> {
        Ok(Value::None)
    }

    fn serialize_unit_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
    ) -> Result<Value, SerdeError> {
        Ok(Value::str(variant))
    }

    fn serialize_newtype_struct<T: Serialize + ?Sized>(
        self,
        _name: &'static str,
        value: &T,
    ) -> Result<Value, SerdeError> {
        value.serialize(self)
    }

    fn serialize_newtype_variant<T: Serialize + ?Sized>(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        value: &T,
    ) -> Result<Value, SerdeError> {
        let child = self.child()?;
        let inner = value.serialize(child)?;
        let mut map = Map::with_capacity(1);
        map.insert_str(variant, inner);
        Ok(Value::map(map))
    }

    fn serialize_seq(self, len: Option<usize>) -> Result<Self::SerializeSeq, SerdeError> {
        let child = self.child()?;
        Ok(SeqSerializer {
            child,
            items: Vec::with_capacity(bounded_hint(len)),
        })
    }

    fn serialize_tuple(self, len: usize) -> Result<Self::SerializeTuple, SerdeError> {
        let child = self.child()?;
        Ok(TupleSerializer {
            child,
            items: Vec::with_capacity(bounded_hint(Some(len))),
        })
    }

    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        len: usize,
    ) -> Result<Self::SerializeTupleStruct, SerdeError> {
        self.serialize_tuple(len)
    }

    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        len: usize,
    ) -> Result<Self::SerializeTupleVariant, SerdeError> {
        let outer = self.child()?;
        let inner = outer.child()?;
        Ok(TupleVariantSerializer {
            variant,
            child: inner,
            items: Vec::with_capacity(bounded_hint(Some(len))),
        })
    }

    fn serialize_map(self, len: Option<usize>) -> Result<Self::SerializeMap, SerdeError> {
        let child = self.child()?;
        Ok(MapSerializer {
            child,
            map: Map::with_capacity(bounded_hint(len)),
            pending_key: None,
        })
    }

    fn serialize_struct(
        self,
        _name: &'static str,
        len: usize,
    ) -> Result<Self::SerializeStruct, SerdeError> {
        let child = self.child()?;
        Ok(StructSerializer {
            child,
            map: Map::with_capacity(bounded_hint(Some(len))),
        })
    }

    fn serialize_struct_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        len: usize,
    ) -> Result<Self::SerializeStructVariant, SerdeError> {
        let outer = self.child()?;
        let inner = outer.child()?;
        Ok(StructVariantSerializer {
            variant,
            child: inner,
            map: Map::with_capacity(bounded_hint(Some(len))),
        })
    }
}

struct SeqSerializer<'a> {
    child: ValueSerializer<'a>,
    items: Vec<Value>,
}

impl SerializeSeq for SeqSerializer<'_> {
    type Ok = Value;
    type Error = SerdeError;

    fn serialize_element<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), SerdeError> {
        check_seq_bytes(self.items.len().saturating_add(1), self.child.limits)?;
        self.items.push(value.serialize(self.child)?);
        Ok(())
    }

    fn end(self) -> Result<Value, SerdeError> {
        Ok(Value::list(self.items))
    }
}

struct TupleSerializer<'a> {
    child: ValueSerializer<'a>,
    items: Vec<Value>,
}

impl SerializeTuple for TupleSerializer<'_> {
    type Ok = Value;
    type Error = SerdeError;

    fn serialize_element<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), SerdeError> {
        check_seq_bytes(self.items.len().saturating_add(1), self.child.limits)?;
        self.items.push(value.serialize(self.child)?);
        Ok(())
    }

    fn end(self) -> Result<Value, SerdeError> {
        Ok(Value::tuple(self.items))
    }
}

impl SerializeTupleStruct for TupleSerializer<'_> {
    type Ok = Value;
    type Error = SerdeError;

    fn serialize_field<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), SerdeError> {
        check_seq_bytes(self.items.len().saturating_add(1), self.child.limits)?;
        self.items.push(value.serialize(self.child)?);
        Ok(())
    }

    fn end(self) -> Result<Value, SerdeError> {
        Ok(Value::tuple(self.items))
    }
}

struct TupleVariantSerializer<'a> {
    variant: &'static str,
    child: ValueSerializer<'a>,
    items: Vec<Value>,
}

impl SerializeTupleVariant for TupleVariantSerializer<'_> {
    type Ok = Value;
    type Error = SerdeError;

    fn serialize_field<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), SerdeError> {
        check_seq_bytes(self.items.len().saturating_add(1), self.child.limits)?;
        self.items.push(value.serialize(self.child)?);
        Ok(())
    }

    fn end(self) -> Result<Value, SerdeError> {
        let mut map = Map::with_capacity(1);
        map.insert_str(self.variant, Value::tuple(self.items));
        Ok(Value::map(map))
    }
}

struct MapSerializer<'a> {
    child: ValueSerializer<'a>,
    map: Map,
    pending_key: Option<Value>,
}

impl SerializeMap for MapSerializer<'_> {
    type Ok = Value;
    type Error = SerdeError;

    fn serialize_key<T: Serialize + ?Sized>(&mut self, key: &T) -> Result<(), SerdeError> {
        if self.pending_key.is_some() {
            return Err(SerdeError(Error::new(
                ErrorKind::InvalidOperation,
                "serialize_key called twice without serialize_value",
            )));
        }
        let key_val = key.serialize(self.child)?;
        self.pending_key = Some(key_val);
        Ok(())
    }

    fn serialize_value<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), SerdeError> {
        let Some(key) = self.pending_key.take() else {
            return Err(SerdeError(Error::new(
                ErrorKind::InvalidOperation,
                "serialize_value called before serialize_key",
            )));
        };
        check_map_bytes(self.map.len().saturating_add(1), self.child.limits)?;
        let val = value.serialize(self.child)?;
        self.map.insert(key, val)?;
        Ok(())
    }

    fn end(self) -> Result<Value, SerdeError> {
        if self.pending_key.is_some() {
            return Err(SerdeError(Error::new(
                ErrorKind::InvalidOperation,
                "map ended with an unpaired key",
            )));
        }
        Ok(Value::map(self.map))
    }
}

struct StructSerializer<'a> {
    child: ValueSerializer<'a>,
    map: Map,
}

impl SerializeStruct for StructSerializer<'_> {
    type Ok = Value;
    type Error = SerdeError;

    fn serialize_field<T: Serialize + ?Sized>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), SerdeError> {
        check_map_bytes(self.map.len().saturating_add(1), self.child.limits)?;
        let val = value.serialize(self.child)?;
        self.map.insert_str(key, val);
        Ok(())
    }

    fn end(self) -> Result<Value, SerdeError> {
        Ok(Value::map(self.map))
    }
}

struct StructVariantSerializer<'a> {
    variant: &'static str,
    child: ValueSerializer<'a>,
    map: Map,
}

impl SerializeStructVariant for StructVariantSerializer<'_> {
    type Ok = Value;
    type Error = SerdeError;

    fn serialize_field<T: Serialize + ?Sized>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), SerdeError> {
        check_map_bytes(self.map.len().saturating_add(1), self.child.limits)?;
        let val = value.serialize(self.child)?;
        self.map.insert_str(key, val);
        Ok(())
    }

    fn end(self) -> Result<Value, SerdeError> {
        let mut outer = Map::with_capacity(1);
        outer.insert_str(self.variant, Value::map(self.map));
        Ok(Value::map(outer))
    }
}
