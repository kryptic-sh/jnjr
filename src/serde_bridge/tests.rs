use serde::ser::{
    self,
    Serialize,
    SerializeMap,
    SerializeStruct,
    SerializeTuple,
    SerializeTupleStruct,
    Serializer,
};

use super::*;
use crate::env::{
    Context,
    Environment,
};

#[test]
fn primitives_and_options_serialize_to_matching_values() {
    assert_eq!(Value::from_serialize(&()).unwrap(), Value::None);
    assert_eq!(
        Value::from_serialize(&Option::<i32>::None).unwrap(),
        Value::None
    );
    assert_eq!(Value::from_serialize(&Some(7_i32)).unwrap(), Value::Int(7));
    assert_eq!(Value::from_serialize(&true).unwrap(), Value::Bool(true));
    assert_eq!(Value::from_serialize(&false).unwrap(), Value::Bool(false));
    assert_eq!(Value::from_serialize(&-42_i64).unwrap(), Value::Int(-42));
    assert_eq!(
        Value::from_serialize(&u64::MAX).unwrap(),
        Value::Int(i128::from(u64::MAX))
    );
    assert_eq!(Value::from_serialize(&3.5_f64).unwrap(), Value::Float(3.5));
    assert_eq!(Value::from_serialize(&'λ').unwrap(), Value::str("λ"));
    assert_eq!(Value::from_serialize("hello").unwrap(), Value::str("hello"));

    let overflow = Value::from_serialize(&u128::MAX).unwrap_err();
    assert_eq!(overflow.kind(), &ErrorKind::InvalidOperation);
}

#[test]
fn sequences_and_tuples_preserve_distinct_types() {
    let list_val = Value::from_serialize(&vec![1_i32, 2, 3]).unwrap();
    assert!(list_val.as_list().is_some());
    assert_eq!(
        list_val.as_list().unwrap().snapshot(),
        vec![Value::Int(1), Value::Int(2), Value::Int(3)]
    );

    let tuple_val = Value::from_serialize(&(1_i32, "a", true)).unwrap();
    assert_eq!(
        tuple_val.as_tuple(),
        Some(&[Value::Int(1), Value::str("a"), Value::Bool(true)][..])
    );

    struct Pair(i32, &'static str);
    impl Serialize for Pair {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            let mut ts = serializer.serialize_tuple_struct("Pair", 2)?;
            ts.serialize_field(&self.0)?;
            ts.serialize_field(&self.1)?;
            ts.end()
        }
    }
    let ts_val = Value::from_serialize(&Pair(9, "nine")).unwrap();
    assert_eq!(
        ts_val.as_tuple(),
        Some(&[Value::Int(9), Value::str("nine")][..])
    );
}

#[test]
fn map_and_struct_serialization_preserves_insertion_order() {
    struct OrderedMap<'a>(&'a [(&'a str, i32)]);

    impl Serialize for OrderedMap<'_> {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            let mut m = serializer.serialize_map(Some(self.0.len()))?;
            for (k, v) in self.0 {
                m.serialize_entry(k, v)?;
            }
            m.end()
        }
    }

    let ordered = OrderedMap(&[("z", 1), ("a", 2), ("m", 3)]);
    let val = Value::from_serialize(&ordered).unwrap();
    let env = Environment::new();
    let ctx = Context::new().with("d", val);
    assert_eq!(
        env.render_str("{{ d | tojson }}", &ctx).unwrap(),
        r#"{"z": 1, "a": 2, "m": 3}"#
    );

    struct OrderedStruct {
        zebra: i32,
        alpha: &'static str,
        middle: bool,
    }

    impl Serialize for OrderedStruct {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            let mut s = serializer.serialize_struct("OrderedStruct", 3)?;
            s.serialize_field("zebra", &self.zebra)?;
            s.serialize_field("alpha", self.alpha)?;
            s.serialize_field("middle", &self.middle)?;
            s.end()
        }
    }

    let st_val = Value::from_serialize(&OrderedStruct {
        zebra: 1,
        alpha: "two",
        middle: false,
    })
    .unwrap();
    let ctx2 = Context::new().with("s", st_val);
    assert_eq!(
        env.render_str("{{ s | tojson }}", &ctx2).unwrap(),
        r#"{"zebra": 1, "alpha": "two", "middle": false}"#
    );
}

#[test]
fn enum_variants_serialize_cleanly() {
    enum Sample {
        Unit,
        Newtype(i32),
        Tuple(i32, bool),
        Struct { x: i32 },
    }

    impl Serialize for Sample {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            match self {
                Self::Unit => serializer.serialize_unit_variant("Sample", 0, "Unit"),
                Self::Newtype(v) => serializer.serialize_newtype_variant("Sample", 1, "Newtype", v),
                Self::Tuple(a, b) => {
                    let mut tv = serializer.serialize_tuple_variant("Sample", 2, "Tuple", 2)?;
                    tv.serialize_field(a)?;
                    tv.serialize_field(b)?;
                    tv.end()
                }
                Self::Struct { x } => {
                    let mut sv = serializer.serialize_struct_variant("Sample", 3, "Struct", 1)?;
                    sv.serialize_field("x", x)?;
                    sv.end()
                }
            }
        }
    }

    assert_eq!(
        Value::from_serialize(&Sample::Unit).unwrap(),
        Value::str("Unit")
    );

    let nt = Value::from_serialize(&Sample::Newtype(5)).unwrap();
    assert_eq!(
        nt.as_map().unwrap().lock().get_str("Newtype"),
        Some(&Value::Int(5))
    );

    let tv = Value::from_serialize(&Sample::Tuple(1, true)).unwrap();
    assert_eq!(
        tv.as_map().unwrap().lock().get_str("Tuple"),
        Some(&Value::tuple(vec![Value::Int(1), Value::Bool(true)]))
    );

    let sv = Value::from_serialize(&Sample::Struct { x: 9 }).unwrap();
    let inner = sv
        .as_map()
        .unwrap()
        .lock()
        .get_str("Struct")
        .cloned()
        .unwrap();
    assert_eq!(
        inner.as_map().unwrap().lock().get_str("x"),
        Some(&Value::Int(9))
    );
}

#[test]
fn nesting_depth_limit_and_custom_errors_are_enforced() {
    struct Nested(usize);

    impl Serialize for Nested {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            if self.0 == 0 {
                serializer.serialize_i32(0)
            } else {
                let mut seq = serializer.serialize_tuple(1)?;
                seq.serialize_element(&Self(self.0 - 1))?;
                seq.end()
            }
        }
    }

    let limits = Limits {
        max_nesting_depth: 4,
        ..Limits::default()
    };
    assert!(Value::from_serialize_with_limits(&Nested(4), &limits).is_ok());
    let err = Value::from_serialize_with_limits(&Nested(5), &limits).unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::MaxDepthExceeded);

    struct Failing;
    impl Serialize for Failing {
        fn serialize<S: Serializer>(&self, _serializer: S) -> Result<S::Ok, S::Error> {
            Err(ser::Error::custom("boom"))
        }
    }
    let fail = Value::from_serialize(&Failing).unwrap_err();
    assert_eq!(fail.kind(), &ErrorKind::InvalidOperation);
    assert_eq!(fail.message(), "boom");
}

#[test]
fn unhashable_map_key_returns_type_error() {
    struct BadMap;

    impl Serialize for BadMap {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            let mut m = serializer.serialize_map(Some(1))?;
            m.serialize_entry(&vec![1_i32, 2], &"val")?;
            m.end()
        }
    }

    let err = Value::from_serialize(&BadMap).unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::Type);
}

#[test]
fn repeated_bytes_limit_is_enforced_for_strings_bytes_sequences_and_maps() {
    let str_limits = Limits {
        max_repeated_bytes: 4,
        ..Limits::default()
    };
    assert!(Value::from_serialize_with_limits("abcd", &str_limits).is_ok());
    assert_eq!(
        Value::from_serialize_with_limits("abcde", &str_limits)
            .unwrap_err()
            .kind(),
        &ErrorKind::LimitExceeded
    );

    struct RawBytes<'a>(&'a [u8]);
    impl Serialize for RawBytes<'_> {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            serializer.serialize_bytes(self.0)
        }
    }
    assert!(Value::from_serialize_with_limits(&RawBytes(&[1, 2, 3, 4]), &str_limits).is_ok());
    assert_eq!(
        Value::from_serialize_with_limits(&RawBytes(&[1, 2, 3, 4, 5]), &str_limits)
            .unwrap_err()
            .kind(),
        &ErrorKind::LimitExceeded
    );

    let seq_limits = Limits {
        max_repeated_bytes: std::mem::size_of::<Value>() * 2,
        ..Limits::default()
    };
    assert!(Value::from_serialize_with_limits(&vec![1_i32, 2], &seq_limits).is_ok());
    assert_eq!(
        Value::from_serialize_with_limits(&vec![1_i32, 2, 3], &seq_limits)
            .unwrap_err()
            .kind(),
        &ErrorKind::LimitExceeded
    );

    struct Pairs(usize);
    impl Serialize for Pairs {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            let mut m = serializer.serialize_map(Some(self.0))?;
            for i in 0..self.0 {
                m.serialize_entry(&i, &i)?;
            }
            m.end()
        }
    }
    let map_limits = Limits {
        max_repeated_bytes: std::mem::size_of::<Value>() * 4,
        ..Limits::default()
    };
    assert!(Value::from_serialize_with_limits(&Pairs(2), &map_limits).is_ok());
    assert_eq!(
        Value::from_serialize_with_limits(&Pairs(3), &map_limits)
            .unwrap_err()
            .kind(),
        &ErrorKind::LimitExceeded
    );
}

#[test]
fn map_serializer_rejects_duplicate_and_unpaired_keys() {
    struct DuplicateKey;
    impl Serialize for DuplicateKey {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            let mut m = serializer.serialize_map(Some(1))?;
            m.serialize_key("a")?;
            m.serialize_key("b")?;
            m.end()
        }
    }
    let dup_err = Value::from_serialize(&DuplicateKey).unwrap_err();
    assert_eq!(dup_err.kind(), &ErrorKind::InvalidOperation);

    struct UnpairedKey;
    impl Serialize for UnpairedKey {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            let mut m = serializer.serialize_map(Some(1))?;
            m.serialize_key("a")?;
            m.end()
        }
    }
    let unpaired_err = Value::from_serialize(&UnpairedKey).unwrap_err();
    assert_eq!(unpaired_err.kind(), &ErrorKind::InvalidOperation);
}
