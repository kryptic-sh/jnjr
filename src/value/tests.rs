use super::*;

#[test]
fn truthiness_follows_python_rules() {
    let falsy = vec![
        Value::Undefined,
        Value::None,
        Value::from(false),
        Value::from(0),
        Value::from(0.0),
        Value::from(-0.0),
        Value::from(""),
        Value::from(b"".as_slice()),
        Value::list(Vec::new()),
        Value::tuple(Vec::new()),
        Value::map(Map::new()),
        Value::Range(Range::new(5, 2, 1).unwrap()),
    ];
    for v in falsy {
        assert!(!v.is_truthy(), "{v:?} should be falsy");
    }

    let mut non_empty_map = Map::new();
    non_empty_map.insert_str("a", Value::from(1));

    let truthy = vec![
        Value::from(true),
        Value::from(1),
        Value::from(-1),
        Value::from(0.5),
        Value::from(f64::NAN),
        Value::from(f64::INFINITY),
        Value::from("0"),
        Value::from(b"\x00".as_slice()),
        Value::list(vec![Value::None]),
        Value::tuple(vec![Value::None]),
        Value::map(non_empty_map),
        Value::Range(Range::new(0, 1, 1).unwrap()),
        Value::Namespace(Namespace::new()),
        Value::Iterator(SharedIter::from_vec(Vec::new())),
        Value::Callable(Callable::native("f", |_, _| Ok(Value::None))),
    ];
    for v in truthy {
        assert!(v.is_truthy(), "{v:?} should be truthy");
    }
}

#[test]
fn python_equality_handles_numeric_subtypes_and_precision() {
    assert_eq!(Value::from(1), Value::from(true));
    assert_eq!(Value::from(0), Value::from(false));
    assert_eq!(Value::from(1), Value::from(1.0));
    assert_eq!(Value::from(true), Value::from(1.0));
    assert_eq!(Value::from(0.0), Value::from(-0.0));
    assert_eq!(Value::from(false), Value::from(-0.0));
    assert_ne!(Value::from(f64::NAN), Value::from(f64::NAN));
    assert_ne!(Value::from(2), Value::from(true));

    // 2^53 + 1 must not equal 2^53.0 despite rounding to the same f64.
    let exact_pow = 1_i128 << 53;
    assert_eq!(Value::from(exact_pow), Value::from(exact_pow as f64));
    assert_ne!(Value::from(exact_pow + 1), Value::from(exact_pow as f64));

    // i128::MAX must not equal 2^127.0.
    let two_127 = -(i128::MIN as f64);
    assert_ne!(Value::from(i128::MAX), Value::from(two_127));
}

#[test]
fn python_equality_distinguishes_containers_and_matches_ranges() {
    assert_ne!(
        Value::list(vec![Value::from(1), Value::from(2)]),
        Value::tuple(vec![Value::from(1), Value::from(2)])
    );
    assert_ne!(Value::from("abc"), Value::from(b"abc".as_slice()));
    assert_eq!(Value::Undefined, Value::Undefined);
    assert_ne!(Value::Undefined, Value::None);
    assert_eq!(Value::safe_str("hi"), Value::str("hi"));

    // Empty and length-1 ranges compare by yielded sequence.
    assert_eq!(Range::new(0, 0, 1).unwrap(), Range::new(10, 2, 3).unwrap());
    assert_eq!(Range::new(0, 1, 1).unwrap(), Range::new(0, 5, 10).unwrap());
    assert_eq!(Range::new(0, 5, 2).unwrap(), Range::new(0, 6, 2).unwrap());
    assert_ne!(Range::new(0, 5, 2).unwrap(), Range::new(0, 7, 2).unwrap());
    assert_eq!(
        Range::new(i128::MIN, i128::MAX, i128::MAX)
            .unwrap()
            .len_u128(),
        3
    );
    let r = Range::new(1, 5, 2).unwrap();
    assert_eq!((r.start(), r.stop(), r.step()), (1, 5, 2));
    assert_eq!(r, Range::new(1, 4, 2).unwrap());
    assert_eq!(
        Range::new(0, 1, 0).unwrap_err().kind(),
        &ErrorKind::InvalidOperation
    );
}

#[test]
fn cyclic_lists_compare_and_reject_excessive_nesting() {
    let a = SharedList::new(Vec::new());
    a.lock().push(Value::List(a.clone()));
    let b = SharedList::new(Vec::new());
    b.lock().push(Value::List(b.clone()));
    assert_eq!(Value::List(a), Value::List(b));

    let mut deep = Value::from(1);
    for _ in 0..10 {
        deep = Value::tuple(vec![deep]);
    }
    assert_eq!(
        deep.try_py_eq(&deep, 5).unwrap_err().kind(),
        &ErrorKind::MaxDepthExceeded
    );
}

#[test]
fn namespace_and_iterator_use_identity_equality() {
    let ns1 = Namespace::new();
    ns1.set("a", Value::from(1));
    let ns2 = Namespace::new();
    ns2.set("a", Value::from(1));
    assert_eq!(Value::Namespace(ns1.clone()), Value::Namespace(ns1.clone()));
    assert_ne!(Value::Namespace(ns1), Value::Namespace(ns2));

    let it = SharedIter::from_vec(vec![Value::from(1), Value::from(2)]);
    assert_eq!(it.remaining_len(), Some(2));
    assert_eq!(it.next_item().unwrap(), Some(Value::from(1)));
    assert_eq!(it.next_item().unwrap(), Some(Value::from(2)));
    assert_eq!(it.next_item().unwrap(), None);
}
