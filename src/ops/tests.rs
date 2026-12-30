use super::*;
use crate::map::Map;

#[test]
fn concat_formats_all_value_types_with_python_str() {
    let limits = Limits::default();
    assert_eq!(
        concat(&Value::from("v="), &Value::from(1.0), &limits)
            .unwrap()
            .as_str(),
        Some("v=1.0")
    );
    assert_eq!(
        concat(&Value::from(true), &Value::None, &limits)
            .unwrap()
            .as_str(),
        Some("TrueNone")
    );
    assert_eq!(
        concat(&Value::Undefined, &Value::from(42), &limits)
            .unwrap()
            .as_str(),
        Some("42")
    );
    let list = Value::list(vec![Value::from(1), Value::from("a")]);
    assert_eq!(
        concat(&list, &Value::tuple(vec![Value::from(2)]), &limits)
            .unwrap()
            .as_str(),
        Some("[1, 'a'](2,)")
    );
}

#[test]
fn arithmetic_follows_python_floor_div_modulo_and_true_div() {
    let limits = Limits::default();
    assert_eq!(
        div(&Value::from(5), &Value::from(2)).unwrap(),
        Value::Float(2.5)
    );
    assert_eq!(
        div(&Value::from(1), &Value::from(0)).unwrap_err().kind(),
        &ErrorKind::ZeroDivision
    );

    // Python floor division rounds toward -infinity.
    assert_eq!(
        floor_div(&Value::from(7), &Value::from(3)).unwrap(),
        Value::Int(2)
    );
    assert_eq!(
        floor_div(&Value::from(-7), &Value::from(3)).unwrap(),
        Value::Int(-3)
    );
    assert_eq!(
        floor_div(&Value::from(7), &Value::from(-3)).unwrap(),
        Value::Int(-3)
    );
    assert_eq!(
        floor_div(&Value::from(-7), &Value::from(-3)).unwrap(),
        Value::Int(2)
    );
    assert_eq!(
        floor_div(&Value::from(-7.0), &Value::from(3)).unwrap(),
        Value::Float(-3.0)
    );
    assert_eq!(
        floor_div(&Value::from(1), &Value::from(0))
            .unwrap_err()
            .kind(),
        &ErrorKind::ZeroDivision
    );

    // Python modulo carries the sign of the divisor.
    assert_eq!(
        modulo(&Value::from(7), &Value::from(3)).unwrap(),
        Value::Int(1)
    );
    assert_eq!(
        modulo(&Value::from(-7), &Value::from(3)).unwrap(),
        Value::Int(2)
    );
    assert_eq!(
        modulo(&Value::from(7), &Value::from(-3)).unwrap(),
        Value::Int(-2)
    );
    assert_eq!(
        modulo(&Value::from(-7), &Value::from(-3)).unwrap(),
        Value::Int(-1)
    );
    assert_eq!(
        modulo(&Value::from(1), &Value::from(0)).unwrap_err().kind(),
        &ErrorKind::ZeroDivision
    );

    // Addition and repetition.
    assert_eq!(
        add(&Value::from("ab"), &Value::from("cd"), &limits).unwrap(),
        Value::from("abcd")
    );
    assert_eq!(
        mul(&Value::from("ab"), &Value::from(3), &limits).unwrap(),
        Value::from("ababab")
    );
    assert_eq!(
        mul(&Value::from(3), &Value::from("ab"), &limits).unwrap(),
        Value::from("ababab")
    );
    assert_eq!(
        mul(&Value::from("ab"), &Value::from(-2), &limits).unwrap(),
        Value::from("")
    );
    assert_eq!(
        mul(&Value::list(vec![Value::from(1)]), &Value::from(3), &limits).unwrap(),
        Value::list(vec![Value::from(1), Value::from(1), Value::from(1)])
    );
    assert_eq!(
        mul(
            &Value::tuple(vec![Value::from(1)]),
            &Value::from(2),
            &limits
        )
        .unwrap(),
        Value::tuple(vec![Value::from(1), Value::from(1)])
    );
}

#[test]
fn exponentiation_and_repetition_respect_safety_limits() {
    assert_eq!(
        pow(&Value::from(2), &Value::from(10)).unwrap(),
        Value::Int(1024)
    );
    assert_eq!(
        pow(&Value::from(2), &Value::from(-1)).unwrap(),
        Value::Float(0.5)
    );
    assert_eq!(
        pow(&Value::from(1), &Value::from(1_000_000)).unwrap(),
        Value::Int(1)
    );
    assert_eq!(
        pow(&Value::from(-1), &Value::from(1_000_001)).unwrap(),
        Value::Int(-1)
    );
    assert_eq!(
        pow(&Value::from(0), &Value::from(-1)).unwrap_err().kind(),
        &ErrorKind::ZeroDivision
    );
    assert_eq!(
        pow(&Value::from(10), &Value::from(1_000_000))
            .unwrap_err()
            .kind(),
        &ErrorKind::LimitExceeded
    );

    let tight = Limits {
        max_repeated_bytes: 16,
        ..Limits::default()
    };
    assert_eq!(
        mul(&Value::from("abcd"), &Value::from(5), &tight)
            .unwrap_err()
            .kind(),
        &ErrorKind::LimitExceeded
    );
}

#[test]
fn comparisons_handle_nan_precision_and_lexicographic_sequences() {
    let limits = Limits::default();
    let nan = Value::Float(f64::NAN);
    assert!(!cmp_eq(&nan, &nan, &limits).unwrap());
    assert!(cmp_ne(&nan, &nan, &limits).unwrap());
    assert!(!cmp_lt(&Value::from(1), &nan, &limits).unwrap());
    assert!(!cmp_le(&Value::from(1), &nan, &limits).unwrap());
    assert!(!cmp_gt(&Value::from(1), &nan, &limits).unwrap());
    assert!(!cmp_ge(&Value::from(1), &nan, &limits).unwrap());

    // Exact i128 vs f64 ordering at 2^53 + 1.
    let big = 1_i128 << 53;
    assert!(cmp_gt(&Value::Int(big + 1), &Value::Float(big as f64), &limits).unwrap());
    assert!(cmp_lt(&Value::Float(big as f64), &Value::Int(big + 1), &limits).unwrap());

    // Lexicographic list and tuple ordering.
    let a = Value::list(vec![Value::from(1), Value::from(2)]);
    let b = Value::list(vec![Value::from(1), Value::from(3)]);
    let c = Value::list(vec![Value::from(1), Value::from(2), Value::from(0)]);
    assert!(cmp_lt(&a, &b, &limits).unwrap());
    assert!(cmp_lt(&a, &c, &limits).unwrap());
    assert_eq!(
        cmp_lt(&a, &Value::tuple(vec![Value::from(1)]), &limits)
            .unwrap_err()
            .kind(),
        &ErrorKind::Type
    );
}

#[test]
fn membership_indexing_and_slicing_follow_python_semantics() {
    let limits = Limits::default();
    assert!(contains(&Value::from("bc"), &Value::from("abcd"), &limits).unwrap());
    assert!(!contains(&Value::from("xz"), &Value::from("abcd"), &limits).unwrap());
    assert!(
        contains(
            &Value::from(4),
            &Value::Range(Range::new(0, 10, 2).unwrap()),
            &limits
        )
        .unwrap()
    );
    assert!(
        !contains(
            &Value::from(5),
            &Value::Range(Range::new(0, 10, 2).unwrap()),
            &limits
        )
        .unwrap()
    );

    let mut map = Map::new();
    map.insert_str("k", Value::from(1));
    let dict = Value::map(map);
    assert!(contains(&Value::from("k"), &dict, &limits).unwrap());
    assert!(!contains(&Value::from("z"), &dict, &limits).unwrap());

    // Negative indexing.
    let list = Value::list(vec![Value::from(10), Value::from(20), Value::from(30)]);
    assert_eq!(get_item(&list, &Value::from(-1)).unwrap(), Value::Int(30));
    assert_eq!(get_item(&list, &Value::from(-3)).unwrap(), Value::Int(10));
    assert_eq!(get_item(&list, &Value::from(99)).unwrap(), Value::Undefined);
    assert_eq!(
        get_item(&Value::from("héllo"), &Value::from(-4)).unwrap(),
        Value::from("é")
    );

    // Step slicing (positive and negative steps).
    assert_eq!(
        slice_value(&Value::from("abcdef"), None, None, Some(&Value::from(-1))).unwrap(),
        Value::from("fedcba")
    );
    assert_eq!(
        slice_value(&list, Some(&Value::from(2)), None, Some(&Value::from(-1))).unwrap(),
        Value::list(vec![Value::from(30), Value::from(20), Value::from(10)])
    );
    assert_eq!(
        slice_value(
            &Value::tuple(vec![
                Value::from(0),
                Value::from(1),
                Value::from(2),
                Value::from(3)
            ]),
            Some(&Value::from(1)),
            None,
            Some(&Value::from(2))
        )
        .unwrap(),
        Value::tuple(vec![Value::from(1), Value::from(3)])
    );
    assert_eq!(
        slice_value(&list, None, None, Some(&Value::from(0)))
            .unwrap_err()
            .kind(),
        &ErrorKind::InvalidOperation
    );
}
