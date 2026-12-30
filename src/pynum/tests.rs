use super::*;

#[test]
fn int_filter_parses_bases_underscores_floats_and_defaults() {
    let empty = Map::new();

    assert_eq!(
        filter_int(Value::str("  42  "), &[], &empty).unwrap(),
        Value::Int(42)
    );
    assert_eq!(
        filter_int(Value::str("\u{1c}1_000\u{1f}"), &[], &empty).unwrap(),
        Value::Int(1000)
    );
    assert_eq!(
        filter_int(Value::str("0x10"), &[Value::Int(0), Value::Int(0)], &empty).unwrap(),
        Value::Int(16)
    );
    assert_eq!(
        filter_int(Value::str("0x_ff"), &[Value::Int(0), Value::Int(0)], &empty).unwrap(),
        Value::Int(255)
    );
    assert_eq!(
        filter_int(
            Value::str("-0b1010"),
            &[Value::Int(0), Value::Int(0)],
            &empty
        )
        .unwrap(),
        Value::Int(-10)
    );
    assert_eq!(
        filter_int(Value::str("0o77"), &[Value::Int(0), Value::Int(0)], &empty).unwrap(),
        Value::Int(63)
    );
    // Leading zeros with base=0 fail int(), fall back to float("010") -> 10.
    assert_eq!(
        filter_int(Value::str("010"), &[Value::Int(99), Value::Int(0)], &empty).unwrap(),
        Value::Int(10)
    );
    // Float string truncates toward zero.
    assert_eq!(
        filter_int(Value::str("3.9"), &[], &empty).unwrap(),
        Value::Int(3)
    );
    assert_eq!(
        filter_int(Value::Float(-3.9), &[], &empty).unwrap(),
        Value::Int(-3)
    );
    assert_eq!(
        filter_int(Value::Bool(true), &[], &empty).unwrap(),
        Value::Int(1)
    );
    assert_eq!(
        filter_int(Value::str("bad"), &[Value::Int(99)], &empty).unwrap(),
        Value::Int(99)
    );
    assert_eq!(
        filter_int(Value::Undefined, &[Value::Int(7)], &empty).unwrap(),
        Value::Int(7)
    );
    // Reject invalid underscore placements.
    assert_eq!(parse_py_int("_10", 10), None);
    assert_eq!(parse_py_int("10_", 10), None);
    assert_eq!(parse_py_int("1__0", 10), None);
}

#[test]
fn float_filter_parses_specials_underscores_and_defaults() {
    let empty = Map::new();

    assert_eq!(
        filter_float(Value::str(" 1_000.5 "), &[], &empty).unwrap(),
        Value::Float(1000.5)
    );
    assert_eq!(
        filter_float(Value::str("inf"), &[], &empty).unwrap(),
        Value::Float(f64::INFINITY)
    );
    assert_eq!(
        filter_float(Value::str("-Infinity"), &[], &empty).unwrap(),
        Value::Float(f64::NEG_INFINITY)
    );
    let nan = filter_float(Value::str("NaN"), &[], &empty).unwrap();
    assert!(nan.as_float().unwrap().is_nan());
    assert_eq!(
        filter_float(Value::str("bad"), &[Value::Float(1.5)], &empty).unwrap(),
        Value::Float(1.5)
    );
    assert_eq!(parse_py_float("1_.5"), None);
    assert_eq!(parse_py_float("1._5"), None);
}

#[test]
fn round_filter_matches_python_half_to_even_and_directed_modes() {
    let empty = Map::new();

    assert_eq!(
        filter_round(Value::Float(2.5), &[], &empty).unwrap(),
        Value::Float(2.0)
    );
    assert_eq!(
        filter_round(Value::Float(3.5), &[], &empty).unwrap(),
        Value::Float(4.0)
    );
    assert_eq!(
        filter_round(Value::Float(-2.5), &[], &empty).unwrap(),
        Value::Float(-2.0)
    );
    assert_eq!(
        filter_round(Value::Float(-3.5), &[], &empty).unwrap(),
        Value::Float(-4.0)
    );
    assert_eq!(
        filter_round(Value::Float(1.25), &[Value::Int(1)], &empty).unwrap(),
        Value::Float(1.2)
    );
    assert_eq!(
        filter_round(Value::Float(1.35), &[Value::Int(1)], &empty).unwrap(),
        Value::Float(1.4)
    );
    // Exact IEEE-754 decimal rounding without binary double-rounding.
    assert_eq!(
        filter_round(Value::Float(2.675), &[Value::Int(2)], &empty).unwrap(),
        Value::Float(2.67)
    );
    assert_eq!(
        filter_round(Value::Float(1.015), &[Value::Int(2)], &empty).unwrap(),
        Value::Float(1.01)
    );
    assert_eq!(
        filter_round(Value::Float(125.0), &[Value::Int(-1)], &empty).unwrap(),
        Value::Float(120.0)
    );
    assert_eq!(
        filter_round(Value::Float(135.0), &[Value::Int(-1)], &empty).unwrap(),
        Value::Float(140.0)
    );
    assert_eq!(
        filter_round(Value::Float(125.0001), &[Value::Int(-1)], &empty).unwrap(),
        Value::Float(130.0)
    );
    assert_eq!(
        filter_round(Value::Int(i128::MAX), &[Value::Int(-1)], &empty)
            .unwrap_err()
            .kind(),
        &ErrorKind::InvalidOperation
    );
    assert_eq!(
        filter_round(
            Value::Float(2.1),
            &[Value::Int(0), Value::str("ceil")],
            &empty
        )
        .unwrap(),
        Value::Float(3.0)
    );
    assert_eq!(
        filter_round(
            Value::Float(2.9),
            &[Value::Int(0), Value::str("floor")],
            &empty
        )
        .unwrap(),
        Value::Float(2.0)
    );
    assert_eq!(
        filter_round(Value::Int(5), &[Value::Int(0)], &empty).unwrap(),
        Value::Int(5)
    );
    assert_eq!(
        filter_round(Value::Int(125), &[Value::Int(-1)], &empty).unwrap(),
        Value::Int(120)
    );
    assert_eq!(
        filter_round(Value::Int(135), &[Value::Int(-1)], &empty).unwrap(),
        Value::Int(140)
    );
    let err = filter_round(
        Value::Float(1.0),
        &[Value::Int(0), Value::str("bogus")],
        &empty,
    )
    .unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::InvalidOperation);
}

#[test]
fn abs_filter_handles_ints_bools_and_floats() {
    let empty = Map::new();
    assert_eq!(
        filter_abs(Value::Int(-42), &[], &empty).unwrap(),
        Value::Int(42)
    );
    assert_eq!(
        filter_abs(Value::Bool(true), &[], &empty).unwrap(),
        Value::Int(1)
    );
    assert_eq!(
        filter_abs(Value::Float(-3.5), &[], &empty).unwrap(),
        Value::Float(3.5)
    );
    assert_eq!(
        filter_abs(Value::str("x"), &[], &empty).unwrap_err().kind(),
        &ErrorKind::Type
    );
}
