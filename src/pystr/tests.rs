use super::*;
use crate::map::Map;
use crate::value::{
    Namespace,
    Range,
    SharedIter,
    SharedList,
    SharedMap,
};

#[test]
fn py_space_matches_python_isspace() {
    let python: Vec<u32> = vec![
        0x9, 0xa, 0xb, 0xc, 0xd, 0x1c, 0x1d, 0x1e, 0x1f, 0x20, 0x85, 0xa0, 0x1680, 0x2000, 0x2001,
        0x2002, 0x2003, 0x2004, 0x2005, 0x2006, 0x2007, 0x2008, 0x2009, 0x200a, 0x2028, 0x2029,
        0x202f, 0x205f, 0x3000,
    ];
    let ours: Vec<u32> = (0..=0x10_FFFF)
        .filter_map(char::from_u32)
        .filter(|&c| is_py_space(c))
        .map(u32::from)
        .collect();
    assert_eq!(ours, python);
}

#[test]
fn float_repr_matches_python_across_thresholds_and_ties() {
    let cases: &[(f64, &str)] = &[
        (0.0, "0.0"),
        (-0.0, "-0.0"),
        (1.0, "1.0"),
        (2.0, "2.0"),
        (2.5, "2.5"),
        (0.1 + 0.2, "0.30000000000000004"),
        (1e-4, "0.0001"),
        (9.999999999999999e-05, "9.999999999999999e-05"),
        (1e-5, "1e-05"),
        (1.5e-7, "1.5e-07"),
        (1e15, "1000000000000000.0"),
        (9999999999999998.0, "9999999999999998.0"),
        (1e16, "1e+16"),
        (1e22, "1e+22"),
        (1e23, "1e+23"),
        (1e100, "1e+100"),
        (-1.5e-7, "-1.5e-07"),
        (5e-324, "5e-324"),
        (f64::MIN_POSITIVE, "2.2250738585072014e-308"),
        (1.7976931348623157e308, "1.7976931348623157e+308"),
        (1.0 / 3.0, "0.3333333333333333"),
        // Even-tie cases where two shortest digit strings are equidistant.
        (1125899906842624.0 + 0.25, "1125899906842624.2"),
        (1324350514534.0 + 0.90625, "1324350514534.9062"),
        (73637923426838.0 + 0.625, "73637923426838.62"),
        (-(1125899906842624.0 + 0.25), "-1125899906842624.2"),
        // Powers of 2 (asymmetric lower/upper intervals).
        (1024.0, "1024.0"),
        (2.0_f64.powi(-14), "6.103515625e-05"),
        (f64::NAN, "nan"),
        (f64::INFINITY, "inf"),
        (f64::NEG_INFINITY, "-inf"),
    ];
    for &(x, want) in cases {
        assert_eq!(float_repr(x), want, "{x:?}");
    }
}

#[test]
fn py_str_and_repr_cover_strings_escapes_and_containers() {
    assert_eq!(py_str(&Value::Undefined).unwrap(), "");
    assert_eq!(py_repr(&Value::Undefined).unwrap(), "Undefined");
    assert_eq!(py_str(&Value::None).unwrap(), "None");
    assert_eq!(py_str(&Value::from(true)).unwrap(), "True");
    assert_eq!(py_str(&Value::from(false)).unwrap(), "False");
    assert_eq!(py_str(&Value::from("hello")).unwrap(), "hello");
    assert_eq!(py_repr(&Value::from("hello")).unwrap(), "'hello'");
    assert_eq!(py_repr(&Value::from("it's")).unwrap(), "\"it's\"");
    assert_eq!(py_repr(&Value::from("a'b\"c")).unwrap(), "'a\\'b\"c'");
    assert_eq!(
        py_repr(&Value::from("a\nb\rc\td\\e\x00\u{200b}")).unwrap(),
        "'a\\nb\\rc\\td\\\\e\\x00\\u200b'"
    );
    assert_eq!(
        py_repr(&Value::from(b"abc\x00\xff\n".as_slice())).unwrap(),
        "b'abc\\x00\\xff\\n'"
    );

    assert_eq!(py_repr(&Value::tuple(Vec::new())).unwrap(), "()");
    assert_eq!(
        py_repr(&Value::tuple(vec![Value::from(1)])).unwrap(),
        "(1,)"
    );
    assert_eq!(
        py_repr(&Value::tuple(vec![Value::from(1), Value::from("a")])).unwrap(),
        "(1, 'a')"
    );
    assert_eq!(
        py_str(&Value::list(vec![Value::from(1.0), Value::from(true)])).unwrap(),
        "[1.0, True]"
    );

    let mut map = Map::new();
    map.insert_str("a", Value::from(1));
    map.insert_str("b", Value::from("x"));
    assert_eq!(
        py_str(&Value::map(map.clone())).unwrap(),
        "{'a': 1, 'b': 'x'}"
    );

    let ns = Namespace::from_map(map);
    assert_eq!(
        py_repr(&Value::Namespace(ns)).unwrap(),
        "<Namespace {'a': 1, 'b': 'x'}>"
    );
    assert_eq!(
        py_repr(&Value::Range(Range::new(0, 5, 1).unwrap())).unwrap(),
        "range(0, 5)"
    );
    assert_eq!(
        py_repr(&Value::Range(Range::new(1, 5, 2).unwrap())).unwrap(),
        "range(1, 5, 2)"
    );
    assert_eq!(
        py_repr(&Value::Iterator(SharedIter::from_vec(Vec::new()))).unwrap(),
        "<iterator object>"
    );
    assert_eq!(
        py_repr(&Value::Callable(Callable::native("foo", |_, _| Ok(
            Value::None
        ))))
        .unwrap(),
        "<function foo>"
    );
}

#[test]
fn repr_handles_cycles_and_enforces_nesting_depth() {
    let list = SharedList::new(Vec::new());
    list.lock().push(Value::List(list.clone()));
    assert_eq!(py_repr(&Value::List(list)).unwrap(), "[[...]]");

    let map = SharedMap::new(Map::new());
    map.lock()
        .insert(Value::from("self"), Value::Map(map.clone()))
        .unwrap();
    assert_eq!(py_repr(&Value::Map(map)).unwrap(), "{'self': {...}}");

    let ns_cycle = Namespace::new();
    ns_cycle.set("self", Value::Namespace(ns_cycle.clone()));
    assert_eq!(
        py_repr(&Value::Namespace(ns_cycle)).unwrap(),
        "<Namespace {'self': <Namespace {...}>}>"
    );

    let mut nested = Value::from(1);
    for _ in 0..5 {
        nested = Value::list(vec![nested]);
    }
    assert!(py_repr_with_limit(&nested, 5).is_ok());
    assert_eq!(
        py_repr_with_limit(&nested, 4).unwrap_err().kind(),
        &ErrorKind::MaxDepthExceeded
    );
}
