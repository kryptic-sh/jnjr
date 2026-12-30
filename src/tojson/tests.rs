use crate::compiler::compile_source;
use crate::error::ErrorKind;
use crate::lexer::WhitespaceConfig;
use crate::limits::Limits;
use crate::map::Map;
use crate::value::{
    SharedList,
    Value,
};
use crate::vm::{
    DefaultHost,
    render,
};

fn eval(src: &str) -> String {
    eval_with(src, &Map::new(), &Limits::default()).expect("template should render")
}

fn eval_with(src: &str, ctx: &Map, limits: &Limits) -> Result<String, crate::error::Error> {
    let compiled = compile_source(src, WhitespaceConfig::default(), limits)?;
    render(&compiled, ctx, limits, &DefaultHost)
}

#[test]
fn tojson_preserves_insertion_order_and_python_separators() {
    assert_eq!(
        eval("{{ {'b': 1, 'a': [1, 2], 'c': {}, 'd': []} | tojson }}"),
        r#"{"b": 1, "a": [1, 2], "c": {}, "d": []}"#
    );
    assert_eq!(
        eval("{{ {'b': 1, 'a': [1, 2], 'c': {}, 'd': []} | tojson(indent=2) }}"),
        "{\n  \"b\": 1,\n  \"a\": [\n    1,\n    2\n  ],\n  \"c\": {},\n  \"d\": []\n}"
    );
    assert_eq!(
        eval("{{ {'b': 1, 'a': [1, 2]} | tojson(indent=0) }}"),
        "{\n\"b\": 1,\n\"a\": [\n1,\n2\n]\n}"
    );
    assert_eq!(
        eval("{{ {'b': 1, 'a': [1, 2]} | tojson(indent='\\t') }}"),
        "{\n\t\"b\": 1,\n\t\"a\": [\n\t\t1,\n\t\t2\n\t]\n}"
    );
    assert_eq!(
        eval("{{ {'b': 1, 'a': [1, 2]} | tojson(separators=(',', ':')) }}"),
        r#"{"b":1,"a":[1,2]}"#
    );
    assert_eq!(
        eval("{{ {'b': 1, 'a': 2} | tojson(sort_keys=true) }}"),
        r#"{"a": 2, "b": 1}"#
    );
}

#[test]
fn tojson_leaves_html_unescaped_and_supports_ensure_ascii() {
    let mut ctx = Map::new();
    ctx.insert_str(
        "s",
        Value::str("é😀<>&'\"\\/\u{1}\u{1f}\u{7f}\u{8}\u{c}\n\r\t"),
    );

    let plain = "\"é😀<>&'\\\"\\\\/\\u0001\\u001f\u{7f}\\b\\f\\n\\r\\t\"";
    let ascii = "\"\\u00e9\\ud83d\\ude00<>&'\\\"\\\\/\\u0001\\u001f\u{7f}\\b\\f\\n\\r\\t\"";

    assert_eq!(
        eval_with("{{ s | tojson }}", &ctx, &Limits::default()).unwrap(),
        plain
    );
    assert_eq!(
        eval_with(
            "{{ s | tojson(ensure_ascii=true) }}",
            &ctx,
            &Limits::default()
        )
        .unwrap(),
        ascii
    );
    assert_eq!(
        eval_with("{{ tojson(s, true) }}", &ctx, &Limits::default()).unwrap(),
        ascii
    );
}

#[test]
fn tojson_formats_floats_and_non_string_keys_like_python() {
    let mut ctx = Map::new();
    ctx.insert_str(
        "nums",
        Value::list(vec![
            Value::Float(1.0),
            Value::Float(-0.0),
            Value::Float(1e16),
            Value::Float(f64::NAN),
            Value::Float(f64::INFINITY),
            Value::Float(f64::NEG_INFINITY),
        ]),
    );
    assert_eq!(
        eval_with("{{ nums | tojson }}", &ctx, &Limits::default()).unwrap(),
        "[1.0, -0.0, 1e+16, NaN, Infinity, -Infinity]"
    );

    assert_eq!(
        eval("{{ {1: 'a', false: 'b', none: 'c'} | tojson }}"),
        r#"{"1": "a", "false": "b", "null": "c"}"#
    );
}

#[test]
fn tojson_filter_rejects_undefined_while_global_emits_null() {
    let err = eval_with("{{ missing | tojson }}", &Map::new(), &Limits::default()).unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::Undefined);

    assert_eq!(eval("{{ tojson(missing) }}"), "null");
    assert_eq!(eval("{{ tojson({'b': 1}) }}"), r#"{"b": 1}"#);
    assert_eq!(eval("{{ [1, missing] | tojson }}"), "[1, null]");
    assert_eq!(eval("{{ ({'a': 1} | tojson) is escaped }}"), "True");
}

#[test]
fn tojson_guards_against_cycles_deep_nesting_and_large_indents() {
    // Cyclic list
    let list = SharedList::new(Vec::new());
    list.lock().push(Value::List(list.clone()));
    let mut ctx = Map::new();
    ctx.insert_str("cyc", Value::List(list));
    let err = eval_with("{{ cyc | tojson }}", &ctx, &Limits::default()).unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::InvalidOperation);

    // Nesting limit
    let limits = Limits {
        max_nesting_depth: 2,
        max_width: 4,
        ..Limits::default()
    };
    let err = eval_with("{{ [[[1]]] | tojson }}", &Map::new(), &limits).unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::MaxDepthExceeded);

    // Indent limit
    let err = eval_with("{{ {'a': 1} | tojson(indent=5) }}", &Map::new(), &limits).unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::LimitExceeded);
}
