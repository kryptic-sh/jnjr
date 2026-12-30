use crate::compiler::compile_source;
use crate::error::ErrorKind;
use crate::lexer::WhitespaceConfig;
use crate::limits::Limits;
use crate::map::Map;
use crate::value::Value;
use crate::vm::{
    DefaultHost,
    render,
};

fn eval(template: &str) -> String {
    eval_ctx(template, &Map::new()).unwrap()
}

fn eval_ctx(template: &str, ctx: &Map) -> Result<String, crate::error::Error> {
    let compiled = compile_source(template, WhitespaceConfig::default(), &Limits::default())?;
    render(&compiled, ctx, &Limits::default(), &DefaultHost)
}

#[test]
fn type_and_value_tests_match_jinja2_semantics() {
    assert_eq!(
        eval("{{ x is undefined }},{{ x is defined }}"),
        "True,False"
    );
    assert_eq!(eval("{{ none is none }},{{ 0 is none }}"), "True,False");
    assert_eq!(
        eval("{{ true is boolean }},{{ 1 is boolean }},{{ true is true }},{{ false is false }}"),
        "True,False,True,True"
    );
    // In Jinja2 3.1.6, bool is NOT integer, but IS number.
    assert_eq!(
        eval(
            "{{ 1 is integer }},{{ true is integer }},{{ 1.5 is float }},{{ true is number }},{{ 1 is number }},{{ 1.5 is number }}"
        ),
        "True,False,True,True,True,True"
    );
    assert_eq!(eval("{{ 'a' is string }},{{ 1 is string }}"), "True,False");
    assert_eq!(
        eval("{{ {} is mapping }},{{ [] is mapping }}"),
        "True,False"
    );
    // Jinja2 3.1.6 `test_sequence` checks `__getitem__` and `__iter__`:
    // List, Tuple, Str, Bytes, Range, Map, Undefined -> true; Int, Iterator -> false.
    let mut ctx = Map::new();
    ctx.insert_str("b", Value::from(b"hi".as_slice()));
    assert_eq!(
        eval_ctx(
            "{{ [] is sequence }},{{ (1,) is sequence }},{{ 'a' is sequence }},{{ b is sequence }},{{ range(3) is sequence }},{{ {} is sequence }},{{ 1 is sequence }},{{ missing is sequence }},{{ ([1] | reverse) is sequence }}",
            &ctx
        )
        .unwrap(),
        "True,True,True,True,True,True,False,True,False"
    );
    assert_eq!(
        eval(
            "{{ [] is iterable }},{{ {} is iterable }},{{ range(3) is iterable }},{{ ([1] | reverse) is iterable }},{{ missing is iterable }},{{ 1 is iterable }}"
        ),
        "True,True,True,True,True,False"
    );
    assert_eq!(
        eval("{{ range is callable }},{{ 'a'.upper is callable }},{{ 1 is callable }}"),
        "True,True,False"
    );
    assert_eq!(
        eval("{{ ('<b>' | safe) is escaped }},{{ '<b>' is escaped }}"),
        "True,False"
    );
}

#[test]
fn numeric_comparison_string_identity_and_registry_tests_work() {
    assert_eq!(
        eval("{{ 4 is even }},{{ 3 is even }},{{ 3 is odd }},{{ 4 is odd }}"),
        "True,False,True,False"
    );
    assert_eq!(
        eval("{{ 9 is divisibleby 3 }},{{ 10 is divisibleby 3 }}"),
        "True,False"
    );
    let err = eval_ctx("{{ 1 is divisibleby 0 }}", &Map::new()).unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::ZeroDivision);

    assert_eq!(
        eval(
            "{{ 2 is eq 2 }},{{ 2 is equalto 2 }},{{ 2 is ne 3 }},{{ 2 is lt 3 }},{{ 2 is le 2 }},{{ 3 is gt 2 }},{{ 3 is ge 3 }}"
        ),
        "True,True,True,True,True,True,True"
    );
    assert_eq!(
        eval("{{ 2 is in [1, 2, 3] }},{{ 4 is in [1, 2, 3] }}"),
        "True,False"
    );
    assert_eq!(
        eval("{{ 'abc' is lower }},{{ 'Abc' is lower }},{{ '123' is lower }}"),
        "True,False,False"
    );
    assert_eq!(
        eval("{{ 'ABC' is upper }},{{ 'Abc' is upper }},{{ '123' is upper }}"),
        "True,False,False"
    );
    assert_eq!(
        eval(
            "{% set a = [1] %}{% set b = a %}{% set c = [1] %}{{ a is sameas b }},{{ a is sameas c }},{{ true is sameas 1 }},{{ none is sameas none }}"
        ),
        "True,False,False,True"
    );
    assert_eq!(
        eval(
            "{{ 'upper' is filter }},{{ 'nonexistent' is filter }},{{ 'defined' is test }},{{ 'nonexistent' is test }}"
        ),
        "True,False,True,False"
    );
}
