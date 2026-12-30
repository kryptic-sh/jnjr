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

fn eval(src: &str) -> String {
    eval_with(src, &Map::new(), &Limits::default()).expect("template should render")
}

fn eval_with(src: &str, ctx: &Map, limits: &Limits) -> Result<String, crate::error::Error> {
    let compiled = compile_source(src, WhitespaceConfig::default(), limits)?;
    render(&compiled, ctx, limits, &DefaultHost)
}

#[test]
fn escaped_braces_and_positional_auto_named_fields_work() {
    assert_eq!(eval("{{ '{{}} {} {}'.format(1, 'two') }}"), "{} 1 two");
    assert_eq!(eval("{{ '{1}-{0}-{1}'.format('a', 'b') }}"), "b-a-b");
    assert_eq!(eval("{{ '{k}={v}'.format(k='x', v=42) }}"), "x=42");
    assert_eq!(eval("{{ '{} {name}'.format(10, name='hi') }}"), "10 hi");
}

#[test]
fn mixing_auto_and_manual_positional_numbering_is_rejected() {
    let err = eval_with("{{ '{} {0}'.format(1) }}", &Map::new(), &Limits::default()).unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::InvalidOperation);

    let err = eval_with("{{ '{0} {}'.format(1) }}", &Map::new(), &Limits::default()).unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::InvalidOperation);

    let err = eval_with(
        "{{ '{:{0}}'.format(1, 5) }}",
        &Map::new(),
        &Limits::default(),
    )
    .unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::InvalidOperation);
}

#[test]
fn conversions_s_r_a_match_python() {
    assert_eq!(eval("{{ '{!s}'.format('hi') }}"), "hi");
    assert_eq!(eval("{{ '{!r}'.format('hi') }}"), "'hi'");
    assert_eq!(
        eval("{{ '{!a}'.format('héllo 😀') }}"),
        "'h\\xe9llo \\U0001f600'"
    );
    assert_eq!(eval("{{ '{!r:>6}'.format('a') }}"), "   'a'");
    let err = eval_with("{{ '{!q}'.format(1) }}", &Map::new(), &Limits::default()).unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::InvalidOperation);
}

#[test]
fn attribute_and_index_lookups_work() {
    let mut ctx = Map::new();
    let mut inner = Map::new();
    inner.insert_str("name", Value::str("alice"));
    let mut outer = Map::new();
    outer.insert_str("user", Value::map(inner));
    outer.insert_str("nums", Value::list(vec![Value::Int(10), Value::Int(20)]));
    ctx.insert_str("data", Value::map(outer));

    assert_eq!(
        eval_with(
            "{{ '{0[user][name]}:{0[nums][1]}'.format(data) }}",
            &ctx,
            &Limits::default()
        )
        .unwrap(),
        "alice:20"
    );
    assert_eq!(
        eval_with(
            "{{ '{d.user.name}'.format(d=data) }}",
            &ctx,
            &Limits::default()
        )
        .unwrap(),
        "alice"
    );

    let err = eval_with(
        "{{ '{0.missing}'.format({}) }}",
        &Map::new(),
        &Limits::default(),
    )
    .unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::Key);

    let err = eval_with(
        "{{ '{0[missing]}'.format({}) }}",
        &Map::new(),
        &Limits::default(),
    )
    .unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::Key);

    let err = eval_with(
        "{{ '{0[99]}'.format([1, 2]) }}",
        &Map::new(),
        &Limits::default(),
    )
    .unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::Index);

    let err = eval_with("{{ '{0[0]}'.format(42) }}", &Map::new(), &Limits::default()).unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::Type);
}

#[test]
fn nested_format_spec_fields_and_depth_limit_work() {
    assert_eq!(
        eval("{{ '{:{width}.{prec}f}'.format(3.14159, width=8, prec=2) }}"),
        "    3.14"
    );
    assert_eq!(eval("{{ '{:{}{}}'.format('hi', '>', 5) }}"), "   hi");

    let limits = Limits {
        max_nesting_depth: 2,
        ..Limits::default()
    };
    let err = eval_with("{{ '{:{:{}}}'.format(1, 2, 3) }}", &Map::new(), &limits).unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::MaxDepthExceeded);
}

#[test]
fn numeric_and_string_format_specs_match_python() {
    // Alignment, fill, and Python 3.10+ zero-padding with explicit alignment / strings / c
    assert_eq!(eval("{{ '{:<5}'.format('ab') }}"), "ab   ");
    assert_eq!(eval("{{ '{:>5}'.format('ab') }}"), "   ab");
    assert_eq!(eval("{{ '{:^7}'.format('ab') }}"), "  ab   ");
    assert_eq!(eval("{{ '{:*^6}'.format('ab') }}"), "**ab**");
    assert_eq!(eval("{{ '{:.3}'.format('abcdef') }}"), "abc");
    assert_eq!(
        eval("{{ '{:05s}|{:>05s}'.format('a', 'a') }}"),
        "a0000|0000a"
    );
    assert_eq!(
        eval("{{ '{:5c}|{:05c}|{:<05c}'.format(65, 65, 65) }}"),
        "    A|0000A|A0000"
    );

    // Integers, signs, alternate forms, bases, grouping, zero-pad
    assert_eq!(eval("{{ '{:=10}'.format(-42) }}"), "-       42");
    assert_eq!(eval("{{ '{:010}'.format(-42) }}"), "-000000042");
    assert_eq!(
        eval("{{ '{:<05d}|{:>05d}|{:=05d}|{:*<05d}'.format(42, 42, -42, 42) }}"),
        "42000|00042|-0042|42***"
    );
    assert_eq!(eval("{{ '{:<08.2f}'.format(1.5) }}"), "1.500000");
    assert_eq!(eval("{{ '{:+d} {: d}'.format(7, 7) }}"), "+7  7");
    assert_eq!(eval("{{ '{:,}'.format(1234567) }}"), "1,234,567");
    assert_eq!(eval("{{ '{:010,}'.format(1234) }}"), "00,001,234");
    assert_eq!(eval("{{ '{:09,}'.format(1234) }}"), "0,001,234");
    assert_eq!(eval("{{ '{:08,}'.format(1234) }}"), "0,001,234");
    assert_eq!(eval("{{ '{:#_x}'.format(3735928559) }}"), "0xdead_beef");
    assert_eq!(eval("{{ '{:#010x}'.format(26) }}"), "0x0000001a");
    assert_eq!(
        eval("{{ '{:#b} {:#o} {:#x}'.format(0, 0, 0) }}"),
        "0b0 0o0 0x0"
    );
    assert_eq!(eval("{{ '{:c}'.format(65) }}"), "A");

    // Floats, spec-only float_repr, z flag, percent, inf/nan
    assert_eq!(eval("{{ '{:>8}'.format(1.0) }}"), "     1.0");
    assert_eq!(eval("{{ '{:08}'.format(1.0) }}"), "000001.0");
    assert_eq!(eval("{{ '{:+}'.format(1.0) }}"), "+1.0");
    assert_eq!(eval("{{ '{:z.1f}'.format(-0.0) }}"), "0.0");
    assert_eq!(eval("{{ '{:z.0f}'.format(-0.04) }}"), "0");
    assert_eq!(eval("{{ '{:8.2%}'.format(0.25) }}"), "  25.00%");
    assert_eq!(eval("{{ '{:.0f} {:.0f}'.format(2.5, 3.5) }}"), "2 4");
    assert_eq!(eval("{{ '{:g} {:#g}'.format(1.0, 1.0) }}"), "1 1.00000");
    assert_eq!(
        eval("{{ '{:e} {:E}'.format(1.5, 1.5) }}"),
        "1.500000e+00 1.500000E+00"
    );
    assert_eq!(eval("{{ '{:.2}'.format(1.2345) }}"), "1.2");
    assert_eq!(eval("{{ '{:.2}'.format(100.0) }}"), "1e+02");
    assert_eq!(eval("{{ '{:.1}'.format(1.0) }}"), "1e+00");
    assert_eq!(eval("{{ '{:.0}'.format(0.0) }}"), "0e+00");
    assert_eq!(eval("{{ '{:.2}'.format(10.0) }}"), "1e+01");
    assert_eq!(eval("{{ '{:.2}'.format(12.345) }}"), "1.2e+01");
    assert_eq!(eval("{{ '{:.2}'.format(1.0) }}"), "1.0");
    assert_eq!(eval("{{ '{:.2}'.format(0.0) }}"), "0.0");
    assert_eq!(eval("{{ '{:#.2}'.format(10.0) }}"), "1.0e+01");

    // Bool formatted as int under any non-empty spec
    assert_eq!(eval("{{ '{} {:}'.format(true, true) }}"), "True True");
    assert_eq!(
        eval("{{ '{:d} {:,} {:>5} {:05}'.format(true, true, true, true) }}"),
        "1 1     1 00001"
    );
}

#[test]
fn invalid_specs_on_ints_none_and_containers_are_rejected() {
    for tmpl in [
        "{{ '{:.2d}'.format(5) }}",
        "{{ '{:.2}'.format(5) }}",
        "{{ '{:s}'.format(true) }}",
        "{{ '{:>5}'.format(none) }}",
        "{{ '{:>5}'.format([1, 2]) }}",
        "{{ '{:>5}'.format({'a': 1}) }}",
        "{{ '{:>5}'.format(missing) }}",
        "{{ '{:,x}'.format(16) }}",
        "{{ '{'.format(1) }}",
        "{{ '}'.format(1) }}",
    ] {
        assert!(
            eval_with(tmpl, &Map::new(), &Limits::default()).is_err(),
            "expected error for {tmpl}"
        );
    }
    // Empty spec on None, containers, and undefined uses str()
    assert_eq!(
        eval("{{ '{} {} {}'.format(none, [1], missing) }}"),
        "None [1] "
    );
}

#[test]
fn format_limits_reject_excessive_width_precision_and_output() {
    let limits = Limits {
        max_width: 16,
        max_format_precision: 8,
        max_repeated_bytes: 32,
        ..Limits::default()
    };

    let err = eval_with("{{ '{:>17}'.format('a') }}", &Map::new(), &limits).unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::LimitExceeded);

    let err = eval_with("{{ '{:.9f}'.format(1.0) }}", &Map::new(), &limits).unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::LimitExceeded);

    let err = eval_with(
        "{{ '{:>16}{:>16}{:>16}'.format('a', 'b', 'c') }}",
        &Map::new(),
        &limits,
    )
    .unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::LimitExceeded);
}
