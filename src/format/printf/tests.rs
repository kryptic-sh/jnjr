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
fn printf_operator_and_format_filter_positional_conversions_work() {
    assert_eq!(eval("{{ '%s %d' % ('age', 30) }}"), "age 30");
    assert_eq!(eval("{{ '%s %d' | format('age', 30) }}"), "age 30");
    assert_eq!(eval("{{ '%s' | format((1, 2)) }}"), "(1, 2)");
    assert_eq!(eval("{{ '100%% %s' % 'done' }}"), "100% done");
    assert_eq!(eval("{{ '%r' % 'hi' }}"), "'hi'");
    assert_eq!(eval("{{ '%a' % 'héllo 😀' }}"), "'h\\xe9llo \\U0001f600'");
    assert_eq!(eval("{{ '%c %c' % (65, 'Z') }}"), "A Z");
    assert_eq!(eval("{{ '%d %i %u' % (3.9, -2, -5) }}"), "3 -2 -5");
}

#[test]
fn printf_flags_widths_precisions_and_star_args_match_python() {
    assert_eq!(eval("{{ '%05d' % -42 }}"), "-0042");
    assert_eq!(
        eval("{{ '% 5d|%+5d|%-5d' % (42, 42, 42) }}"),
        "   42|  +42|42   "
    );
    assert_eq!(eval("{{ '%.3d|%.3d|%.0d' % (5, -5, 0) }}"), "005|-005|0");
    assert_eq!(eval("{{ '%5.3d|%05.3d' % (5, 5) }}"), "  005|00005");
    assert_eq!(
        eval("{{ '%#o|%#x|%#X|%#05x' % (0, 0, 16, 1) }}"),
        "0o0|0x0|0X10|0x001"
    );
    assert_eq!(eval("{{ '%*.*f' % (8, 2, 3.14159) }}"), "    3.14");
    assert_eq!(eval("{{ '%*d' % (-5, 42) }}"), "42   ");
    assert_eq!(eval("{{ '%.*s|%.*f' % (-2, 'hello', -2, 3.14159) }}"), "|3");
    assert_eq!(eval("{{ '%.s|%.f' % ('hello', 3.14159) }}"), "|3");
    assert_eq!(
        eval("{{ '%g|%#g|%.3g' % (123456.0, 1.0, 0.00001) }}"),
        "123456|1.00000|1e-05"
    );
    assert_eq!(
        eval("{{ '%e|%E' % (1.5, 1.5) }}"),
        "1.500000e+00|1.500000E+00"
    );
}

#[test]
fn printf_mapping_conversions_and_format_filter_kwargs_work() {
    assert_eq!(
        eval("{{ '%(name)s=%(val)04d' % {'name': 'x', 'val': 7, 'extra': 99} }}"),
        "x=0007"
    );
    assert_eq!(
        eval("{{ '%(name)s=%(val)d' | format(name='x', val=7) }}"),
        "x=7"
    );
    assert_eq!(eval("{{ '%s' | format(a=1) }}"), "{'a': 1}");
    assert_eq!(eval("{{ 'hello' % {'a': 1} }}"), "hello");
}

#[test]
fn printf_non_finite_floats_match_python() {
    let mut ctx = Map::new();
    ctx.insert_str("inf", Value::Float(f64::INFINITY));
    ctx.insert_str("nan", Value::Float(f64::NAN));
    assert_eq!(
        eval_with(
            "{{ '%f|%F|%f|%F|%08f' % (inf, inf, nan, nan, inf) }}",
            &ctx,
            &Limits::default()
        )
        .unwrap(),
        "inf|INF|nan|NAN|00000inf"
    );
}

#[test]
fn printf_rejects_mismatched_counts_and_mixed_positional_mapping() {
    for tmpl in [
        "{{ '%s %s' % ('only_one',) }}",
        "{{ '%s' % (1, 2) }}",
        "{{ 'hello' % 1 }}",
        "{{ '%(a)s %s' % {'a': 1} }}",
        "{{ '%s %(a)s' % {'a': 1} }}",
        "{{ '%(a)s' % 1 }}",
        "{{ '%(missing)s' % {'a': 1} }}",
        "{{ '%s' | format(1, a=2) }}",
        "{{ '%q' % 1 }}",
        "{{ '%' % 1 }}",
        "{{ '%5%' % () }}",
        "{{ '%-%' % () }}",
        "{{ '%.2%' % () }}",
        "{{ '%l%' % () }}",
    ] {
        assert!(
            eval_with(tmpl, &Map::new(), &Limits::default()).is_err(),
            "expected error for {tmpl}"
        );
    }
}

#[test]
fn printf_enforces_width_precision_and_output_limits() {
    let limits = Limits {
        max_width: 12,
        max_format_precision: 6,
        max_repeated_bytes: 20,
        ..Limits::default()
    };

    let err = eval_with("{{ '%13s' % 'a' }}", &Map::new(), &limits).unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::LimitExceeded);

    let err = eval_with("{{ '%*s' % (13, 'a') }}", &Map::new(), &limits).unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::LimitExceeded);

    let err = eval_with("{{ '%.7f' % 1.0 }}", &Map::new(), &limits).unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::LimitExceeded);

    let err = eval_with("{{ '%12s%12s' % ('a', 'b') }}", &Map::new(), &limits).unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::LimitExceeded);
}
