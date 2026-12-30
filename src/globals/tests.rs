use crate::compiler::compile_source;
use crate::error::ErrorKind;
use crate::lexer::WhitespaceConfig;
use crate::limits::Limits;
use crate::map::Map;
use crate::vm::{
    DefaultHost,
    render,
};

fn eval(template: &str) -> String {
    eval_res(template).unwrap()
}

fn eval_res(template: &str) -> Result<String, crate::error::Error> {
    let compiled = compile_source(template, WhitespaceConfig::default(), &Limits::default())?;
    render(&compiled, &Map::new(), &Limits::default(), &DefaultHost)
}

#[test]
fn range_global_constructs_lazy_ranges_and_rejects_zero_step() {
    assert_eq!(eval("{{ range(4) | list }}"), "[0, 1, 2, 3]");
    assert_eq!(eval("{{ range(1, 5) | list }}"), "[1, 2, 3, 4]");
    assert_eq!(eval("{{ range(5, 0, -2) | list }}"), "[5, 3, 1]");
    assert_eq!(eval("{{ range(3) is sequence }}"), "True");
    let err = eval_res("{{ range(0, 5, 0) }}").unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::InvalidOperation);
}

#[test]
fn namespace_and_dict_globals_work() {
    assert_eq!(
        eval(
            "{% set ns = namespace(x=1) %}{% for i in range(3) %}{% set ns.x = ns.x + i %}{% endfor %}{{ ns.x }}"
        ),
        "4"
    );
    assert_eq!(
        eval("{% set ns = namespace({'a': 1}, b=2) %}{{ ns.a }}-{{ ns.b }}"),
        "1-2"
    );
    assert_eq!(eval("{{ dict(a=1, b=2) }}"), "{'a': 1, 'b': 2}");
    assert_eq!(eval("{{ dict([('x', 10)], y=20) }}"), "{'x': 10, 'y': 20}");
}

#[test]
fn cycler_and_joiner_globals_maintain_state() {
    assert_eq!(
        eval(
            "{% set c = cycler('odd', 'even') %}{{ c.current }}-{{ c.next() }}-{{ c.current }}-{{ c.next() }}-{{ c.current }}{% set _ = c.reset() %}-{{ c.current }}"
        ),
        "odd-odd-even-even-odd-odd"
    );
    let err = eval_res("{{ cycler() }}").unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::InvalidOperation);

    assert_eq!(
        eval(
            "{% set comma = joiner(', ') %}{% for x in [1, 2, 3] %}{{ comma() }}{{ x }}{% endfor %}"
        ),
        "1, 2, 3"
    );
}

#[test]
fn lipsum_global_generates_bounded_text_and_html() {
    let html = eval("{{ lipsum(2, true, 5, 6) }}");
    assert!(html.starts_with("<p>"));
    assert!(html.ends_with("</p>"));
    assert_eq!(html.matches("<p>").count(), 2);
    assert_eq!(eval("{{ lipsum(1, true, 5, 6) is escaped }}"), "True");

    let plain = eval("{{ lipsum(2, false, 5, 6) }}");
    assert!(!plain.contains("<p>"));
    assert!(plain.contains("\n\n"));

    let err = eval_res("{{ lipsum(5000) }}").unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::LimitExceeded);
}

#[test]
fn globals_enforce_active_render_limits() {
    let tight = Limits {
        max_width: 2,
        max_repeated_bytes: 32,
        ..Limits::default()
    };
    let compiled_lipsum = compile_source(
        "{{ lipsum(3, false, 1, 2) }}",
        WhitespaceConfig::default(),
        &tight,
    )
    .unwrap();
    let err = render(&compiled_lipsum, &Map::new(), &tight, &DefaultHost).unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::LimitExceeded);

    let compiled_dict = compile_source(
        "{{ dict(a=1, b=2, c=3, d=4) }}",
        WhitespaceConfig::default(),
        &tight,
    )
    .unwrap();
    let err = render(&compiled_dict, &Map::new(), &tight, &DefaultHost).unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::LimitExceeded);
}

#[test]
fn raise_exception_global_returns_raised_error() {
    let err = eval_res("{{ raise_exception('invalid role') }}").unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::Raised("invalid role".to_owned()));
    assert_eq!(err.raised_message(), Some("invalid role"));

    let empty = eval_res("{{ raise_exception() }}").unwrap_err();
    assert_eq!(empty.kind(), &ErrorKind::Raised(String::new()));
}
