use std::sync::Arc;
use std::sync::atomic::{
    AtomicUsize,
    Ordering,
};

use super::*;
use crate::compiler::compile_source;
use crate::lexer::WhitespaceConfig;
use crate::value::{
    Callable,
    Namespace,
    Range,
    Value,
};

struct TestHost;

impl Host for TestHost {
    fn get_global(&self, name: &str) -> Option<Value> {
        match name {
            "namespace" => Some(Value::Callable(Callable::native(
                "namespace",
                |_args, kw| Ok(Value::Namespace(Namespace::from_map(kw.clone()))),
            ))),
            "range" => Some(Value::Callable(Callable::native("range", |args, _kw| {
                let (start, stop, step) = match args {
                    [stop] => (0, stop.as_int_coerced().unwrap_or(0), 1),
                    [start, stop] => (
                        start.as_int_coerced().unwrap_or(0),
                        stop.as_int_coerced().unwrap_or(0),
                        1,
                    ),
                    [start, stop, step] => (
                        start.as_int_coerced().unwrap_or(0),
                        stop.as_int_coerced().unwrap_or(0),
                        step.as_int_coerced().unwrap_or(0),
                    ),
                    _ => {
                        return Err(Error::new(
                            ErrorKind::Type,
                            "range expects 1 to 3 arguments",
                        ));
                    }
                };
                Ok(Value::Range(Range::new(start, stop, step)?))
            }))),
            "raise_exception" => Some(Value::Callable(Callable::native(
                "raise_exception",
                |args, _kw| {
                    let msg = args.first().and_then(Value::as_str).unwrap_or("exception");
                    Err(Error::raised(msg))
                },
            ))),
            _ => None,
        }
    }

    fn call_filter(
        &self,
        name: &str,
        value: Value,
        args: &[Value],
        _kwargs: &Map,
        _limits: &Limits,
    ) -> Result<Value, Error> {
        match name {
            "upper" => Ok(Value::str(value.to_string().to_uppercase())),
            "wrap" => {
                let prefix = args.first().and_then(Value::as_str).unwrap_or("[");
                let suffix = args.get(1).and_then(Value::as_str).unwrap_or("]");
                Ok(Value::str(format!("{prefix}{value}{suffix}")))
            }
            _ => Err(Error::new(
                ErrorKind::InvalidOperation,
                format!("unknown filter '{name}'"),
            )),
        }
    }

    fn call_test(
        &self,
        name: &str,
        value: &Value,
        _args: &[Value],
        _kwargs: &Map,
        _limits: &Limits,
    ) -> Result<bool, Error> {
        match name {
            "defined" => Ok(!value.is_undefined()),
            "undefined" => Ok(value.is_undefined()),
            "even" => Ok(value.as_int_coerced().is_some_and(|i| i % 2 == 0)),
            _ => Err(Error::new(
                ErrorKind::InvalidOperation,
                format!("unknown test '{name}'"),
            )),
        }
    }

    fn call_method(
        &self,
        receiver: &Value,
        method: &str,
        _args: &[Value],
        _kwargs: &Map,
        _limits: &Limits,
    ) -> Result<Value, Error> {
        match (receiver, method) {
            (Value::Str(s), "upper") => Ok(Value::str(s.as_str().to_uppercase())),
            (Value::Map(m), "keys") => Ok(Value::list(m.lock().keys().cloned().collect())),
            _ => Err(Error::new(
                ErrorKind::InvalidOperation,
                format!("'{}' has no method '{method}'", receiver.kind_name()),
            )),
        }
    }

    fn format_printf(
        &self,
        format_str: &str,
        rhs: &Value,
        _limits: &Limits,
    ) -> Result<Value, Error> {
        Ok(Value::str(format_str.replace("%s", &rhs.to_string())))
    }
}

fn eval_with(src: &str, ctx: &Map, limits: &Limits) -> Result<String, Error> {
    let compiled = compile_source(src, WhitespaceConfig::default(), limits)?;
    render(&compiled, ctx, limits, &TestHost)
}

fn eval(src: &str) -> String {
    eval_with(src, &Map::new(), &Limits::default()).unwrap()
}

#[test]
fn renders_text_expressions_and_python_operators() {
    assert_eq!(eval("hi {{ 'world' }}"), "hi world");
    assert_eq!(
        eval("{{ 1.0 ~ ':' ~ [1, 2] ~ ':' ~ none ~ ':' ~ missing }}"),
        "1.0:[1, 2]:None:"
    );
    assert_eq!(
        eval("{{ 7 // -3 }},{{ 7 % -3 }},{{ 2 ** -1 }},{{ 5 / 2 }}"),
        "-3,-2,0.5,2.5"
    );
    assert_eq!(
        eval("{{ 'ab' * 3 }}:{{ [1, 2] * 2 }}"),
        "ababab:[1, 2, 1, 2]"
    );
    assert_eq!(
        eval("{{ 'abcdef'[::-1] }}:{{ [0,1,2,3,4][1:4:2] }}"),
        "fedcba:[1, 3]"
    );
    assert_eq!(
        eval("{{ (1, 2, 3)[-1] }}:{{ 'ok' if true else 'no' }}"),
        "3:ok"
    );
    assert_eq!(eval("{{ 'x' if false }}"), "");
    assert_eq!(
        eval("{{ 0 or 'fallback' }}:{{ 'a' and 'b' }}"),
        "fallback:b"
    );
    assert_eq!(eval("{{ 'hi %s' % 'jnjr' }}"), "hi jnjr");
}

#[test]
fn chained_comparisons_short_circuit_and_evaluate_middle_operand_once() {
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_clone = Arc::clone(&hits);
    let mut ctx = Map::new();
    ctx.insert_str(
        "probe",
        Value::Callable(Callable::native("probe", move |args, _| {
            hits_clone.fetch_add(1, Ordering::SeqCst);
            Ok(args[0].clone())
        })),
    );

    let out = eval_with(
        "{{ 0 < probe(5) < 10 }}|{{ 10 < probe(5) < probe(20) }}",
        &ctx,
        &Limits::default(),
    )
    .unwrap();
    assert_eq!(out, "True|False");
    // First chain calls probe(5) once; second chain calls probe(5) once and short-circuits before probe(20).
    assert_eq!(hits.load(Ordering::SeqCst), 2);
}

#[test]
fn if_elif_else_and_for_loop_features_work_end_to_end() {
    assert_eq!(
        eval("{% if false %}a{% elif true %}b{% else %}c{% endif %}"),
        "b"
    );

    // Filtered `for` loop computes `loop.length`, `first`, `last`, `previtem`, `nextitem`.
    let tmpl = "{% for x in range(6) if x % 2 == 0 %}\
        {{ x }}:{{ loop.index }}/{{ loop.length }}:\
        {{ loop.first }}/{{ loop.last }}:\
        {{ loop.previtem }}/{{ loop.nextitem }}|\
        {% endfor %}";
    assert_eq!(
        eval(tmpl),
        "0:1/3:True/False:/2|2:2/3:False/False:0/4|4:3/3:False/True:2/|"
    );

    // `else` runs when filtered sequence is empty.
    assert_eq!(
        eval("{% for x in [1, 3, 5] if x % 2 == 0 %}{{ x }}{% else %}none{% endfor %}"),
        "none"
    );

    // Tuple unpacking, `cycle`, `changed`, `break`, and `continue`.
    let unpacked = eval(
        "{% for a, b in [(1, 'x'), (2, 'x'), (3, 'y')] %}\
         {{ a }}:{{ loop.cycle('A', 'B') }}:{{ loop.changed(b) }}|\
         {% endfor %}",
    );
    assert_eq!(unpacked, "1:A:True|2:B:False|3:A:True|");

    // `break` inside `with` unwinds scopes and skips `else`.
    let brk = eval(
        "{% for i in range(5) %}\
         {% with x = i * 10 %}\
         {% if i == 1 %}{% continue %}{% endif %}\
         {% if i == 3 %}{% break %}{% endif %}\
         {{ x }},\
         {% endwith %}\
         {% else %}EMPTY{% endfor %}{{ x is undefined }}",
    );
    assert_eq!(brk, "0,20,True");

    // Nested loops preserve outer `loop` after inner loop finishes.
    let nested = eval(
        "{% for i in [1, 2] %}\
         ({{ loop.index }}:\
         {% for j in ['a', 'b'] %}{{ j }}{{ loop.index }}{% endfor %}\
         :{{ loop.index }})\
         {% endfor %}",
    );
    assert_eq!(nested, "(1:a1b2:1)(2:a1b2:2)");
}

#[test]
fn recursive_for_loop_tracks_depth_and_enforces_call_depth() {
    let mut leaf = Map::new();
    leaf.insert_str("name", Value::from("leaf"));
    leaf.insert_str("children", Value::list(Vec::new()));

    let mut root = Map::new();
    root.insert_str("name", Value::from("root"));
    root.insert_str("children", Value::list(vec![Value::map(leaf)]));

    let mut ctx = Map::new();
    ctx.insert_str("tree", Value::list(vec![Value::map(root)]));

    let tmpl = "{% for n in tree recursive %}\
        {{ n.name }}({{ loop.depth }}/{{ loop.depth0 }})\
        {% if n.children %}[{{ loop(n.children) }}]{% endif %}\
        {% endfor %}";
    assert_eq!(
        eval_with(tmpl, &ctx, &Limits::default()).unwrap(),
        "root(1/0)[leaf(2/1)]"
    );

    // Tight call depth triggers MaxDepthExceeded iteratively (no stack overflow).
    let tight = Limits {
        max_call_depth: 2,
        ..Limits::default()
    };
    let err = eval_with(tmpl, &ctx, &tight).unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::MaxDepthExceeded);
}

#[test]
fn lexical_scoping_namespace_set_block_with_and_filter_work() {
    // `set` inside `for` does not leak, while `ns.attr` persists across iterations.
    let tmpl = "{% set ns = namespace(total=0) %}\
        {% for x in [1, 2, 3] %}\
        {% set local = x %}\
        {% set ns.total = ns.total + local %}\
        {% endfor %}\
        {{ ns.total }}:{{ local is undefined }}";
    assert_eq!(eval(tmpl), "6:True");

    // Block `set` with filter and `{% filter %}` block.
    assert_eq!(
        eval("{% set msg | upper | wrap('<', '>') %}hello{% endset %}{{ msg }}"),
        "<HELLO>"
    );
    assert_eq!(eval("{% filter upper %}abc{% endfilter %}"), "ABC");

    // `with` evaluates RHS in outer scope before binding inner scope.
    assert_eq!(
        eval("{% set x = 5 %}{% with x = x + 1 %}{{ x }}{% endwith %}:{{ x }}"),
        "6:5"
    );
}

#[test]
fn macros_support_defaults_varargs_kwargs_caller_and_recursion() {
    let tmpl = "{% macro greet(name, punct='!') %}\
        {{ name }}{{ punct }}[{{ varargs }}|{{ kwargs }}]\
        {% endmacro %}\
        {{ greet('Ada') }}|\
        {{ greet('Ada', '?', 1, 2, extra='yes') }}";
    assert_eq!(eval(tmpl), "Ada![()|{}]|Ada?[(1, 2)|{'extra': 'yes'}]");

    // `{% call %}` inside a loop captures loop variables and passes `caller(...)` args.
    let call_tmpl = "{% macro box(title) %}[{{ title }}:{{ caller('ok') }}]{% endmacro %}\
        {% for item in ['a', 'b'] %}\
        {% call(status) box(item) %}{{ item }}={{ status }}{% endcall %}\
        {% endfor %}";
    assert_eq!(eval(call_tmpl), "[a:a=ok][b:b=ok]");

    // Recursive macro executes on the VM frame stack without Rust recursion.
    let rec_tmpl = "{% macro countdown(n) %}\
        {% if n > 0 %}{{ n }},{{ countdown(n - 1) }}{% endif %}\
        {% endmacro %}\
        {{ countdown(4) }}";
    assert_eq!(eval(rec_tmpl), "4,3,2,1,");

    // Dict key named "keys": item access reads the key while `.keys()` calls the dict method.
    let mut d = Map::new();
    d.insert_str("keys", Value::from("not_callable"));
    let mut ctx = Map::new();
    ctx.insert_str("d", Value::map(d));
    assert_eq!(
        eval_with(
            "{{ d['keys'] }}|{{ d.keys() }}|{{ 'hi'.upper() }}",
            &ctx,
            &Limits::default()
        )
        .unwrap(),
        "not_callable|['keys']|HI"
    );
}

#[test]
fn generation_blocks_are_scoped_and_record_exact_byte_spans() {
    let limits = Limits::default();
    let compiled = compile_source(
        "prompt:{% set a = 1 %}{% generation %}{% set a = 2 %}reply-{{ a }}{% endgeneration %}:tail:{{ a }}",
        WhitespaceConfig::default(),
        &limits,
    )
    .unwrap();
    let out = render_with_spans(&compiled, &Map::new(), &limits, &TestHost).unwrap();
    assert_eq!(out.text, "prompt:reply-2:tail:1");
    assert_eq!(out.generation_spans.len(), 1);
    assert_eq!(&out.text[out.generation_spans[0].clone()], "reply-2");
}

#[test]
fn vm_enforces_fuel_call_depth_output_and_raised_exception_limits() {
    // Huge range hits OutOfFuel cleanly without allocating a huge Vec.
    let low_fuel = Limits {
        max_fuel: 200,
        ..Limits::default()
    };
    let err = eval_with(
        "{% for i in range(1000000000) %}{% endfor %}",
        &Map::new(),
        &low_fuel,
    )
    .unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::OutOfFuel);

    // Infinite macro recursion hits MaxDepthExceeded cleanly.
    let low_depth = Limits {
        max_call_depth: 16,
        ..Limits::default()
    };
    let err = eval_with(
        "{% macro inf() %}{{ inf() }}{% endmacro %}{{ inf() }}",
        &Map::new(),
        &low_depth,
    )
    .unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::MaxDepthExceeded);

    // Output size cap hits OutputLimitExceeded.
    let low_out = Limits {
        max_output_bytes: 10,
        ..Limits::default()
    };
    let err = eval_with("{{ '0123456789' }}!", &Map::new(), &low_out).unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::OutputLimitExceeded);

    // `raise_exception` surfaces ErrorKind::Raised distinctly.
    let err = eval_with(
        "{{ raise_exception('bad role') }}",
        &Map::new(),
        &Limits::default(),
    )
    .unwrap_err();
    assert_eq!(err.raised_message(), Some("bad role"));
}
