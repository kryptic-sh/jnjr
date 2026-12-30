//! Adversarial and resource-limit test suite.
//!
//! Verifies that untrusted or pathological templates cannot trigger stack
//! overflows, unbounded CPU spin, unbounded memory growth, or unhandled panics,
//! and instead fail cleanly with typed [`ErrorKind`] variants.

use std::fmt::Write as _;

use jnjr::{
    Context,
    Environment,
    ErrorKind,
    Limits,
};

#[test]
fn oversized_template_source_returns_template_too_large() {
    let mut env = Environment::chat_template();
    let limits = Limits {
        max_template_bytes: 1024,
        ..Limits::default()
    };
    env.set_limits(limits);

    let ok_src = "a".repeat(1024);
    assert!(env.compile(&ok_src).is_ok());

    let too_big = "a".repeat(1025);
    let err = env.compile(&too_big).unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::TemplateTooLarge);
}

#[test]
fn runaway_nested_loops_exhaust_fuel() {
    let mut env = Environment::chat_template();
    env.set_limits(Limits {
        max_fuel: 20_000,
        ..Limits::default()
    });

    let template = env
        .compile("{% for i in range(1000) %}{% for j in range(1000) %}{% set _ = i + j %}{% endfor %}{% endfor %}")
        .expect("compiles");
    let err = template.render(&Context::new()).unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::OutOfFuel);
}

#[test]
fn pathological_256kib_elif_unary_and_operator_chains_compile_safely_on_default_stack() {
    let env = Environment::chat_template();
    let ctx = Context::new();

    // 1. ~256 KiB flat `elif` chain: iterative parsing prevents stack overflow.
    let mut elif_src = String::from("{% if false %}0");
    let branch = "{% elif false %}0";
    while elif_src.len() + branch.len() + 20 <= 256 * 1024 {
        elif_src.push_str(branch);
    }
    elif_src.push_str("{% else %}ok{% endif %}");
    assert!(elif_src.len() <= 256 * 1024);
    let compiled = env.compile(&elif_src).expect("256 KiB elif chain compiles");
    assert_eq!(compiled.render(&ctx).expect("elif renders"), "ok");

    // 2. ~256 KiB flat binary `+` chain: iterative Pratt parsing + iterative compilation.
    let mut add_src = String::from("{{ 1");
    while add_src.len() + 4 + 3 <= 256 * 1024 {
        add_src.push_str(" + 1");
    }
    add_src.push_str(" }}");
    assert!(add_src.len() <= 256 * 1024);
    let add_res = env.compile(&add_src);
    match add_res {
        Ok(tmpl) => {
            let rendered = tmpl.render(&ctx).expect("flat + chain renders");
            assert!(rendered.parse::<usize>().expect("integer sum") > 50_000);
        }
        Err(err) => assert!(
            matches!(
                err.kind(),
                ErrorKind::MaxDepthExceeded | ErrorKind::LimitExceeded
            ),
            "unexpected error for + chain: {err}"
        ),
    }

    // 3. ~256 KiB flat unary `not` chain: iterative unary loop prevents stack overflow.
    let mut not_src = String::from("{{ ");
    let mut flips = 0usize;
    while not_src.len() + 4 + 8 <= 256 * 1024 {
        not_src.push_str("not ");
        flips += 1;
    }
    not_src.push_str("true }}");
    assert!(not_src.len() <= 256 * 1024);
    let not_res = env.compile(&not_src);
    match not_res {
        Ok(tmpl) => {
            let rendered = tmpl.render(&ctx).expect("flat unary chain renders");
            let want = if flips % 2 == 0 { "True" } else { "False" };
            assert_eq!(rendered, want);
        }
        Err(err) => assert!(
            matches!(
                err.kind(),
                ErrorKind::MaxDepthExceeded | ErrorKind::LimitExceeded
            ),
            "unexpected error for unary chain: {err}"
        ),
    }
}

#[test]
fn deep_nested_blocks_and_parentheses_hit_max_depth_exceeded() {
    let env = Environment::chat_template();

    let mut parens = String::from("{{ ");
    for _ in 0..200 {
        parens.push('(');
    }
    parens.push('1');
    for _ in 0..200 {
        parens.push(')');
    }
    parens.push_str(" }}");
    let err = env.compile(&parens).unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::MaxDepthExceeded);

    let mut nested_if = String::new();
    for _ in 0..200 {
        nested_if.push_str("{% if true %}");
    }
    nested_if.push('x');
    for _ in 0..200 {
        nested_if.push_str("{% endif %}");
    }
    let err = env.compile(&nested_if).unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::MaxDepthExceeded);
}

#[test]
fn infinite_macro_recursion_hits_max_depth_exceeded() {
    let env = Environment::chat_template();
    let tmpl = env
        .compile("{% macro boom(n) %}{{ boom(n + 1) }}{% endmacro %}{{ boom(0) }}")
        .expect("compiles");
    let err = tmpl.render(&Context::new()).unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::MaxDepthExceeded);
}

#[test]
fn deeply_nested_and_cyclic_values_enforce_depth_and_cycle_guards() {
    let env = Environment::chat_template();

    // 200-level nested list exceeds default max_nesting_depth (128) in str() and tojson.
    let deep_str = "{% set ns = namespace(x=[]) %}{% for i in range(200) %}{% set ns.x = [ns.x] %}{% endfor %}{{ ns.x | string }}";
    let err = env.render_str(deep_str, &Context::new()).unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::MaxDepthExceeded);

    let deep_json = "{% set ns = namespace(x=[]) %}{% for i in range(200) %}{% set ns.x = [ns.x] %}{% endfor %}{{ ns.x | tojson }}";
    let err = env.render_str(deep_json, &Context::new()).unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::MaxDepthExceeded);

    // Direct list self-cycle: Python repr renders `[[...]]` without recursing forever,
    // while `tojson` rejects circular references cleanly.
    let cycle_repr = "{% set xs = [] %}{% set _ = xs.append(xs) %}{{ xs }}";
    assert_eq!(
        env.render_str(cycle_repr, &Context::new())
            .expect("cycle repr"),
        "[[...]]"
    );

    let cycle_json = "{% set xs = [] %}{% set _ = xs.append(xs) %}{{ xs | tojson }}";
    let err = env.render_str(cycle_json, &Context::new()).unwrap_err();
    assert!(
        matches!(
            err.kind(),
            ErrorKind::InvalidOperation | ErrorKind::MaxDepthExceeded
        ),
        "expected cycle rejection in tojson, got {err}"
    );
}

#[test]
fn output_size_bomb_hits_output_limit_exceeded() {
    let mut env = Environment::chat_template();
    env.set_limits(Limits {
        max_output_bytes: 4096,
        ..Limits::default()
    });
    let tmpl = env
        .compile("{% for i in range(1000) %}0123456789{% endfor %}")
        .expect("compiles");
    let err = tmpl.render(&Context::new()).unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::OutputLimitExceeded);
}

#[test]
fn repetition_growth_width_and_format_bombs_hit_limit_exceeded() {
    let mut env = Environment::chat_template();
    env.set_limits(Limits {
        max_repeated_bytes: 16_384,
        max_width: 256,
        max_format_number_sum: 1024,
        max_format_precision: 128,
        ..Limits::default()
    });
    let ctx = Context::new();

    let cases = [
        "{{ 'x' * 20000 }}",
        "{{ [0] * 20000 }}",
        "{{ ('a' * 200) | replace('a', 'b' * 200) }}",
        "{{ 'x' | center(1000) }}",
        "{{ 'a\nb' | indent(1000) }}",
        "{% set xs = [1] %}{% for i in range(25) %}{% set _ = xs.extend(xs) %}{% endfor %}{{ xs | length }}",
        "{{ lipsum(1000) }}",
        "{{ {'a': 1} | tojson(indent=1000) }}",
        "{{ '{:5000}'.format(1) }}",
        "{{ '{:.500}'.format(1.5) }}",
        "{{ '%5000s' | format('x') }}",
    ];

    for src in cases {
        let err = env
            .render_str(src, &ctx)
            .expect_err(&format!("expected LimitExceeded for: {src}"));
        assert_eq!(
            err.kind(),
            &ErrorKind::LimitExceeded,
            "wrong error kind for {src}: {err}"
        );
    }

    // Verify large flat dict literal also stays bounded without stack overflow.
    let mut big_dict = String::from("{{ {");
    for i in 0..200 {
        if i > 0 {
            big_dict.push(',');
        }
        let _ = write!(big_dict, "'k{i}':{i}");
    }
    big_dict.push_str("} | length }}");
    assert_eq!(
        env.render_str(&big_dict, &ctx).expect("big dict renders"),
        "200"
    );
}
