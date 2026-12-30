//! Unit tests for the iterative, depth-bounded Jinja2 parser.

use crate::ast::{
    BinOp,
    CallArg,
    CmpOp,
    Const,
    Expr,
    ExprKind,
    StmtKind,
    TargetKind,
    TemplateAst,
    UnaryOp,
};
use crate::error::{
    Error,
    ErrorKind,
    Span,
};
use crate::lexer::WhitespaceConfig;
use crate::limits::Limits;

use super::parse;

fn parse_ok(src: &str) -> TemplateAst {
    parse(src, WhitespaceConfig::default(), &Limits::default())
        .unwrap_or_else(|err| panic!("expected parse success for {src:?}, got: {err}"))
}

fn parse_err(src: &str) -> Error {
    parse(src, WhitespaceConfig::default(), &Limits::default())
        .expect_err(&format!("expected parse failure for {src:?}"))
}

fn parse_expr_ok(expr_src: &str) -> Expr {
    let tpl = format!("{{{{ {expr_src} }}}}");
    let ast = parse_ok(&tpl);
    assert_eq!(ast.body.len(), 1, "expected single output stmt");
    match ast.body.into_iter().next().unwrap().into_kind() {
        StmtKind::Output(expr) => expr,
        other => panic!("expected Output, got {other:?}"),
    }
}

/// Render an [`Expr`] into an unambiguous S-expression for exact precedence assertions.
fn sexpr(expr: &Expr) -> String {
    match &expr.kind {
        ExprKind::Const(Const::None) => "none".to_owned(),
        ExprKind::Const(Const::Bool(b)) => b.to_string(),
        ExprKind::Const(Const::Int(n)) => n.to_string(),
        ExprKind::Const(Const::Float(n)) => format!("{n:?}"),
        ExprKind::Const(Const::Str(s)) => format!("{s:?}"),
        ExprKind::Var(name) => name.clone(),
        ExprKind::List(items) => {
            let inner: Vec<_> = items.iter().map(sexpr).collect();
            format!("[{}]", inner.join(", "))
        }
        ExprKind::Tuple(items) => {
            let inner: Vec<_> = items.iter().map(sexpr).collect();
            format!("(tuple {})", inner.join(" "))
        }
        ExprKind::Dict(entries) => {
            let inner: Vec<_> = entries
                .iter()
                .map(|(k, v)| format!("{}: {}", sexpr(k), sexpr(v)))
                .collect();
            format!("{{{}}}", inner.join(", "))
        }
        ExprKind::UnaryOp { op, expr } => {
            let name = match op {
                UnaryOp::Not => "not",
                UnaryOp::Neg => "neg",
                UnaryOp::Pos => "pos",
            };
            format!("({name} {})", sexpr(expr))
        }
        ExprKind::BinOp { op, left, right } => {
            let name = match op {
                BinOp::Or => "or",
                BinOp::And => "and",
                BinOp::Concat => "~",
                BinOp::Add => "+",
                BinOp::Sub => "-",
                BinOp::Mul => "*",
                BinOp::Div => "/",
                BinOp::FloorDiv => "//",
                BinOp::Mod => "%",
                BinOp::Pow => "**",
            };
            format!("({name} {} {})", sexpr(left), sexpr(right))
        }
        ExprKind::Compare { left, ops } => {
            let parts: Vec<_> = ops
                .iter()
                .map(|(op, rhs)| {
                    let sym = match op {
                        CmpOp::Eq => "==",
                        CmpOp::Ne => "!=",
                        CmpOp::Lt => "<",
                        CmpOp::Le => "<=",
                        CmpOp::Gt => ">",
                        CmpOp::Ge => ">=",
                        CmpOp::In => "in",
                        CmpOp::NotIn => "not-in",
                    };
                    format!("{sym} {}", sexpr(rhs))
                })
                .collect();
            format!("(cmp {} {})", sexpr(left), parts.join(" "))
        }
        ExprKind::IfExpr {
            cond,
            then_expr,
            else_expr,
        } => {
            let el = else_expr
                .as_deref()
                .map_or_else(|| "undef".to_owned(), sexpr);
            format!("(if {} {} {el})", sexpr(cond), sexpr(then_expr))
        }
        ExprKind::GetAttr { expr, attr } => format!("(. {} {attr})", sexpr(expr)),
        ExprKind::GetItem { expr, index } => format!("([] {} {})", sexpr(expr), sexpr(index)),
        ExprKind::Slice {
            expr,
            start,
            stop,
            step,
        } => {
            let s = start.as_deref().map_or_else(|| "_".to_owned(), sexpr);
            let e = stop.as_deref().map_or_else(|| "_".to_owned(), sexpr);
            let st = step.as_deref().map_or_else(|| "_".to_owned(), sexpr);
            format!("(slice {} {s}:{e}:{st})", sexpr(expr))
        }
        ExprKind::Call { callee, args } => {
            let parts: Vec<_> = args.iter().map(fmt_arg).collect();
            if parts.is_empty() {
                format!("(call {})", sexpr(callee))
            } else {
                format!("(call {} {})", sexpr(callee), parts.join(" "))
            }
        }
        ExprKind::Filter { expr, name, args } => {
            let parts: Vec<_> = args.iter().map(fmt_arg).collect();
            if parts.is_empty() {
                format!("(| {} {name})", sexpr(expr))
            } else {
                format!("(| {} {name} {})", sexpr(expr), parts.join(" "))
            }
        }
        ExprKind::Test {
            expr,
            name,
            args,
            negated,
        } => {
            let op = if *negated { "is-not" } else { "is" };
            let parts: Vec<_> = args.iter().map(fmt_arg).collect();
            if parts.is_empty() {
                format!("({op} {} {name})", sexpr(expr))
            } else {
                format!("({op} {} {name} {})", sexpr(expr), parts.join(" "))
            }
        }
    }
}

fn fmt_arg(arg: &CallArg) -> String {
    match arg {
        CallArg::Positional(e) => sexpr(e),
        CallArg::Keyword { name, value, .. } => format!("{name}={}", sexpr(value)),
        CallArg::StarArgs(e) => format!("*{}", sexpr(e)),
        CallArg::KwArgs(e) => format!("**{}", sexpr(e)),
    }
}

#[test]
fn python_precedence_unary_pow_and_postfix() {
    assert_eq!(sexpr(&parse_expr_ok("-2 ** 2")), "(neg (** 2 2))");
    assert_eq!(sexpr(&parse_expr_ok("2 ** -1")), "(** 2 (neg 1))");
    assert_eq!(sexpr(&parse_expr_ok("2 ** 3 ** 2")), "(** 2 (** 3 2))");
    assert_eq!(
        sexpr(&parse_expr_ok("2 ** -3 ** 2")),
        "(** 2 (neg (** 3 2)))"
    );
    assert_eq!(sexpr(&parse_expr_ok("-v.e16")), "(neg (. v e16))");
    assert_eq!(
        sexpr(&parse_expr_ok("+a[0].b()")),
        "(pos (call (. ([] a 0) b)))"
    );
}

#[test]
fn python_precedence_arithmetic_concat_logic_and_comparisons() {
    assert_eq!(sexpr(&parse_expr_ok("a ~ b + c")), "(~ a (+ b c))");
    assert_eq!(sexpr(&parse_expr_ok("a + b * c")), "(+ a (* b c))");
    assert_eq!(
        sexpr(&parse_expr_ok("not a and b or c")),
        "(or (and (not a) b) c)"
    );
    assert_eq!(sexpr(&parse_expr_ok("0 < x <= 10")), "(cmp 0 < x <= 10)");
    assert_eq!(
        sexpr(&parse_expr_ok("x not in items and y in items")),
        "(and (cmp x not-in items) (cmp y in items))"
    );
    assert_eq!(
        sexpr(&parse_expr_ok("a // b % c / d")),
        "(/ (% (// a b) c) d)"
    );
}

#[test]
fn inline_conditional_is_right_associative_and_supports_optional_else() {
    assert_eq!(
        sexpr(&parse_expr_ok("a if b else c if d else e")),
        "(if b a (if d c e))"
    );
    assert_eq!(sexpr(&parse_expr_ok("a if b")), "(if b a undef)");
    assert_eq!(
        sexpr(&parse_expr_ok("a if b else c if d")),
        "(if b a (if d c undef))"
    );
}

#[test]
fn filters_and_tests_parse_with_exact_precedence_and_args() {
    assert_eq!(
        sexpr(&parse_expr_ok("a | f1 | f2(1, k=2)")),
        "(| (| a f1) f2 1 k=2)"
    );
    assert_eq!(sexpr(&parse_expr_ok("-a | abs")), "(| (neg a) abs)");
    assert_eq!(sexpr(&parse_expr_ok("-7 | string")), "(| (neg 7) string)");
    assert_eq!(
        sexpr(&parse_expr_ok("-2 ** 2 | abs")),
        "(| (neg (** 2 2)) abs)"
    );
    assert_eq!(sexpr(&parse_expr_ok("a + b | c")), "(+ a (| b c))");
    assert_eq!(sexpr(&parse_expr_ok("a * b | c")), "(* a (| b c))");
    assert_eq!(sexpr(&parse_expr_ok("x is defined")), "(is x defined)");
    assert_eq!(sexpr(&parse_expr_ok("x is not none")), "(is-not x none)");
    assert_eq!(
        sexpr(&parse_expr_ok("x is divisibleby(3)")),
        "(is x divisibleby 3)"
    );
    assert_eq!(sexpr(&parse_expr_ok("x is eq 3")), "(is x eq 3)");
    assert_eq!(sexpr(&parse_expr_ok("x is in y")), "(is x in y)");
    assert_eq!(sexpr(&parse_expr_ok("x is not in y")), "(is-not x in y)");
    assert_eq!(sexpr(&parse_expr_ok("x is in [1, 2]")), "(is x in [1, 2])");
    assert_eq!(
        sexpr(&parse_expr_ok("x is defined + 1")),
        "(+ (is x defined) 1)"
    );
    assert_eq!(
        sexpr(&parse_expr_ok("x is defined - 1")),
        "(- (is x defined) 1)"
    );
    assert_eq!(
        sexpr(&parse_expr_ok("x is eq a | string")),
        "(| (is x eq a) string)"
    );
    assert_eq!(sexpr(&parse_expr_ok("x is lt 1 + 2")), "(+ (is x lt 1) 2)");
    assert_eq!(
        sexpr(&parse_expr_ok("x is defined and y is defined")),
        "(and (is x defined) (is y defined))"
    );
    assert_eq!(
        sexpr(&parse_expr_ok("not x is defined")),
        "(not (is x defined))"
    );
    assert_eq!(
        sexpr(&parse_expr_ok("x | length is odd")),
        "(is (| x length) odd)"
    );
}

#[test]
fn misplaced_prefix_not_is_rejected() {
    assert_eq!(parse_err("{{ 1 + not x }}").kind(), &ErrorKind::Syntax);
    assert_eq!(parse_err("{{ a == not b }}").kind(), &ErrorKind::Syntax);
    assert_eq!(parse_err("{{ -not x }}").kind(), &ErrorKind::Syntax);
    assert_eq!(parse_err("{{ 2 ** not x }}").kind(), &ErrorKind::Syntax);
}

#[test]
fn tuples_lists_dicts_slices_and_dot_index() {
    assert_eq!(sexpr(&parse_expr_ok("()")), "(tuple )");
    assert_eq!(sexpr(&parse_expr_ok("(a)")), "a");
    assert_eq!(sexpr(&parse_expr_ok("(a,)")), "(tuple a)");
    assert_eq!(sexpr(&parse_expr_ok("(a, b,)")), "(tuple a b)");
    assert_eq!(sexpr(&parse_expr_ok("a, b")), "(tuple a b)");
    assert_eq!(sexpr(&parse_expr_ok("a,")), "(tuple a)");
    assert_eq!(sexpr(&parse_expr_ok("[1, 2,]")), "[1, 2]");
    assert_eq!(
        sexpr(&parse_expr_ok("{'a': 1, 'b': 2,}")),
        "{\"a\": 1, \"b\": 2}"
    );
    assert_eq!(sexpr(&parse_expr_ok("x[:]")), "(slice x _:_:_)");
    assert_eq!(sexpr(&parse_expr_ok("x[1:]")), "(slice x 1:_:_)");
    assert_eq!(sexpr(&parse_expr_ok("x[:2]")), "(slice x _:2:_)");
    assert_eq!(sexpr(&parse_expr_ok("x[::-1]")), "(slice x _:_:(neg 1))");
    assert_eq!(sexpr(&parse_expr_ok("x[1:5:2]")), "(slice x 1:5:2)");
    assert_eq!(sexpr(&parse_expr_ok("pair.0")), "([] pair 0)");
    assert_eq!(sexpr(&parse_expr_ok("m[1, 2]")), "([] m (tuple 1 2))");
}

#[test]
fn keywords_allowed_as_attributes_kwargs_and_contextual_vars() {
    assert_eq!(sexpr(&parse_expr_ok("obj.in")), "(. obj in)");
    assert_eq!(sexpr(&parse_expr_ok("obj.not")), "(. obj not)");
    assert_eq!(sexpr(&parse_expr_ok("obj.for")), "(. obj for)");
    assert_eq!(
        sexpr(&parse_expr_ok("dict(in=1, not=2, *a, **kw)")),
        "(call dict in=1 not=2 *a **kw)"
    );
    // Contextual statement keywords remain usable as variable names in expressions.
    assert_eq!(
        sexpr(&parse_expr_ok("call.function.name")),
        "(. (. call function) name)"
    );
    assert_eq!(sexpr(&parse_expr_ok("filter")), "filter");
}

#[test]
fn if_elif_else_parses_flat_branches() {
    let ast = parse_ok("{% if a %}1{% elif b %}2{% elif c %}3{% else %}4{% endif %}");
    assert_eq!(ast.body.len(), 1);
    let StmtKind::If {
        branches,
        else_body,
    } = &ast.body[0].kind
    else {
        panic!("expected If");
    };
    assert_eq!(branches.len(), 3);
    assert_eq!(sexpr(&branches[0].0), "a");
    assert_eq!(sexpr(&branches[1].0), "b");
    assert_eq!(sexpr(&branches[2].0), "c");
    assert_eq!(else_body.len(), 1);
}

#[test]
fn for_loop_with_tuple_unpacking_filter_recursive_else_break_continue() {
    let ast = parse_ok(
        "{% for (k, (v1, v2)) in items if k is defined recursive %}\
         {% if v1 %}{% break %}{% else %}{% continue %}{% endif %}\
         {% else %}empty{% endfor %}",
    );
    assert_eq!(ast.body.len(), 1);
    let StmtKind::For {
        target,
        iter,
        filter,
        recursive,
        body,
        else_body,
    } = &ast.body[0].kind
    else {
        panic!("expected For");
    };
    let TargetKind::Tuple(parts) = &target.kind else {
        panic!("expected tuple target");
    };
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0].kind, TargetKind::Name("k".to_owned()));
    assert!(matches!(parts[1].kind, TargetKind::Tuple(_)));
    assert_eq!(sexpr(iter), "items");
    assert_eq!(sexpr(filter.as_ref().unwrap()), "(is k defined)");
    assert!(*recursive);
    assert_eq!(body.len(), 1);
    assert_eq!(else_body.len(), 1);
}

#[test]
fn for_loop_accepts_contextual_keyword_as_target_name() {
    let ast = parse_ok("{% for call in message.tool_calls %}{{ call.name }}{% endfor %}");
    let StmtKind::For { target, .. } = &ast.body[0].kind else {
        panic!("expected For");
    };
    assert_eq!(target.kind, TargetKind::Name("call".to_owned()));
}

#[test]
fn set_simple_tuple_namespace_attr_and_block_with_filters() {
    let ast = parse_ok(
        "{% set x = 1 %}\
         {% set a, b = 1, 2 %}\
         {% set ns.count = ns.count + 1 %}\
         {% set block | trim | upper %}hello{% endset %}\
         {% set ns.text %}world{% endset %}",
    );
    assert_eq!(ast.body.len(), 5);

    match &ast.body[0].kind {
        StmtKind::Set { target, value } => {
            assert_eq!(target.kind, TargetKind::Name("x".to_owned()));
            assert_eq!(sexpr(value), "1");
        }
        other => panic!("expected Set, got {other:?}"),
    }

    match &ast.body[1].kind {
        StmtKind::Set { target, value } => {
            assert!(matches!(target.kind, TargetKind::Tuple(_)));
            assert_eq!(sexpr(value), "(tuple 1 2)");
        }
        other => panic!("expected tuple Set, got {other:?}"),
    }

    match &ast.body[2].kind {
        StmtKind::Set { target, value } => {
            assert_eq!(
                target.kind,
                TargetKind::Attr {
                    namespace: "ns".to_owned(),
                    attr: "count".to_owned(),
                }
            );
            assert_eq!(sexpr(value), "(+ (. ns count) 1)");
        }
        other => panic!("expected namespace Set, got {other:?}"),
    }

    match &ast.body[3].kind {
        StmtKind::SetBlock {
            target,
            filters,
            body,
        } => {
            assert_eq!(target.kind, TargetKind::Name("block".to_owned()));
            assert_eq!(filters.len(), 2);
            assert_eq!(filters[0].name, "trim");
            assert_eq!(filters[1].name, "upper");
            assert_eq!(body.len(), 1);
        }
        other => panic!("expected SetBlock, got {other:?}"),
    }

    match &ast.body[4].kind {
        StmtKind::SetBlock { target, .. } => {
            assert_eq!(
                target.kind,
                TargetKind::Attr {
                    namespace: "ns".to_owned(),
                    attr: "text".to_owned(),
                }
            );
        }
        other => panic!("expected namespace SetBlock, got {other:?}"),
    }
}

#[test]
fn macro_call_with_filter_do_and_generation_statements() {
    let ast = parse_ok(
        "{% macro greet(name, sep=', ') %}{{ name }}{{ sep }}{% endmacro %}\
         {% call(item) wrap(1, k=2) %}{{ item }}{% endcall %}\
         {% with a = 1, b = a + 1 %}{{ b }}{% endwith %}\
         {% with %}{{ x }}{% endwith %}\
         {% filter trim | replace('a', 'b') %}aaa{% endfilter %}\
         {% do items.append(1) %}\
         {% generation %}assistant text{% endgeneration %}",
    );
    assert_eq!(ast.body.len(), 7);

    match &ast.body[0].kind {
        StmtKind::Macro { name, params, body } => {
            assert_eq!(name, "greet");
            assert_eq!(params.len(), 2);
            assert_eq!(params[0].name, "name");
            assert!(params[0].default.is_none());
            assert_eq!(params[1].name, "sep");
            assert_eq!(sexpr(params[1].default.as_ref().unwrap()), "\", \"");
            assert_eq!(body.len(), 2);
        }
        other => panic!("expected Macro, got {other:?}"),
    }

    match &ast.body[1].kind {
        StmtKind::Call {
            callee,
            args,
            caller_params,
            body,
        } => {
            assert_eq!(sexpr(callee), "wrap");
            assert_eq!(args.len(), 2);
            assert_eq!(caller_params.len(), 1);
            assert_eq!(caller_params[0].name, "item");
            assert_eq!(body.len(), 1);
        }
        other => panic!("expected Call, got {other:?}"),
    }

    match &ast.body[2].kind {
        StmtKind::With { bindings, body } => {
            assert_eq!(bindings.len(), 2);
            assert_eq!(bindings[0].name, "a");
            assert_eq!(bindings[1].name, "b");
            assert_eq!(body.len(), 1);
        }
        other => panic!("expected With, got {other:?}"),
    }

    match &ast.body[3].kind {
        StmtKind::With { bindings, body } => {
            assert!(bindings.is_empty());
            assert_eq!(body.len(), 1);
        }
        other => panic!("expected empty With, got {other:?}"),
    }

    match &ast.body[4].kind {
        StmtKind::Filter { filters, body } => {
            assert_eq!(filters.len(), 2);
            assert_eq!(filters[0].name, "trim");
            assert_eq!(filters[1].name, "replace");
            assert_eq!(filters[1].args.len(), 2);
            assert_eq!(body.len(), 1);
        }
        other => panic!("expected Filter, got {other:?}"),
    }

    match &ast.body[5].kind {
        StmtKind::Do(expr) => {
            assert_eq!(sexpr(expr), "(call (. items append) 1)");
        }
        other => panic!("expected Do, got {other:?}"),
    }

    match &ast.body[6].kind {
        StmtKind::Generation { body } => {
            assert_eq!(body.len(), 1);
        }
        other => panic!("expected Generation, got {other:?}"),
    }
}

#[test]
fn deep_block_nesting_hits_max_depth_exceeded() {
    let mut tpl = String::new();
    for _ in 0..200 {
        tpl.push_str("{% if true %}");
    }
    for _ in 0..200 {
        tpl.push_str("{% endif %}");
    }
    let err = parse_err(&tpl);
    assert_eq!(err.kind(), &ErrorKind::MaxDepthExceeded);
    assert!(err.span().is_some());
}

#[test]
fn deep_parenthesized_expression_hits_max_depth_exceeded() {
    let mut tpl = String::from("{{ ");
    for _ in 0..200 {
        tpl.push('(');
    }
    tpl.push('1');
    for _ in 0..200 {
        tpl.push(')');
    }
    tpl.push_str(" }}");
    let err = parse_err(&tpl);
    assert_eq!(err.kind(), &ErrorKind::MaxDepthExceeded);
    assert!(err.span().is_some());
}

#[test]
fn long_elif_unary_and_binary_chains_parse_iteratively_within_default_limits() {
    // 500 `elif` branches stay O(1) deep.
    let mut elif_tpl = String::from("{% if x %}0");
    for i in 1..500 {
        elif_tpl.push_str("{% elif x %}");
        elif_tpl.push_str(&i.to_string());
    }
    elif_tpl.push_str("{% endif %}");
    let ast = parse_ok(&elif_tpl);
    let StmtKind::If { branches, .. } = &ast.body[0].kind else {
        panic!("expected If");
    };
    assert_eq!(branches.len(), 500);

    // 500 unary negations parse iteratively without hitting depth limit or stack overflow.
    let negs = format!("{{{{ {}x }}}}", "-".repeat(500));
    let _ = parse_ok(&negs);

    // 500 right-associative `**` operators parse and drop iteratively.
    let mut pows = String::from("{{ 2");
    for _ in 0..500 {
        pows.push_str(" ** 2");
    }
    pows.push_str(" }}");
    let _ = parse_ok(&pows);

    // 500 left-associative `+` operators parse and drop iteratively.
    let mut adds = String::from("{{ 1");
    for _ in 0..500 {
        adds.push_str(" + 1");
    }
    adds.push_str(" }}");
    let _ = parse_ok(&adds);
}

#[test]
fn break_and_continue_outside_loop_are_syntax_errors() {
    let err = parse_err("{% break %}");
    assert_eq!(err.kind(), &ErrorKind::Syntax);
    assert_eq!(err.span(), Some(Span::new(3, 1, 4)));

    let err = parse_err("{% continue %}");
    assert_eq!(err.kind(), &ErrorKind::Syntax);

    // `for ... else` executes outside the loop body.
    let err = parse_err("{% for x in xs %}ok{% else %}{% break %}{% endfor %}");
    assert_eq!(err.kind(), &ErrorKind::Syntax);

    // A macro inside a loop resets loop depth.
    let err = parse_err("{% for x in xs %}{% macro m() %}{% break %}{% endmacro %}{% endfor %}");
    assert_eq!(err.kind(), &ErrorKind::Syntax);
}

#[test]
fn unclosed_and_mismatched_blocks_report_accurate_spans() {
    let err = parse_err("line1\n{% if true %}body");
    assert_eq!(err.kind(), &ErrorKind::Syntax);
    assert_eq!(err.span(), Some(Span::new(6, 2, 1)));

    let err = parse_err("{% if true %}{% endfor %}");
    assert_eq!(err.kind(), &ErrorKind::Syntax);
    assert_eq!(err.span(), Some(Span::new(16, 1, 17)));

    let err = parse_err("{% generation extra %}{% endgeneration %}");
    assert_eq!(err.kind(), &ErrorKind::Syntax);

    let err = parse_err("{% generation %}{% endif %}");
    assert_eq!(err.kind(), &ErrorKind::Syntax);

    let err = parse_err("{% if a %}1{% else %}2{% elif b %}3{% endif %}");
    assert_eq!(err.kind(), &ErrorKind::Syntax);
}

#[test]
fn invalid_call_and_macro_signatures_are_rejected() {
    assert_eq!(parse_err("{{ f(a=1, 2) }}").kind(), &ErrorKind::Syntax);
    assert_eq!(parse_err("{{ f(**kw, *a) }}").kind(), &ErrorKind::Syntax);
    assert_eq!(
        parse_err("{% macro m(a=1, b) %}{% endmacro %}").kind(),
        &ErrorKind::Syntax
    );
    assert_eq!(
        parse_err("{% call not_a_call %}{% endcall %}").kind(),
        &ErrorKind::Syntax
    );
    assert_eq!(
        parse_err("{% set a, b %}body{% endset %}").kind(),
        &ErrorKind::Syntax
    );
    assert_eq!(
        parse_err("{% for ns.x in items %}{% endfor %}").kind(),
        &ErrorKind::Syntax
    );
}
