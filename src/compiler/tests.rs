use super::*;
use crate::ast::{
    Stmt,
    StmtKind,
    TemplateAst,
};
use crate::error::Span;
use crate::lexer::WhitespaceConfig;
use crate::limits::Limits;

#[test]
fn compiled_template_is_send_and_sync() {
    fn require_send_sync<T: Send + Sync>() {}
    require_send_sync::<CompiledTemplate>();
}

#[test]
fn compiler_rejects_break_and_continue_outside_loop() {
    let limits = Limits::default();
    let break_ast = TemplateAst::new(vec![Stmt::new(StmtKind::Break, Span::new(0, 1, 1))]);
    assert_eq!(
        compile(&break_ast, &limits).unwrap_err().kind(),
        &ErrorKind::Syntax
    );

    let cont_ast = TemplateAst::new(vec![Stmt::new(StmtKind::Continue, Span::new(0, 1, 1))]);
    assert_eq!(
        compile(&cont_ast, &limits).unwrap_err().kind(),
        &ErrorKind::Syntax
    );

    // `break` inside a macro nested inside a `for` loop is also rejected.
    let err = compile_source(
        "{% for x in [1] %}{% macro m() %}{% break %}{% endmacro %}{% endfor %}",
        WhitespaceConfig::default(),
        &limits,
    )
    .unwrap_err();
    assert_eq!(err.kind(), &ErrorKind::Syntax);
}

#[test]
fn compiler_handles_deep_flat_operator_and_unary_chains_iteratively() {
    let limits = Limits::default();
    let mut add_chain = String::from("{{ 1");
    for _ in 0..4000 {
        add_chain.push_str(" + 1");
    }
    add_chain.push_str(" }}");
    let compiled = compile_source(&add_chain, WhitespaceConfig::default(), &limits).unwrap();
    assert!(!compiled.main_chunk().code.is_empty());

    let mut neg_chain = String::from("{{ ");
    for _ in 0..4000 {
        neg_chain.push('-');
    }
    neg_chain.push_str("1 }}");
    let compiled = compile_source(&neg_chain, WhitespaceConfig::default(), &limits).unwrap();
    assert!(!compiled.main_chunk().code.is_empty());
}
