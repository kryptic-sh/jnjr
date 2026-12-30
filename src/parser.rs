//! Iterative, depth-bounded Jinja2 parser producing a [`TemplateAst`].

mod expr;
mod target;
#[cfg(test)]
mod tests;

use crate::ast::{
    CallArg,
    Expr,
    ExprKind,
    FilterCall,
    MacroParam,
    Stmt,
    StmtKind,
    Target,
    TargetKind,
    TemplateAst,
    WithBinding,
};
use crate::error::{
    Error,
    ErrorKind,
    Span,
};
use crate::lexer::{
    Keyword,
    Token,
    TokenKind,
    WhitespaceConfig,
    tokenize,
};
use crate::limits::Limits;

/// Parser configuration options.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ParseOptions {
    /// Whether `{% generation %}...{% endgeneration %}` blocks are accepted.
    pub generation_tag: bool,
}

impl ParseOptions {
    /// Parser options with the Hugging Face `{% generation %}` tag enabled.
    #[must_use]
    pub const fn chat_template() -> Self {
        Self {
            generation_tag: true,
        }
    }
}

/// Tokenize and parse a Jinja2 template source into a [`TemplateAst`].
///
/// Enables the `{% generation %}` block tag by default; use
/// [`parse_with_options`] to control parser options explicitly.
///
/// # Errors
///
/// Returns [`ErrorKind::TemplateTooLarge`] if `source` exceeds
/// [`Limits::max_template_bytes`], [`ErrorKind::MaxDepthExceeded`] if block or
/// expression nesting reaches [`Limits::max_ast_depth`], or
/// [`ErrorKind::Syntax`] on invalid template syntax.
pub fn parse(
    source: &str,
    whitespace: WhitespaceConfig,
    limits: &Limits,
) -> Result<TemplateAst, Error> {
    parse_with_options(source, whitespace, limits, ParseOptions::chat_template())
}

/// Tokenize and parse a Jinja2 template source into a [`TemplateAst`] using
/// explicit [`ParseOptions`].
///
/// # Errors
///
/// Returns [`ErrorKind::TemplateTooLarge`] if `source` exceeds
/// [`Limits::max_template_bytes`], [`ErrorKind::MaxDepthExceeded`] if block or
/// expression nesting reaches [`Limits::max_ast_depth`], or
/// [`ErrorKind::Syntax`] on invalid template syntax.
pub fn parse_with_options(
    source: &str,
    whitespace: WhitespaceConfig,
    limits: &Limits,
    options: ParseOptions,
) -> Result<TemplateAst, Error> {
    let tokens = tokenize(source, whitespace, limits)?;
    parse_tokens_with_options(&tokens, limits, options)
}

/// Parse a pre-tokenized slice of [`Token`]s into a [`TemplateAst`].
///
/// Enables the `{% generation %}` block tag by default; use
/// [`parse_tokens_with_options`] to control parser options explicitly.
///
/// # Errors
///
/// Returns [`ErrorKind::MaxDepthExceeded`] if block or expression nesting
/// reaches [`Limits::max_ast_depth`], or [`ErrorKind::Syntax`] on invalid
/// syntax.
pub fn parse_tokens(tokens: &[Token], limits: &Limits) -> Result<TemplateAst, Error> {
    parse_tokens_with_options(tokens, limits, ParseOptions::chat_template())
}

/// Parse a pre-tokenized slice of [`Token`]s into a [`TemplateAst`] using
/// explicit [`ParseOptions`].
///
/// # Errors
///
/// Returns [`ErrorKind::MaxDepthExceeded`] if block or expression nesting
/// reaches [`Limits::max_ast_depth`], or [`ErrorKind::Syntax`] on invalid
/// syntax.
pub fn parse_tokens_with_options(
    tokens: &[Token],
    limits: &Limits,
    options: ParseOptions,
) -> Result<TemplateAst, Error> {
    let mut parser = Parser {
        tokens,
        pos: 0,
        limits,
        generation_tag: options.generation_tag,
        open_blocks: Vec::new(),
        expr_depth: 0,
        loop_depth: 0,
    };
    parser.parse_template()
}

/// Open block frame stored on the parser's explicit heap stack.
enum OpenBlock {
    If {
        span: Span,
        branches: Vec<(Expr, Vec<Stmt>)>,
        current_cond: Option<Expr>,
        current_body: Vec<Stmt>,
        else_body: Option<Vec<Stmt>>,
    },
    For {
        span: Span,
        target: Target,
        iter: Expr,
        filter: Option<Expr>,
        recursive: bool,
        body: Vec<Stmt>,
        else_body: Option<Vec<Stmt>>,
    },
    SetBlock {
        span: Span,
        target: Target,
        filters: Vec<FilterCall>,
        body: Vec<Stmt>,
    },
    Macro {
        span: Span,
        name: String,
        params: Vec<MacroParam>,
        body: Vec<Stmt>,
        saved_loop_depth: usize,
    },
    Call {
        span: Span,
        callee: Expr,
        args: Vec<CallArg>,
        caller_params: Vec<MacroParam>,
        body: Vec<Stmt>,
        saved_loop_depth: usize,
    },
    With {
        span: Span,
        bindings: Vec<WithBinding>,
        body: Vec<Stmt>,
    },
    Filter {
        span: Span,
        filters: Vec<FilterCall>,
        body: Vec<Stmt>,
    },
    Generation {
        span: Span,
        body: Vec<Stmt>,
    },
}

impl OpenBlock {
    const fn open_name(&self) -> &'static str {
        match self {
            Self::If { .. } => "if",
            Self::For { .. } => "for",
            Self::SetBlock { .. } => "set",
            Self::Macro { .. } => "macro",
            Self::Call { .. } => "call",
            Self::With { .. } => "with",
            Self::Filter { .. } => "filter",
            Self::Generation { .. } => "generation",
        }
    }

    const fn close_name(&self) -> &'static str {
        match self {
            Self::If { .. } => "endif",
            Self::For { .. } => "endfor",
            Self::SetBlock { .. } => "endset",
            Self::Macro { .. } => "endmacro",
            Self::Call { .. } => "endcall",
            Self::With { .. } => "endwith",
            Self::Filter { .. } => "endfilter",
            Self::Generation { .. } => "endgeneration",
        }
    }

    const fn span(&self) -> Span {
        match self {
            Self::If { span, .. }
            | Self::For { span, .. }
            | Self::SetBlock { span, .. }
            | Self::Macro { span, .. }
            | Self::Call { span, .. }
            | Self::With { span, .. }
            | Self::Filter { span, .. }
            | Self::Generation { span, .. } => *span,
        }
    }

    fn current_body_mut(&mut self) -> &mut Vec<Stmt> {
        match self {
            Self::If {
                current_body,
                else_body,
                ..
            } => {
                if let Some(el) = else_body {
                    el
                } else {
                    current_body
                }
            }
            Self::For {
                body, else_body, ..
            } => {
                if let Some(el) = else_body {
                    el
                } else {
                    body
                }
            }
            Self::SetBlock { body, .. }
            | Self::Macro { body, .. }
            | Self::Call { body, .. }
            | Self::With { body, .. }
            | Self::Filter { body, .. }
            | Self::Generation { body, .. } => body,
        }
    }
}

pub(crate) struct Parser<'a> {
    tokens: &'a [Token],
    pos: usize,
    limits: &'a Limits,
    generation_tag: bool,
    open_blocks: Vec<OpenBlock>,
    expr_depth: usize,
    loop_depth: usize,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<&'a Token> {
        self.tokens.get(self.pos)
    }

    fn peek_at(&self, offset: usize) -> Option<&'a Token> {
        self.tokens.get(self.pos + offset)
    }

    fn bump(&mut self) -> Option<&'a Token> {
        let tok = self.tokens.get(self.pos)?;
        self.pos += 1;
        Some(tok)
    }

    fn current_span(&self) -> Span {
        if let Some(tok) = self.peek() {
            tok.span
        } else if let Some(last) = self.tokens.last() {
            last.span
        } else {
            Span::new(0, 1, 1)
        }
    }

    fn syntax_err(&self, msg: impl Into<String>, span: Span) -> Error {
        Error::new(ErrorKind::Syntax, msg).with_span(span)
    }

    fn check_depth(&self, span: Span) -> Result<(), Error> {
        let total = self.open_blocks.len().saturating_add(self.expr_depth);
        self.limits
            .check_ast_depth(total)
            .map_err(|err| err.with_span(span))
    }

    fn enter_expr_depth(&mut self, span: Span) -> Result<(), Error> {
        self.expr_depth += 1;
        self.check_depth(span)
    }

    fn leave_expr_depth(&mut self) {
        self.expr_depth = self.expr_depth.saturating_sub(1);
    }

    fn expect_kind(&mut self, expected: &TokenKind, label: &str) -> Result<Span, Error> {
        let Some(tok) = self.peek() else {
            return Err(self.syntax_err(
                format!("unexpected end of template, expected {label}"),
                self.current_span(),
            ));
        };
        if &tok.kind == expected {
            let span = tok.span;
            self.pos += 1;
            Ok(span)
        } else {
            Err(self.syntax_err(format!("expected {label}, found {}", tok.kind), tok.span))
        }
    }

    fn expect_keyword(&mut self, kw: Keyword) -> Result<Span, Error> {
        self.expect_kind(&TokenKind::Keyword(kw), &format!("'{}'", kw.as_str()))
    }

    fn expect_block_end(&mut self) -> Result<Span, Error> {
        self.expect_kind(&TokenKind::BlockEnd, "'%}'")
    }

    fn expect_var_end(&mut self) -> Result<Span, Error> {
        self.expect_kind(&TokenKind::VarEnd, "'}}'")
    }

    fn is_keyword(&self, kw: Keyword) -> bool {
        matches!(self.peek(), Some(Token { kind: TokenKind::Keyword(k), .. }) if *k == kw)
    }

    fn eat_keyword(&mut self, kw: Keyword) -> Option<Span> {
        if self.is_keyword(kw) {
            let span = self.tokens[self.pos].span;
            self.pos += 1;
            Some(span)
        } else {
            None
        }
    }

    fn eat_kind(&mut self, kind: &TokenKind) -> Option<Span> {
        if let Some(tok) = self.peek() {
            if &tok.kind == kind {
                let span = tok.span;
                self.pos += 1;
                return Some(span);
            }
        }
        None
    }

    fn push_stmt(&mut self, root_body: &mut Vec<Stmt>, stmt: Stmt) {
        if let Some(top) = self.open_blocks.last_mut() {
            top.current_body_mut().push(stmt);
        } else {
            root_body.push(stmt);
        }
    }

    fn push_block(&mut self, block: OpenBlock) -> Result<(), Error> {
        let span = block.span();
        self.open_blocks.push(block);
        self.check_depth(span)
    }

    fn parse_template(&mut self) -> Result<TemplateAst, Error> {
        let mut root_body = Vec::new();

        while let Some(tok) = self.peek() {
            match &tok.kind {
                TokenKind::Text(text) => {
                    let span = tok.span;
                    let text = text.clone();
                    self.pos += 1;
                    self.push_stmt(&mut root_body, Stmt::new(StmtKind::Text(text), span));
                }
                TokenKind::VarStart => {
                    let start_span = tok.span;
                    self.pos += 1;
                    let expr = self.parse_tuple_or_expr()?;
                    self.expect_var_end()?;
                    self.push_stmt(
                        &mut root_body,
                        Stmt::new(StmtKind::Output(expr), start_span),
                    );
                }
                TokenKind::BlockStart => {
                    let start_span = tok.span;
                    self.pos += 1;
                    self.parse_block_tag(start_span, &mut root_body)?;
                }
                other => {
                    return Err(
                        self.syntax_err(format!("unexpected token {other} at top level"), tok.span)
                    );
                }
            }
        }

        if let Some(unclosed) = self.open_blocks.pop() {
            return Err(self.syntax_err(
                format!(
                    "unclosed '{}' block; expected '{{% {} %}}'",
                    unclosed.open_name(),
                    unclosed.close_name()
                ),
                unclosed.span(),
            ));
        }

        Ok(TemplateAst::new(root_body))
    }

    fn parse_block_tag(&mut self, tag_span: Span, root_body: &mut Vec<Stmt>) -> Result<(), Error> {
        let Some(tok) = self.bump() else {
            return Err(self.syntax_err("unexpected end of template inside '{%'", tag_span));
        };
        let kw_span = tok.span;

        match &tok.kind {
            TokenKind::Keyword(Keyword::If) => {
                let cond = self.parse_tuple_or_expr()?;
                self.expect_block_end()?;
                self.push_block(OpenBlock::If {
                    span: tag_span,
                    branches: Vec::new(),
                    current_cond: Some(cond),
                    current_body: Vec::new(),
                    else_body: None,
                })?;
            }
            TokenKind::Keyword(Keyword::Elif) => {
                let cond = self.parse_tuple_or_expr()?;
                self.expect_block_end()?;
                match self.open_blocks.last_mut() {
                    Some(OpenBlock::If {
                        branches,
                        current_cond,
                        current_body,
                        else_body,
                        ..
                    }) => {
                        if else_body.is_some() {
                            return Err(self.syntax_err("unexpected 'elif' after 'else'", kw_span));
                        }
                        let prev_cond = current_cond
                            .take()
                            .expect("if block has active condition before else");
                        let prev_body = std::mem::take(current_body);
                        branches.push((prev_cond, prev_body));
                        *current_cond = Some(cond);
                    }
                    Some(other) => {
                        let name = other.open_name();
                        return Err(self.syntax_err(
                            format!("unexpected 'elif' inside '{name}' block"),
                            kw_span,
                        ));
                    }
                    None => {
                        return Err(
                            self.syntax_err("unexpected 'elif' without matching 'if'", kw_span)
                        );
                    }
                }
            }
            TokenKind::Keyword(Keyword::Else) => {
                self.expect_block_end()?;
                match self.open_blocks.last_mut() {
                    Some(OpenBlock::If {
                        branches,
                        current_cond,
                        current_body,
                        else_body,
                        ..
                    }) => {
                        if else_body.is_some() {
                            return Err(self.syntax_err("duplicate 'else' in 'if' block", kw_span));
                        }
                        let prev_cond = current_cond
                            .take()
                            .expect("if block has active condition before else");
                        let prev_body = std::mem::take(current_body);
                        branches.push((prev_cond, prev_body));
                        *else_body = Some(Vec::new());
                    }
                    Some(OpenBlock::For { else_body, .. }) => {
                        if else_body.is_some() {
                            return Err(self.syntax_err("duplicate 'else' in 'for' block", kw_span));
                        }
                        *else_body = Some(Vec::new());
                        // `for ... else` executes outside the loop body.
                        self.loop_depth = self.loop_depth.saturating_sub(1);
                    }
                    Some(other) => {
                        let name = other.open_name();
                        return Err(self.syntax_err(
                            format!("unexpected 'else' inside '{name}' block"),
                            kw_span,
                        ));
                    }
                    None => {
                        return Err(self.syntax_err(
                            "unexpected 'else' without matching 'if' or 'for'",
                            kw_span,
                        ));
                    }
                }
            }
            TokenKind::Keyword(Keyword::EndIf) => {
                self.expect_block_end()?;
                let block = self
                    .pop_matching_block("endif", kw_span, |b| matches!(b, OpenBlock::If { .. }))?;
                if let OpenBlock::If {
                    span,
                    mut branches,
                    current_cond,
                    current_body,
                    else_body,
                } = block
                {
                    if let Some(cond) = current_cond {
                        branches.push((cond, current_body));
                    }
                    let stmt = Stmt::new(
                        StmtKind::If {
                            branches,
                            else_body: else_body.unwrap_or_default(),
                        },
                        span,
                    );
                    self.push_stmt(root_body, stmt);
                }
            }
            TokenKind::Keyword(Keyword::For) => {
                let target = self.parse_target(false)?;
                self.expect_keyword(Keyword::In)?;
                let iter = self.parse_tuple_or_expr_no_cond()?;
                let filter = if self.eat_keyword(Keyword::If).is_some() {
                    Some(self.parse_expr()?)
                } else {
                    None
                };
                let recursive = self.eat_keyword(Keyword::Recursive).is_some();
                self.expect_block_end()?;
                self.loop_depth += 1;
                self.push_block(OpenBlock::For {
                    span: tag_span,
                    target,
                    iter,
                    filter,
                    recursive,
                    body: Vec::new(),
                    else_body: None,
                })?;
            }
            TokenKind::Keyword(Keyword::EndFor) => {
                self.expect_block_end()?;
                let block = self.pop_matching_block("endfor", kw_span, |b| {
                    matches!(b, OpenBlock::For { .. })
                })?;
                if let OpenBlock::For {
                    span,
                    target,
                    iter,
                    filter,
                    recursive,
                    body,
                    else_body,
                } = block
                {
                    if else_body.is_none() {
                        self.loop_depth = self.loop_depth.saturating_sub(1);
                    }
                    let stmt = Stmt::new(
                        StmtKind::For {
                            target,
                            iter,
                            filter,
                            recursive,
                            body,
                            else_body: else_body.unwrap_or_default(),
                        },
                        span,
                    );
                    self.push_stmt(root_body, stmt);
                }
            }
            TokenKind::Keyword(Keyword::Break) => {
                self.expect_block_end()?;
                if self.loop_depth == 0 {
                    return Err(self.syntax_err("'break' outside loop", kw_span));
                }
                self.push_stmt(root_body, Stmt::new(StmtKind::Break, tag_span));
            }
            TokenKind::Keyword(Keyword::Continue) => {
                self.expect_block_end()?;
                if self.loop_depth == 0 {
                    return Err(self.syntax_err("'continue' outside loop", kw_span));
                }
                self.push_stmt(root_body, Stmt::new(StmtKind::Continue, tag_span));
            }
            TokenKind::Keyword(Keyword::Set) => {
                let target = self.parse_target(true)?;
                if self.eat_kind(&TokenKind::Assign).is_some() {
                    let value = self.parse_tuple_or_expr()?;
                    self.expect_block_end()?;
                    self.push_stmt(
                        root_body,
                        Stmt::new(StmtKind::Set { target, value }, tag_span),
                    );
                } else {
                    if matches!(target.kind, TargetKind::Tuple(_)) {
                        return Err(self.syntax_err(
                            "block 'set' cannot unpack into a tuple target",
                            target.span,
                        ));
                    }
                    let mut filters = Vec::new();
                    while self.eat_kind(&TokenKind::Pipe).is_some() {
                        filters.push(self.parse_filter_call()?);
                    }
                    self.expect_block_end()?;
                    self.push_block(OpenBlock::SetBlock {
                        span: tag_span,
                        target,
                        filters,
                        body: Vec::new(),
                    })?;
                }
            }
            TokenKind::Keyword(Keyword::EndSet) => {
                self.expect_block_end()?;
                let block = self.pop_matching_block("endset", kw_span, |b| {
                    matches!(b, OpenBlock::SetBlock { .. })
                })?;
                if let OpenBlock::SetBlock {
                    span,
                    target,
                    filters,
                    body,
                } = block
                {
                    let stmt = Stmt::new(
                        StmtKind::SetBlock {
                            target,
                            filters,
                            body,
                        },
                        span,
                    );
                    self.push_stmt(root_body, stmt);
                }
            }
            TokenKind::Keyword(Keyword::Macro) => {
                let (name, _) = self.expect_var_name("macro name")?;
                let params = self.parse_macro_params()?;
                self.expect_block_end()?;
                let saved_loop_depth = self.loop_depth;
                self.loop_depth = 0;
                self.push_block(OpenBlock::Macro {
                    span: tag_span,
                    name,
                    params,
                    body: Vec::new(),
                    saved_loop_depth,
                })?;
            }
            TokenKind::Keyword(Keyword::EndMacro) => {
                self.expect_block_end()?;
                let block = self.pop_matching_block("endmacro", kw_span, |b| {
                    matches!(b, OpenBlock::Macro { .. })
                })?;
                if let OpenBlock::Macro {
                    span,
                    name,
                    params,
                    body,
                    saved_loop_depth,
                } = block
                {
                    self.loop_depth = saved_loop_depth;
                    let stmt = Stmt::new(StmtKind::Macro { name, params, body }, span);
                    self.push_stmt(root_body, stmt);
                }
            }
            TokenKind::Keyword(Keyword::Call) => {
                let caller_params = if matches!(
                    self.peek(),
                    Some(Token {
                        kind: TokenKind::LParen,
                        ..
                    })
                ) {
                    self.parse_macro_params()?
                } else {
                    Vec::new()
                };
                let call_expr = self.parse_expr()?;
                let call_span = call_expr.span;
                let ExprKind::Call { callee, args } = call_expr.into_kind() else {
                    return Err(
                        self.syntax_err("expected a call expression in 'call' block", call_span)
                    );
                };
                self.expect_block_end()?;
                let saved_loop_depth = self.loop_depth;
                self.loop_depth = 0;
                self.push_block(OpenBlock::Call {
                    span: tag_span,
                    callee: *callee,
                    args,
                    caller_params,
                    body: Vec::new(),
                    saved_loop_depth,
                })?;
            }
            TokenKind::Keyword(Keyword::EndCall) => {
                self.expect_block_end()?;
                let block = self.pop_matching_block("endcall", kw_span, |b| {
                    matches!(b, OpenBlock::Call { .. })
                })?;
                if let OpenBlock::Call {
                    span,
                    callee,
                    args,
                    caller_params,
                    body,
                    saved_loop_depth,
                } = block
                {
                    self.loop_depth = saved_loop_depth;
                    let stmt = Stmt::new(
                        StmtKind::Call {
                            callee,
                            args,
                            caller_params,
                            body,
                        },
                        span,
                    );
                    self.push_stmt(root_body, stmt);
                }
            }
            TokenKind::Keyword(Keyword::With) => {
                let mut bindings = Vec::new();
                while !matches!(
                    self.peek(),
                    Some(Token {
                        kind: TokenKind::BlockEnd,
                        ..
                    })
                ) {
                    let (name, span) = self.expect_var_name("variable name in 'with'")?;
                    self.expect_kind(&TokenKind::Assign, "'='")?;
                    let value = self.parse_expr()?;
                    bindings.push(WithBinding { name, value, span });
                    if self.eat_kind(&TokenKind::Comma).is_none() {
                        break;
                    }
                }
                self.expect_block_end()?;
                self.push_block(OpenBlock::With {
                    span: tag_span,
                    bindings,
                    body: Vec::new(),
                })?;
            }
            TokenKind::Keyword(Keyword::EndWith) => {
                self.expect_block_end()?;
                let block = self.pop_matching_block("endwith", kw_span, |b| {
                    matches!(b, OpenBlock::With { .. })
                })?;
                if let OpenBlock::With {
                    span,
                    bindings,
                    body,
                } = block
                {
                    let stmt = Stmt::new(StmtKind::With { bindings, body }, span);
                    self.push_stmt(root_body, stmt);
                }
            }
            TokenKind::Keyword(Keyword::Filter) => {
                let mut filters = vec![self.parse_filter_call()?];
                while self.eat_kind(&TokenKind::Pipe).is_some() {
                    filters.push(self.parse_filter_call()?);
                }
                self.expect_block_end()?;
                self.push_block(OpenBlock::Filter {
                    span: tag_span,
                    filters,
                    body: Vec::new(),
                })?;
            }
            TokenKind::Keyword(Keyword::EndFilter) => {
                self.expect_block_end()?;
                let block = self.pop_matching_block("endfilter", kw_span, |b| {
                    matches!(b, OpenBlock::Filter { .. })
                })?;
                if let OpenBlock::Filter {
                    span,
                    filters,
                    body,
                } = block
                {
                    let stmt = Stmt::new(StmtKind::Filter { filters, body }, span);
                    self.push_stmt(root_body, stmt);
                }
            }
            TokenKind::Ident(ident) if ident == "do" => {
                let expr = self.parse_tuple_or_expr()?;
                self.expect_block_end()?;
                self.push_stmt(root_body, Stmt::new(StmtKind::Do(expr), tag_span));
            }
            TokenKind::Keyword(Keyword::Generation) => {
                if !self.generation_tag {
                    return Err(self.syntax_err(
                        "unknown tag 'generation' (enable with Environment::set_generation_tag(true))",
                        kw_span,
                    ));
                }
                self.expect_block_end()?;
                self.push_block(OpenBlock::Generation {
                    span: tag_span,
                    body: Vec::new(),
                })?;
            }
            TokenKind::Keyword(Keyword::EndGeneration) => {
                if !self.generation_tag {
                    return Err(self.syntax_err(
                        "unknown tag 'endgeneration' (enable with Environment::set_generation_tag(true))",
                        kw_span,
                    ));
                }
                self.expect_block_end()?;
                let block = self.pop_matching_block("endgeneration", kw_span, |b| {
                    matches!(b, OpenBlock::Generation { .. })
                })?;
                if let OpenBlock::Generation { span, body } = block {
                    let stmt = Stmt::new(StmtKind::Generation { body }, span);
                    self.push_stmt(root_body, stmt);
                }
            }
            other => {
                return Err(self.syntax_err(format!("unknown block tag {other}"), kw_span));
            }
        }

        Ok(())
    }

    fn pop_matching_block<F>(
        &mut self,
        end_tag: &str,
        span: Span,
        matches_expected: F,
    ) -> Result<OpenBlock, Error>
    where
        F: FnOnce(&OpenBlock) -> bool,
    {
        let Some(top) = self.open_blocks.last() else {
            return Err(self.syntax_err(
                format!("unexpected '{end_tag}' without matching opening tag"),
                span,
            ));
        };
        if !matches_expected(top) {
            return Err(self.syntax_err(
                format!(
                    "unexpected '{end_tag}'; expected '{}' to close '{}'",
                    top.close_name(),
                    top.open_name()
                ),
                span,
            ));
        }
        Ok(self
            .open_blocks
            .pop()
            .expect("open_blocks.last() verified above"))
    }

    fn parse_macro_params(&mut self) -> Result<Vec<MacroParam>, Error> {
        let lparen_span = self.expect_kind(&TokenKind::LParen, "'('")?;
        self.enter_expr_depth(lparen_span)?;
        let res = self.parse_macro_params_inner();
        self.leave_expr_depth();
        res
    }

    fn parse_macro_params_inner(&mut self) -> Result<Vec<MacroParam>, Error> {
        let mut params = Vec::new();
        let mut saw_default = false;

        while !matches!(
            self.peek(),
            Some(Token {
                kind: TokenKind::RParen,
                ..
            })
        ) {
            let (name, span) = self.expect_var_name("parameter name")?;
            let default = if self.eat_kind(&TokenKind::Assign).is_some() {
                saw_default = true;
                Some(self.parse_expr()?)
            } else {
                if saw_default {
                    return Err(
                        self.syntax_err("non-default parameter follows default parameter", span)
                    );
                }
                None
            };
            params.push(MacroParam {
                name,
                default,
                span,
            });
            if self.eat_kind(&TokenKind::Comma).is_none() {
                break;
            }
        }

        self.expect_kind(&TokenKind::RParen, "')'")?;
        Ok(params)
    }

    fn parse_filter_call(&mut self) -> Result<FilterCall, Error> {
        let (name, span) = self.expect_any_name("filter name")?;
        let args = if matches!(
            self.peek(),
            Some(Token {
                kind: TokenKind::LParen,
                ..
            })
        ) {
            self.parse_call_args()?
        } else {
            Vec::new()
        };
        Ok(FilterCall { name, args, span })
    }
}
