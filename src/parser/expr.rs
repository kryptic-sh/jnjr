//! Iterative, depth-bounded Pratt expression parser for Jinja2.
//!
//! All delimiter nesting (`(...)`, `[...]`, `{...}`, subscripts, slices, calls)
//! and operator precedence chains use explicit heap stacks so adversarial inputs
//! never overflow the Rust call stack, even on small debug thread stacks.

mod reduce;

use crate::ast::{
    BinOp,
    CallArg,
    CmpOp,
    Const,
    Expr,
    ExprKind,
    UnaryOp,
};
use crate::error::{
    Error,
    Span,
};
use crate::lexer::{
    Keyword,
    Token,
    TokenKind,
};

use super::Parser;

/// Binding powers for the Pratt expression parser.
///
/// Precedence from loosest to tightest:
/// 1. Inline conditional (`a if cond else b`)
/// 2. `or`
/// 3. `and`
/// 4. `not` (prefix)
/// 5. Comparisons (`==`, `!=`, `<`, `<=`, `>`, `>=`, `in`, `not in`, `is`, `is not`)
/// 6. `~` (string concatenation)
/// 7. `+`, `-`
/// 8. `*`, `/`, `//`, `%`
/// 9. `|` (filter; looser than unary `+`/`-` so `-1 | abs == (-1) | abs`)
/// 10. Unary `+`, `-` (prefix; looser than `**` on the left, allowed on the right of `**`)
/// 11. `**` (right-associative)
/// 12. Postfix (`.attr`, `.0`, `[idx]`, `[start:stop:step]`, `(args)`)
const BP_OR: u8 = 2;
const BP_AND: u8 = 4;
const BP_NOT: u8 = 6;
pub(super) const BP_COMPARE: u8 = 7;
const BP_CONCAT: u8 = 8;
const BP_ADD: u8 = 10;
const BP_MUL: u8 = 12;
const BP_FILTER: u8 = 14;
const BP_UNARY: u8 = 16;
pub(super) const BP_POW_LEFT: u8 = 18;
const BP_POSTFIX: u8 = 20;

/// Keywords that cannot be used as bare variable names in expressions or targets.
///
/// Statement-only keywords (`call`, `filter`, `set`, `macro`, `with`, `for`,
/// `generation`, `recursive`, `raw`, `break`, `continue`, `elif`, `end*`) are
/// valid variable names in Jinja2 templates (e.g. `{% for call in tool_calls %}`).
const fn is_expr_reserved(kw: Keyword) -> bool {
    matches!(
        kw,
        Keyword::And
            | Keyword::Or
            | Keyword::Not
            | Keyword::In
            | Keyword::Is
            | Keyword::If
            | Keyword::Else
            | Keyword::True
            | Keyword::PyTrue
            | Keyword::False
            | Keyword::PyFalse
            | Keyword::None
            | Keyword::PyNone
    )
}

/// What kind of call owns a [`Frame::CallArg`] frame.
pub(super) enum CallKind {
    Call {
        callee: Expr,
        call_span: Span,
    },
    Filter {
        expr: Expr,
        name: String,
        pipe_span: Span,
    },
    Test {
        expr: Expr,
        name: String,
        negated: bool,
        is_span: Span,
    },
}

/// Which argument form is currently being parsed inside a call argument list.
pub(super) enum PendingArg {
    Positional,
    Keyword { name: String, span: Span },
    StarArgs,
    KwArgs,
}

/// One base operand and any unary `+`/`-` operators guarding the right-hand
/// exponent in a right-associative `**` chain.
pub(super) struct PowLink {
    pub(super) base: Expr,
    pub(super) op_span: Span,
    pub(super) rhs_unaries: Vec<(UnaryOp, Span)>,
}

/// Suspended outer expression frame on the explicit heap stack.
pub(super) enum Frame {
    /// Prefix unary run (`not ...` or `+-...`) waiting for its operand.
    Unary {
        ops: Vec<(UnaryOp, Span)>,
        resume_bp: u8,
    },
    /// Left-associative binary operator waiting for its right-hand side.
    Binary {
        left: Expr,
        op: BinOp,
        op_span: Span,
        resume_bp: u8,
    },
    /// Right-associative `**` chain waiting for the next exponent.
    Pow { chain: Vec<PowLink>, resume_bp: u8 },
    /// Comparison chain (`0 < x <= 10`) waiting for the next right-hand side.
    Compare {
        left: Expr,
        ops: Vec<(CmpOp, Expr)>,
        pending_op: CmpOp,
        resume_bp: u8,
    },
    /// Bare argument after `expr is [not] name`.
    TestBareArg {
        expr: Expr,
        name: String,
        negated: bool,
        is_span: Span,
        resume_bp: u8,
    },
    /// Inline conditional `then_expr if <cond> [else ...]` waiting for `<cond>`.
    CondIf {
        then_expr: Expr,
        chain: Vec<(Expr, Expr, Span)>,
        if_span: Span,
    },
    /// Inline conditional `... else <next>` waiting for `<next>`.
    CondElse { chain: Vec<(Expr, Expr, Span)> },
    /// Bare comma-separated tuple (`a, b`).
    Tuple {
        items: Vec<Expr>,
        start_span: Span,
        allow_cond: bool,
    },
    /// Parenthesized grouping `(a)` or tuple `(a, b)`.
    Paren {
        open_span: Span,
        items: Vec<Expr>,
        is_tuple: bool,
        resume_bp: u8,
    },
    /// List literal `[a, b]`.
    List {
        open_span: Span,
        items: Vec<Expr>,
        resume_bp: u8,
    },
    /// Dictionary literal waiting for a key expression.
    DictKey {
        open_span: Span,
        entries: Vec<(Expr, Expr)>,
        resume_bp: u8,
    },
    /// Dictionary literal waiting for a value expression after `:`.
    DictVal {
        open_span: Span,
        entries: Vec<(Expr, Expr)>,
        key: Expr,
        resume_bp: u8,
    },
    /// Subscript `target[<first>...]` waiting for its first expression.
    SubscriptFirst {
        target: Expr,
        open_span: Span,
        resume_bp: u8,
    },
    /// Tuple subscript `target[a, b, ...]` waiting for the next element.
    SubscriptTuple {
        target: Expr,
        open_span: Span,
        items: Vec<Expr>,
        resume_bp: u8,
    },
    /// Slice `target[start:<stop>...]` waiting for `<stop>`.
    SliceStop {
        target: Expr,
        open_span: Span,
        start: Option<Box<Expr>>,
        resume_bp: u8,
    },
    /// Slice `target[start:stop:<step>]` waiting for `<step>`.
    SliceStep {
        target: Expr,
        open_span: Span,
        start: Option<Box<Expr>>,
        stop: Option<Box<Expr>>,
        resume_bp: u8,
    },
    /// Function, filter, or test call argument list waiting for an argument value.
    CallArg {
        kind: CallKind,
        args: Vec<CallArg>,
        pending: PendingArg,
        saw_keyword: bool,
        saw_kwargs: bool,
        resume_bp: u8,
    },
}

/// What the iterative expression machine needs to do next.
pub(super) enum Step {
    NeedExpr { min_bp: u8 },
    HaveExpr { val: Expr, min_bp: u8 },
}

impl Parser<'_> {
    /// Expect any identifier or keyword token as a name (attribute, filter, test, kwarg).
    pub(super) fn expect_any_name(&mut self, label: &str) -> Result<(String, Span), Error> {
        let Some(tok) = self.peek() else {
            return Err(self.syntax_err(
                format!("unexpected end of template, expected {label}"),
                self.current_span(),
            ));
        };
        let Some(name) = tok.kind.as_name() else {
            return Err(self.syntax_err(format!("expected {label}, found {}", tok.kind), tok.span));
        };
        let owned = name.to_owned();
        let span = tok.span;
        self.pos += 1;
        Ok((owned, span))
    }

    /// Expect a variable name (identifier or non-expression-reserved keyword).
    pub(super) fn expect_var_name(&mut self, label: &str) -> Result<(String, Span), Error> {
        let Some(tok) = self.peek() else {
            return Err(self.syntax_err(
                format!("unexpected end of template, expected {label}"),
                self.current_span(),
            ));
        };
        match &tok.kind {
            TokenKind::Ident(s) => {
                let name = s.clone();
                let span = tok.span;
                self.pos += 1;
                Ok((name, span))
            }
            TokenKind::Keyword(kw) if !is_expr_reserved(*kw) => {
                let name = kw.as_str().to_owned();
                let span = tok.span;
                self.pos += 1;
                Ok((name, span))
            }
            other => Err(self.syntax_err(format!("expected {label}, found {other}"), tok.span)),
        }
    }

    /// Parse a single expression (including inline `a if c else b`).
    pub(super) fn parse_expr(&mut self) -> Result<Expr, Error> {
        self.parse_expr_iter(true, false)
    }

    /// Parse an expression or bare comma-separated tuple (allowing inline `if`/`else`).
    pub(super) fn parse_tuple_or_expr(&mut self) -> Result<Expr, Error> {
        self.parse_expr_iter(true, true)
    }

    /// Parse an expression or bare comma-separated tuple without inline `if`/`else`
    /// (used for `{% for x in <iter> if <filter> %}`).
    pub(super) fn parse_tuple_or_expr_no_cond(&mut self) -> Result<Expr, Error> {
        self.parse_expr_iter(false, true)
    }

    /// Parse a parenthesized call argument list `(a, b=1, *args, **kwargs)`.
    ///
    /// Used by statement-level `{% filter name(...) %}` and `{% set x | name(...) %}`.
    pub(super) fn parse_call_args(&mut self) -> Result<Vec<CallArg>, Error> {
        let open_span = self.expect_kind(&TokenKind::LParen, "'('")?;
        self.enter_expr_depth(open_span)?;
        let res = self.parse_call_args_inner();
        self.leave_expr_depth();
        res
    }

    fn parse_call_args_inner(&mut self) -> Result<Vec<CallArg>, Error> {
        let mut args = Vec::new();
        let mut saw_keyword = false;
        let mut saw_kwargs = false;

        while !matches!(
            self.peek(),
            Some(Token {
                kind: TokenKind::RParen,
                ..
            })
        ) {
            let (pending, next_kw, next_kwargs) =
                self.parse_call_arg_prefix(saw_keyword, saw_kwargs)?;
            let expr = self.parse_expr()?;
            args.push(finish_call_arg(pending, expr));
            saw_keyword = next_kw;
            saw_kwargs = next_kwargs;
            if self.eat_kind(&TokenKind::Comma).is_none() {
                break;
            }
        }

        self.expect_kind(&TokenKind::RParen, "')'")?;
        Ok(args)
    }

    pub(super) fn parse_call_arg_prefix(
        &mut self,
        saw_keyword: bool,
        saw_kwargs: bool,
    ) -> Result<(PendingArg, bool, bool), Error> {
        let tok_span = self.current_span();
        if self.eat_kind(&TokenKind::DoubleStar).is_some() {
            Ok((PendingArg::KwArgs, saw_keyword, true))
        } else if self.eat_kind(&TokenKind::Star).is_some() {
            if saw_kwargs {
                return Err(self.syntax_err(
                    "iterable unpacking cannot follow keyword argument unpacking",
                    tok_span,
                ));
            }
            Ok((PendingArg::StarArgs, saw_keyword, saw_kwargs))
        } else if self.is_keyword_arg_start() {
            let (name, span) = self.expect_any_name("keyword argument name")?;
            self.expect_kind(&TokenKind::Assign, "'='")?;
            Ok((PendingArg::Keyword { name, span }, true, saw_kwargs))
        } else {
            if saw_keyword || saw_kwargs {
                return Err(
                    self.syntax_err("positional argument follows keyword argument", tok_span)
                );
            }
            Ok((PendingArg::Positional, saw_keyword, saw_kwargs))
        }
    }

    /// Fully iterative expression parser using an explicit heap frame stack.
    fn parse_expr_iter(
        &mut self,
        root_allow_cond: bool,
        root_allow_tuple: bool,
    ) -> Result<Expr, Error> {
        let base_depth = self.expr_depth;
        let result = self.run_expr_machine(root_allow_cond, root_allow_tuple);
        self.expr_depth = base_depth;
        result
    }

    fn run_expr_machine(
        &mut self,
        root_allow_cond: bool,
        root_allow_tuple: bool,
    ) -> Result<Expr, Error> {
        let mut stack: Vec<Frame> = Vec::new();
        let mut step = Step::NeedExpr { min_bp: 0 };

        loop {
            step = match step {
                Step::NeedExpr { min_bp } => self.step_need_expr(&mut stack, min_bp)?,
                Step::HaveExpr { val, min_bp } => {
                    self.step_have_expr(&mut stack, val, min_bp, root_allow_cond, root_allow_tuple)?
                }
            };
            if let Step::HaveExpr { val, min_bp } = step {
                if stack.is_empty()
                    && !self.can_continue_infix(min_bp)
                    && !(root_allow_cond && self.is_keyword(Keyword::If))
                    && !(root_allow_tuple
                        && matches!(
                            self.peek(),
                            Some(Token {
                                kind: TokenKind::Comma,
                                ..
                            })
                        ))
                {
                    return Ok(val);
                }
                step = Step::HaveExpr { val, min_bp };
            }
        }
    }

    fn step_need_expr(&mut self, stack: &mut Vec<Frame>, min_bp: u8) -> Result<Step, Error> {
        // Prefix `not` run (only allowed when `min_bp <= BP_NOT`).
        if min_bp <= BP_NOT && self.is_keyword(Keyword::Not) {
            let mut ops = Vec::new();
            while let Some(span) = self.eat_keyword(Keyword::Not) {
                ops.push((UnaryOp::Not, span));
            }
            stack.push(Frame::Unary {
                ops,
                resume_bp: min_bp,
            });
            return Ok(Step::NeedExpr { min_bp: BP_NOT });
        }

        // Prefix `+` / `-` run (only allowed when `min_bp <= BP_UNARY`;
        // right-hand unary ops after `**` are collected via `collect_unary_pm`).
        if min_bp <= BP_UNARY
            && matches!(
                self.peek(),
                Some(Token {
                    kind: TokenKind::Minus | TokenKind::Plus,
                    ..
                })
            )
        {
            let ops = self.collect_unary_pm();
            stack.push(Frame::Unary {
                ops,
                resume_bp: min_bp,
            });
            return Ok(Step::NeedExpr { min_bp: BP_UNARY });
        }

        let Some(tok) = self.peek() else {
            return Err(self.syntax_err("unexpected end of expression", self.current_span()));
        };
        let span = tok.span;

        match &tok.kind {
            TokenKind::Int(n) => {
                let val = *n;
                self.pos += 1;
                Ok(Step::HaveExpr {
                    val: Expr::new(ExprKind::Const(Const::Int(val)), span),
                    min_bp,
                })
            }
            TokenKind::Float(n) => {
                let val = *n;
                self.pos += 1;
                Ok(Step::HaveExpr {
                    val: Expr::new(ExprKind::Const(Const::Float(val)), span),
                    min_bp,
                })
            }
            TokenKind::Str(s) => {
                let val = s.clone();
                self.pos += 1;
                Ok(Step::HaveExpr {
                    val: Expr::new(ExprKind::Const(Const::Str(val)), span),
                    min_bp,
                })
            }
            TokenKind::Keyword(kw) if kw.as_bool().is_some() => {
                let b = kw.as_bool().expect("checked is_some");
                self.pos += 1;
                Ok(Step::HaveExpr {
                    val: Expr::new(ExprKind::Const(Const::Bool(b)), span),
                    min_bp,
                })
            }
            TokenKind::Keyword(kw) if kw.is_none() => {
                self.pos += 1;
                Ok(Step::HaveExpr {
                    val: Expr::new(ExprKind::Const(Const::None), span),
                    min_bp,
                })
            }
            TokenKind::Ident(name) => {
                let name = name.clone();
                self.pos += 1;
                Ok(Step::HaveExpr {
                    val: Expr::new(ExprKind::Var(name), span),
                    min_bp,
                })
            }
            TokenKind::Keyword(kw) if !is_expr_reserved(*kw) => {
                let name = kw.as_str().to_owned();
                self.pos += 1;
                Ok(Step::HaveExpr {
                    val: Expr::new(ExprKind::Var(name), span),
                    min_bp,
                })
            }
            TokenKind::LParen => {
                self.pos += 1;
                self.enter_expr_depth(span)?;
                if self.eat_kind(&TokenKind::RParen).is_some() {
                    self.leave_expr_depth();
                    return Ok(Step::HaveExpr {
                        val: Expr::new(ExprKind::Tuple(Vec::new()), span),
                        min_bp,
                    });
                }
                stack.push(Frame::Paren {
                    open_span: span,
                    items: Vec::new(),
                    is_tuple: false,
                    resume_bp: min_bp,
                });
                Ok(Step::NeedExpr { min_bp: 0 })
            }
            TokenKind::LBracket => {
                self.pos += 1;
                self.enter_expr_depth(span)?;
                if self.eat_kind(&TokenKind::RBracket).is_some() {
                    self.leave_expr_depth();
                    return Ok(Step::HaveExpr {
                        val: Expr::new(ExprKind::List(Vec::new()), span),
                        min_bp,
                    });
                }
                stack.push(Frame::List {
                    open_span: span,
                    items: Vec::new(),
                    resume_bp: min_bp,
                });
                Ok(Step::NeedExpr { min_bp: 0 })
            }
            TokenKind::LBrace => {
                self.pos += 1;
                self.enter_expr_depth(span)?;
                if self.eat_kind(&TokenKind::RBrace).is_some() {
                    self.leave_expr_depth();
                    return Ok(Step::HaveExpr {
                        val: Expr::new(ExprKind::Dict(Vec::new()), span),
                        min_bp,
                    });
                }
                stack.push(Frame::DictKey {
                    open_span: span,
                    entries: Vec::new(),
                    resume_bp: min_bp,
                });
                Ok(Step::NeedExpr { min_bp: 0 })
            }
            other => Err(self.syntax_err(format!("unexpected token {other} in expression"), span)),
        }
    }

    fn step_have_expr(
        &mut self,
        stack: &mut Vec<Frame>,
        mut val: Expr,
        min_bp: u8,
        root_allow_cond: bool,
        root_allow_tuple: bool,
    ) -> Result<Step, Error> {
        if let Some(tok) = self.peek() {
            // Postfix operators: `.attr`, `.0`, `[idx]`, `[start:stop:step]`, `(args)`.
            if BP_POSTFIX >= min_bp {
                match tok.kind {
                    TokenKind::Dot => {
                        let dot_span = tok.span;
                        self.pos += 1;
                        val = self.parse_dot_access(val, dot_span)?;
                        return Ok(Step::HaveExpr { val, min_bp });
                    }
                    TokenKind::LBracket => {
                        let open_span = tok.span;
                        self.pos += 1;
                        self.enter_expr_depth(open_span)?;
                        if matches!(
                            self.peek(),
                            Some(Token {
                                kind: TokenKind::RBracket,
                                ..
                            })
                        ) {
                            return Err(self.syntax_err("empty subscript '[]'", open_span));
                        }
                        if self.eat_kind(&TokenKind::Colon).is_some() {
                            return self.start_slice_stop(stack, val, open_span, None, min_bp);
                        }
                        stack.push(Frame::SubscriptFirst {
                            target: val,
                            open_span,
                            resume_bp: min_bp,
                        });
                        return Ok(Step::NeedExpr { min_bp: 0 });
                    }
                    TokenKind::LParen => {
                        let call_span = val.span;
                        return self.start_call(
                            stack,
                            CallKind::Call {
                                callee: val,
                                call_span,
                            },
                            min_bp,
                        );
                    }
                    _ => {}
                }
            }

            // Exponentiation `**` (right-associative).
            if BP_POW_LEFT >= min_bp && tok.kind == TokenKind::DoubleStar {
                let op_span = tok.span;
                self.pos += 1;
                let rhs_unaries = self.collect_unary_pm();
                stack.push(Frame::Pow {
                    chain: vec![PowLink {
                        base: val,
                        op_span,
                        rhs_unaries,
                    }],
                    resume_bp: min_bp,
                });
                return Ok(Step::NeedExpr {
                    min_bp: BP_POW_LEFT + 1,
                });
            }

            // Filter operator: `expr | name[(args)]`.
            if BP_FILTER >= min_bp && tok.kind == TokenKind::Pipe {
                let pipe_span = tok.span;
                self.pos += 1;
                let (name, _) = self.expect_any_name("filter name")?;
                if matches!(
                    self.peek(),
                    Some(Token {
                        kind: TokenKind::LParen,
                        ..
                    })
                ) {
                    return self.start_call(
                        stack,
                        CallKind::Filter {
                            expr: val,
                            name,
                            pipe_span,
                        },
                        min_bp,
                    );
                }
                val = Expr::new(
                    ExprKind::Filter {
                        expr: Box::new(val),
                        name,
                        args: Vec::new(),
                    },
                    pipe_span,
                );
                return Ok(Step::HaveExpr { val, min_bp });
            }

            // Comparisons and `is` / `is not` tests.
            if BP_COMPARE >= min_bp {
                if tok.kind == TokenKind::Keyword(Keyword::Is) {
                    return self.start_test_expr(stack, val, min_bp);
                }
                if let Some((cmp_op, consume)) = self.peek_cmp_op() {
                    self.pos += consume;
                    stack.push(Frame::Compare {
                        left: val,
                        ops: Vec::new(),
                        pending_op: cmp_op,
                        resume_bp: min_bp,
                    });
                    return Ok(Step::NeedExpr {
                        min_bp: BP_COMPARE + 1,
                    });
                }
            }

            // Left-associative binary operators.
            if let Some((op, l_bp, r_bp)) = infix_bin_op(&tok.kind) {
                if l_bp >= min_bp {
                    let op_span = tok.span;
                    self.pos += 1;
                    stack.push(Frame::Binary {
                        left: val,
                        op,
                        op_span,
                        resume_bp: min_bp,
                    });
                    return Ok(Step::NeedExpr { min_bp: r_bp });
                }
            }
        }

        // Inline conditional `a if cond [else b]` when allowed at this frame level.
        let allow_cond = frame_allows_cond(stack.last(), root_allow_cond);
        if allow_cond && min_bp == 0 {
            if let Some(if_span) = self.eat_keyword(Keyword::If) {
                stack.push(Frame::CondIf {
                    then_expr: val,
                    chain: Vec::new(),
                    if_span,
                });
                return Ok(Step::NeedExpr { min_bp: 0 });
            }
        }

        // Reduce into the top frame (or handle root bare tuple).
        let Some(frame) = stack.pop() else {
            if root_allow_tuple && self.eat_kind(&TokenKind::Comma).is_some() {
                let start_span = val.span;
                if self.is_bare_tuple_terminator() {
                    return Ok(Step::HaveExpr {
                        val: Expr::new(ExprKind::Tuple(vec![val]), start_span),
                        min_bp: 0,
                    });
                }
                stack.push(Frame::Tuple {
                    items: vec![val],
                    start_span,
                    allow_cond: root_allow_cond,
                });
                return Ok(Step::NeedExpr { min_bp: 0 });
            }
            return Ok(Step::HaveExpr { val, min_bp });
        };

        self.reduce_frame(stack, frame, val)
    }

    fn start_call(
        &mut self,
        stack: &mut Vec<Frame>,
        kind: CallKind,
        resume_bp: u8,
    ) -> Result<Step, Error> {
        let open_span = self.expect_kind(&TokenKind::LParen, "'('")?;
        self.enter_expr_depth(open_span)?;
        if self.eat_kind(&TokenKind::RParen).is_some() {
            self.leave_expr_depth();
            return Ok(Step::HaveExpr {
                val: finish_call_kind(kind, Vec::new()),
                min_bp: resume_bp,
            });
        }
        let (pending, saw_keyword, saw_kwargs) = self.parse_call_arg_prefix(false, false)?;
        stack.push(Frame::CallArg {
            kind,
            args: Vec::new(),
            pending,
            saw_keyword,
            saw_kwargs,
            resume_bp,
        });
        Ok(Step::NeedExpr { min_bp: 0 })
    }

    pub(super) fn start_slice_stop(
        &mut self,
        stack: &mut Vec<Frame>,
        target: Expr,
        open_span: Span,
        start: Option<Box<Expr>>,
        resume_bp: u8,
    ) -> Result<Step, Error> {
        if matches!(
            self.peek(),
            Some(Token {
                kind: TokenKind::Colon | TokenKind::RBracket,
                ..
            })
        ) {
            return self.finish_slice_after_stop(stack, target, open_span, start, None, resume_bp);
        }
        stack.push(Frame::SliceStop {
            target,
            open_span,
            start,
            resume_bp,
        });
        Ok(Step::NeedExpr { min_bp: 0 })
    }

    pub(super) fn finish_slice_after_stop(
        &mut self,
        stack: &mut Vec<Frame>,
        target: Expr,
        open_span: Span,
        start: Option<Box<Expr>>,
        stop: Option<Box<Expr>>,
        resume_bp: u8,
    ) -> Result<Step, Error> {
        if self.eat_kind(&TokenKind::Colon).is_some() {
            if self.eat_kind(&TokenKind::RBracket).is_some() {
                self.leave_expr_depth();
                return Ok(Step::HaveExpr {
                    val: Expr::new(
                        ExprKind::Slice {
                            expr: Box::new(target),
                            start,
                            stop,
                            step: None,
                        },
                        open_span,
                    ),
                    min_bp: resume_bp,
                });
            }
            stack.push(Frame::SliceStep {
                target,
                open_span,
                start,
                stop,
                resume_bp,
            });
            return Ok(Step::NeedExpr { min_bp: 0 });
        }
        self.expect_kind(&TokenKind::RBracket, "']'")?;
        self.leave_expr_depth();
        Ok(Step::HaveExpr {
            val: Expr::new(
                ExprKind::Slice {
                    expr: Box::new(target),
                    start,
                    stop,
                    step: None,
                },
                open_span,
            ),
            min_bp: resume_bp,
        })
    }

    fn start_test_expr(
        &mut self,
        stack: &mut Vec<Frame>,
        expr: Expr,
        resume_bp: u8,
    ) -> Result<Step, Error> {
        let is_span = self.expect_keyword(Keyword::Is)?;
        let negated = self.eat_keyword(Keyword::Not).is_some();
        let (mut name, _) = self.expect_any_name("test name")?;
        while self.eat_kind(&TokenKind::Dot).is_some() {
            let (part, _) = self.expect_any_name("test name")?;
            name.push('.');
            name.push_str(&part);
        }

        if matches!(
            self.peek(),
            Some(Token {
                kind: TokenKind::LParen,
                ..
            })
        ) {
            return self.start_call(
                stack,
                CallKind::Test {
                    expr,
                    name,
                    negated,
                    is_span,
                },
                resume_bp,
            );
        }
        if self.is_keyword(Keyword::Is) {
            return Err(
                self.syntax_err("cannot chain multiple tests with 'is'", self.current_span())
            );
        }
        if self.is_bare_test_arg_start() {
            stack.push(Frame::TestBareArg {
                expr,
                name,
                negated,
                is_span,
                resume_bp,
            });
            return Ok(Step::NeedExpr { min_bp: BP_POSTFIX });
        }
        Ok(Step::HaveExpr {
            val: Expr::new(
                ExprKind::Test {
                    expr: Box::new(expr),
                    name,
                    args: Vec::new(),
                    negated,
                },
                is_span,
            ),
            min_bp: resume_bp,
        })
    }

    fn can_continue_infix(&self, min_bp: u8) -> bool {
        let Some(tok) = self.peek() else {
            return false;
        };
        if BP_POSTFIX >= min_bp
            && matches!(
                tok.kind,
                TokenKind::Dot | TokenKind::LBracket | TokenKind::LParen
            )
        {
            return true;
        }
        if BP_POW_LEFT >= min_bp && tok.kind == TokenKind::DoubleStar {
            return true;
        }
        if BP_FILTER >= min_bp && tok.kind == TokenKind::Pipe {
            return true;
        }
        if BP_COMPARE >= min_bp
            && (tok.kind == TokenKind::Keyword(Keyword::Is) || self.peek_cmp_op().is_some())
        {
            return true;
        }
        if let Some((_, l_bp, _)) = infix_bin_op(&tok.kind) {
            if l_bp >= min_bp {
                return true;
            }
        }
        false
    }

    pub(super) fn collect_unary_pm(&mut self) -> Vec<(UnaryOp, Span)> {
        let mut ops = Vec::new();
        while let Some(tok) = self.peek() {
            let op = match tok.kind {
                TokenKind::Minus => UnaryOp::Neg,
                TokenKind::Plus => UnaryOp::Pos,
                _ => break,
            };
            ops.push((op, tok.span));
            self.pos += 1;
        }
        ops
    }

    fn parse_dot_access(&mut self, expr: Expr, dot_span: Span) -> Result<Expr, Error> {
        let Some(tok) = self.peek() else {
            return Err(self.syntax_err("expected attribute name after '.'", dot_span));
        };
        if let TokenKind::Int(idx) = tok.kind {
            let idx_span = tok.span;
            self.pos += 1;
            return Ok(Expr::new(
                ExprKind::GetItem {
                    expr: Box::new(expr),
                    index: Box::new(Expr::new(ExprKind::Const(Const::Int(idx)), idx_span)),
                },
                dot_span,
            ));
        }
        let (attr, _) = self.expect_any_name("attribute name")?;
        Ok(Expr::new(
            ExprKind::GetAttr {
                expr: Box::new(expr),
                attr,
            },
            dot_span,
        ))
    }

    fn is_keyword_arg_start(&self) -> bool {
        let Some(first) = self.peek() else {
            return false;
        };
        if first.kind.as_name().is_none() {
            return false;
        }
        matches!(
            self.peek_at(1),
            Some(Token {
                kind: TokenKind::Assign,
                ..
            })
        )
    }

    pub(super) fn is_bare_tuple_terminator(&self) -> bool {
        matches!(
            self.peek(),
            None | Some(Token {
                kind: TokenKind::VarEnd
                    | TokenKind::BlockEnd
                    | TokenKind::RParen
                    | TokenKind::RBracket
                    | TokenKind::RBrace
                    | TokenKind::Keyword(Keyword::If | Keyword::Recursive),
                ..
            })
        )
    }

    pub(super) fn peek_cmp_op(&self) -> Option<(CmpOp, usize)> {
        let tok = self.peek()?;
        match tok.kind {
            TokenKind::Eq => Some((CmpOp::Eq, 1)),
            TokenKind::Ne => Some((CmpOp::Ne, 1)),
            TokenKind::Lt => Some((CmpOp::Lt, 1)),
            TokenKind::Le => Some((CmpOp::Le, 1)),
            TokenKind::Gt => Some((CmpOp::Gt, 1)),
            TokenKind::Ge => Some((CmpOp::Ge, 1)),
            TokenKind::Keyword(Keyword::In) => Some((CmpOp::In, 1)),
            TokenKind::Keyword(Keyword::Not) => {
                if matches!(
                    self.peek_at(1),
                    Some(Token {
                        kind: TokenKind::Keyword(Keyword::In),
                        ..
                    })
                ) {
                    Some((CmpOp::NotIn, 2))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn is_bare_test_arg_start(&self) -> bool {
        let Some(tok) = self.peek() else {
            return false;
        };
        match &tok.kind {
            TokenKind::Ident(_)
            | TokenKind::Str(_)
            | TokenKind::Int(_)
            | TokenKind::Float(_)
            | TokenKind::LParen
            | TokenKind::LBracket
            | TokenKind::LBrace => true,
            TokenKind::Keyword(Keyword::Recursive) => false,
            TokenKind::Keyword(kw) => {
                kw.as_bool().is_some() || kw.is_none() || !is_expr_reserved(*kw)
            }
            _ => false,
        }
    }
}

fn frame_allows_cond(top: Option<&Frame>, root_allow_cond: bool) -> bool {
    match top {
        None => root_allow_cond,
        Some(
            Frame::Paren { .. }
            | Frame::List { .. }
            | Frame::DictKey { .. }
            | Frame::DictVal { .. }
            | Frame::SubscriptFirst { .. }
            | Frame::SubscriptTuple { .. }
            | Frame::SliceStop { .. }
            | Frame::SliceStep { .. }
            | Frame::CallArg { .. },
        ) => true,
        Some(Frame::Tuple { allow_cond, .. }) => *allow_cond,
        Some(
            Frame::Unary { .. }
            | Frame::Binary { .. }
            | Frame::Pow { .. }
            | Frame::Compare { .. }
            | Frame::TestBareArg { .. }
            | Frame::CondIf { .. }
            | Frame::CondElse { .. },
        ) => false,
    }
}

pub(super) fn finish_call_arg(pending: PendingArg, expr: Expr) -> CallArg {
    match pending {
        PendingArg::Positional => CallArg::Positional(expr),
        PendingArg::Keyword { name, span } => CallArg::Keyword {
            name,
            value: expr,
            span,
        },
        PendingArg::StarArgs => CallArg::StarArgs(expr),
        PendingArg::KwArgs => CallArg::KwArgs(expr),
    }
}

pub(super) fn finish_call_kind(kind: CallKind, args: Vec<CallArg>) -> Expr {
    match kind {
        CallKind::Call { callee, call_span } => Expr::new(
            ExprKind::Call {
                callee: Box::new(callee),
                args,
            },
            call_span,
        ),
        CallKind::Filter {
            expr,
            name,
            pipe_span,
        } => Expr::new(
            ExprKind::Filter {
                expr: Box::new(expr),
                name,
                args,
            },
            pipe_span,
        ),
        CallKind::Test {
            expr,
            name,
            negated,
            is_span,
        } => Expr::new(
            ExprKind::Test {
                expr: Box::new(expr),
                name,
                args,
                negated,
            },
            is_span,
        ),
    }
}

/// Map a left-associative infix binary token to `(BinOp, left_bp, right_bp)`.
const fn infix_bin_op(kind: &TokenKind) -> Option<(BinOp, u8, u8)> {
    match kind {
        TokenKind::Keyword(Keyword::Or) => Some((BinOp::Or, BP_OR, BP_OR + 1)),
        TokenKind::Keyword(Keyword::And) => Some((BinOp::And, BP_AND, BP_AND + 1)),
        TokenKind::Tilde => Some((BinOp::Concat, BP_CONCAT, BP_CONCAT + 1)),
        TokenKind::Plus => Some((BinOp::Add, BP_ADD, BP_ADD + 1)),
        TokenKind::Minus => Some((BinOp::Sub, BP_ADD, BP_ADD + 1)),
        TokenKind::Star => Some((BinOp::Mul, BP_MUL, BP_MUL + 1)),
        TokenKind::Slash => Some((BinOp::Div, BP_MUL, BP_MUL + 1)),
        TokenKind::DoubleSlash => Some((BinOp::FloorDiv, BP_MUL, BP_MUL + 1)),
        TokenKind::Percent => Some((BinOp::Mod, BP_MUL, BP_MUL + 1)),
        _ => None,
    }
}
