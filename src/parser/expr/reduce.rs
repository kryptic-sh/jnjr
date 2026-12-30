//! Frame reduction helpers for the iterative Pratt expression parser.

use crate::ast::{
    BinOp,
    CallArg,
    CmpOp,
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
    TokenKind,
};

use super::{
    BP_COMPARE,
    BP_POW_LEFT,
    CallKind,
    Frame,
    PendingArg,
    PowLink,
    Step,
    finish_call_arg,
    finish_call_kind,
};
use crate::parser::Parser;

impl Parser<'_> {
    pub(super) fn reduce_frame(
        &mut self,
        stack: &mut Vec<Frame>,
        frame: Frame,
        val: Expr,
    ) -> Result<Step, Error> {
        match frame {
            Frame::Unary { ops, resume_bp } => Ok(reduce_unary(ops, val, resume_bp)),
            Frame::Binary {
                left,
                op,
                op_span,
                resume_bp,
            } => Ok(Step::HaveExpr {
                val: Expr::new(
                    ExprKind::BinOp {
                        op,
                        left: Box::new(left),
                        right: Box::new(val),
                    },
                    op_span,
                ),
                min_bp: resume_bp,
            }),
            Frame::Pow { chain, resume_bp } => self.reduce_pow(stack, chain, val, resume_bp),
            Frame::Compare {
                left,
                ops,
                pending_op,
                resume_bp,
            } => self.reduce_compare(stack, left, ops, pending_op, val, resume_bp),
            Frame::TestBareArg {
                expr,
                name,
                negated,
                is_span,
                resume_bp,
            } => Ok(Step::HaveExpr {
                val: Expr::new(
                    ExprKind::Test {
                        expr: Box::new(expr),
                        name,
                        args: vec![CallArg::Positional(val)],
                        negated,
                    },
                    is_span,
                ),
                min_bp: resume_bp,
            }),
            Frame::CondIf {
                then_expr,
                chain,
                if_span,
            } => self.reduce_cond_if(stack, then_expr, chain, if_span, val),
            Frame::CondElse { chain } => self.reduce_cond_else(stack, chain, val),
            Frame::Tuple {
                items,
                start_span,
                allow_cond,
            } => self.reduce_tuple(stack, items, start_span, allow_cond, val),
            Frame::Paren {
                open_span,
                items,
                is_tuple,
                resume_bp,
            } => self.reduce_paren(stack, open_span, items, is_tuple, val, resume_bp),
            Frame::List {
                open_span,
                items,
                resume_bp,
            } => self.reduce_list(stack, open_span, items, val, resume_bp),
            Frame::DictKey {
                open_span,
                entries,
                resume_bp,
            } => {
                self.expect_kind(&TokenKind::Colon, "':'")?;
                stack.push(Frame::DictVal {
                    open_span,
                    entries,
                    key: val,
                    resume_bp,
                });
                Ok(Step::NeedExpr { min_bp: 0 })
            }
            Frame::DictVal {
                open_span,
                entries,
                key,
                resume_bp,
            } => self.reduce_dict_val(stack, open_span, entries, key, val, resume_bp),
            Frame::SubscriptFirst {
                target,
                open_span,
                resume_bp,
            } => self.reduce_subscript_first(stack, target, open_span, val, resume_bp),
            Frame::SubscriptTuple {
                target,
                open_span,
                items,
                resume_bp,
            } => self.reduce_subscript_tuple(stack, target, open_span, items, val, resume_bp),
            Frame::SliceStop {
                target,
                open_span,
                start,
                resume_bp,
            } => self.finish_slice_after_stop(
                stack,
                target,
                open_span,
                start,
                Some(Box::new(val)),
                resume_bp,
            ),
            Frame::SliceStep {
                target,
                open_span,
                start,
                stop,
                resume_bp,
            } => {
                self.expect_kind(&TokenKind::RBracket, "']'")?;
                self.leave_expr_depth();
                Ok(Step::HaveExpr {
                    val: Expr::new(
                        ExprKind::Slice {
                            expr: Box::new(target),
                            start,
                            stop,
                            step: Some(Box::new(val)),
                        },
                        open_span,
                    ),
                    min_bp: resume_bp,
                })
            }
            Frame::CallArg {
                kind,
                args,
                pending,
                saw_keyword,
                saw_kwargs,
                resume_bp,
            } => self.reduce_call_arg(
                stack,
                kind,
                args,
                pending,
                saw_keyword,
                saw_kwargs,
                val,
                resume_bp,
            ),
        }
    }

    fn reduce_pow(
        &mut self,
        stack: &mut Vec<Frame>,
        mut chain: Vec<PowLink>,
        mut val: Expr,
        resume_bp: u8,
    ) -> Result<Step, Error> {
        if let Some(op_span) = self.eat_kind(&TokenKind::DoubleStar) {
            let rhs_unaries = self.collect_unary_pm();
            chain.push(PowLink {
                base: val,
                op_span,
                rhs_unaries,
            });
            stack.push(Frame::Pow { chain, resume_bp });
            return Ok(Step::NeedExpr {
                min_bp: BP_POW_LEFT + 1,
            });
        }
        while let Some(mut link) = chain.pop() {
            while let Some((op, span)) = link.rhs_unaries.pop() {
                val = Expr::new(
                    ExprKind::UnaryOp {
                        op,
                        expr: Box::new(val),
                    },
                    span,
                );
            }
            val = Expr::new(
                ExprKind::BinOp {
                    op: BinOp::Pow,
                    left: Box::new(link.base),
                    right: Box::new(val),
                },
                link.op_span,
            );
        }
        Ok(Step::HaveExpr {
            val,
            min_bp: resume_bp,
        })
    }

    fn reduce_compare(
        &mut self,
        stack: &mut Vec<Frame>,
        left: Expr,
        mut ops: Vec<(CmpOp, Expr)>,
        pending_op: CmpOp,
        val: Expr,
        resume_bp: u8,
    ) -> Result<Step, Error> {
        ops.push((pending_op, val));
        if let Some((next_op, consume)) = self.peek_cmp_op() {
            self.pos += consume;
            stack.push(Frame::Compare {
                left,
                ops,
                pending_op: next_op,
                resume_bp,
            });
            return Ok(Step::NeedExpr {
                min_bp: BP_COMPARE + 1,
            });
        }
        let start_span = left.span;
        Ok(Step::HaveExpr {
            val: Expr::new(
                ExprKind::Compare {
                    left: Box::new(left),
                    ops,
                },
                start_span,
            ),
            min_bp: resume_bp,
        })
    }

    fn reduce_cond_if(
        &mut self,
        stack: &mut Vec<Frame>,
        then_expr: Expr,
        mut chain: Vec<(Expr, Expr, Span)>,
        if_span: Span,
        cond: Expr,
    ) -> Result<Step, Error> {
        chain.push((then_expr, cond, if_span));
        if self.eat_keyword(Keyword::Else).is_some() {
            stack.push(Frame::CondElse { chain });
            return Ok(Step::NeedExpr { min_bp: 0 });
        }
        Ok(Step::HaveExpr {
            val: fold_cond_chain(chain, None),
            min_bp: 0,
        })
    }

    fn reduce_cond_else(
        &mut self,
        stack: &mut Vec<Frame>,
        chain: Vec<(Expr, Expr, Span)>,
        val: Expr,
    ) -> Result<Step, Error> {
        if let Some(if_span) = self.eat_keyword(Keyword::If) {
            stack.push(Frame::CondIf {
                then_expr: val,
                chain,
                if_span,
            });
            return Ok(Step::NeedExpr { min_bp: 0 });
        }
        Ok(Step::HaveExpr {
            val: fold_cond_chain(chain, Some(val)),
            min_bp: 0,
        })
    }

    fn reduce_tuple(
        &mut self,
        stack: &mut Vec<Frame>,
        mut items: Vec<Expr>,
        start_span: Span,
        allow_cond: bool,
        val: Expr,
    ) -> Result<Step, Error> {
        items.push(val);
        if self.eat_kind(&TokenKind::Comma).is_some() && !self.is_bare_tuple_terminator() {
            stack.push(Frame::Tuple {
                items,
                start_span,
                allow_cond,
            });
            return Ok(Step::NeedExpr { min_bp: 0 });
        }
        Ok(Step::HaveExpr {
            val: Expr::new(ExprKind::Tuple(items), start_span),
            min_bp: 0,
        })
    }

    fn reduce_paren(
        &mut self,
        stack: &mut Vec<Frame>,
        open_span: Span,
        mut items: Vec<Expr>,
        mut is_tuple: bool,
        val: Expr,
        resume_bp: u8,
    ) -> Result<Step, Error> {
        items.push(val);
        if self.eat_kind(&TokenKind::Comma).is_some() {
            is_tuple = true;
            if self.eat_kind(&TokenKind::RParen).is_some() {
                self.leave_expr_depth();
                return Ok(Step::HaveExpr {
                    val: Expr::new(ExprKind::Tuple(items), open_span),
                    min_bp: resume_bp,
                });
            }
            stack.push(Frame::Paren {
                open_span,
                items,
                is_tuple,
                resume_bp,
            });
            return Ok(Step::NeedExpr { min_bp: 0 });
        }
        self.expect_kind(&TokenKind::RParen, "')'")?;
        self.leave_expr_depth();
        let result = if is_tuple {
            Expr::new(ExprKind::Tuple(items), open_span)
        } else {
            items.pop().expect("items has one element")
        };
        Ok(Step::HaveExpr {
            val: result,
            min_bp: resume_bp,
        })
    }

    fn reduce_list(
        &mut self,
        stack: &mut Vec<Frame>,
        open_span: Span,
        mut items: Vec<Expr>,
        val: Expr,
        resume_bp: u8,
    ) -> Result<Step, Error> {
        items.push(val);
        if self.eat_kind(&TokenKind::Comma).is_some() {
            if self.eat_kind(&TokenKind::RBracket).is_some() {
                self.leave_expr_depth();
                return Ok(Step::HaveExpr {
                    val: Expr::new(ExprKind::List(items), open_span),
                    min_bp: resume_bp,
                });
            }
            stack.push(Frame::List {
                open_span,
                items,
                resume_bp,
            });
            return Ok(Step::NeedExpr { min_bp: 0 });
        }
        self.expect_kind(&TokenKind::RBracket, "']'")?;
        self.leave_expr_depth();
        Ok(Step::HaveExpr {
            val: Expr::new(ExprKind::List(items), open_span),
            min_bp: resume_bp,
        })
    }

    fn reduce_dict_val(
        &mut self,
        stack: &mut Vec<Frame>,
        open_span: Span,
        mut entries: Vec<(Expr, Expr)>,
        key: Expr,
        val: Expr,
        resume_bp: u8,
    ) -> Result<Step, Error> {
        entries.push((key, val));
        if self.eat_kind(&TokenKind::Comma).is_some() {
            if self.eat_kind(&TokenKind::RBrace).is_some() {
                self.leave_expr_depth();
                return Ok(Step::HaveExpr {
                    val: Expr::new(ExprKind::Dict(entries), open_span),
                    min_bp: resume_bp,
                });
            }
            stack.push(Frame::DictKey {
                open_span,
                entries,
                resume_bp,
            });
            return Ok(Step::NeedExpr { min_bp: 0 });
        }
        self.expect_kind(&TokenKind::RBrace, "'}'")?;
        self.leave_expr_depth();
        Ok(Step::HaveExpr {
            val: Expr::new(ExprKind::Dict(entries), open_span),
            min_bp: resume_bp,
        })
    }

    fn reduce_subscript_first(
        &mut self,
        stack: &mut Vec<Frame>,
        target: Expr,
        open_span: Span,
        val: Expr,
        resume_bp: u8,
    ) -> Result<Step, Error> {
        if self.eat_kind(&TokenKind::Colon).is_some() {
            return self.start_slice_stop(stack, target, open_span, Some(Box::new(val)), resume_bp);
        }
        if self.eat_kind(&TokenKind::Comma).is_some() {
            if self.eat_kind(&TokenKind::RBracket).is_some() {
                self.leave_expr_depth();
                return Ok(Step::HaveExpr {
                    val: Expr::new(
                        ExprKind::GetItem {
                            expr: Box::new(target),
                            index: Box::new(Expr::new(ExprKind::Tuple(vec![val]), open_span)),
                        },
                        open_span,
                    ),
                    min_bp: resume_bp,
                });
            }
            stack.push(Frame::SubscriptTuple {
                target,
                open_span,
                items: vec![val],
                resume_bp,
            });
            return Ok(Step::NeedExpr { min_bp: 0 });
        }
        self.expect_kind(&TokenKind::RBracket, "']'")?;
        self.leave_expr_depth();
        Ok(Step::HaveExpr {
            val: Expr::new(
                ExprKind::GetItem {
                    expr: Box::new(target),
                    index: Box::new(val),
                },
                open_span,
            ),
            min_bp: resume_bp,
        })
    }

    fn reduce_subscript_tuple(
        &mut self,
        stack: &mut Vec<Frame>,
        target: Expr,
        open_span: Span,
        mut items: Vec<Expr>,
        val: Expr,
        resume_bp: u8,
    ) -> Result<Step, Error> {
        items.push(val);
        if self.eat_kind(&TokenKind::Comma).is_some() {
            if self.eat_kind(&TokenKind::RBracket).is_some() {
                self.leave_expr_depth();
                return Ok(Step::HaveExpr {
                    val: Expr::new(
                        ExprKind::GetItem {
                            expr: Box::new(target),
                            index: Box::new(Expr::new(ExprKind::Tuple(items), open_span)),
                        },
                        open_span,
                    ),
                    min_bp: resume_bp,
                });
            }
            stack.push(Frame::SubscriptTuple {
                target,
                open_span,
                items,
                resume_bp,
            });
            return Ok(Step::NeedExpr { min_bp: 0 });
        }
        self.expect_kind(&TokenKind::RBracket, "']'")?;
        self.leave_expr_depth();
        Ok(Step::HaveExpr {
            val: Expr::new(
                ExprKind::GetItem {
                    expr: Box::new(target),
                    index: Box::new(Expr::new(ExprKind::Tuple(items), open_span)),
                },
                open_span,
            ),
            min_bp: resume_bp,
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CallArg frame fields directly"
    )]
    fn reduce_call_arg(
        &mut self,
        stack: &mut Vec<Frame>,
        kind: CallKind,
        mut args: Vec<CallArg>,
        pending: PendingArg,
        saw_keyword: bool,
        saw_kwargs: bool,
        val: Expr,
        resume_bp: u8,
    ) -> Result<Step, Error> {
        args.push(finish_call_arg(pending, val));
        if self.eat_kind(&TokenKind::Comma).is_some() {
            if self.eat_kind(&TokenKind::RParen).is_some() {
                self.leave_expr_depth();
                return Ok(Step::HaveExpr {
                    val: finish_call_kind(kind, args),
                    min_bp: resume_bp,
                });
            }
            let (next_pending, next_kw, next_kwargs) =
                self.parse_call_arg_prefix(saw_keyword, saw_kwargs)?;
            stack.push(Frame::CallArg {
                kind,
                args,
                pending: next_pending,
                saw_keyword: next_kw,
                saw_kwargs: next_kwargs,
                resume_bp,
            });
            return Ok(Step::NeedExpr { min_bp: 0 });
        }
        self.expect_kind(&TokenKind::RParen, "')'")?;
        self.leave_expr_depth();
        Ok(Step::HaveExpr {
            val: finish_call_kind(kind, args),
            min_bp: resume_bp,
        })
    }
}

fn reduce_unary(mut ops: Vec<(UnaryOp, Span)>, mut val: Expr, resume_bp: u8) -> Step {
    while let Some((op, span)) = ops.pop() {
        val = Expr::new(
            ExprKind::UnaryOp {
                op,
                expr: Box::new(val),
            },
            span,
        );
    }
    Step::HaveExpr {
        val,
        min_bp: resume_bp,
    }
}

fn fold_cond_chain(mut chain: Vec<(Expr, Expr, Span)>, final_else: Option<Expr>) -> Expr {
    let mut acc = final_else;
    while let Some((then_branch, cond, span)) = chain.pop() {
        acc = Some(Expr::new(
            ExprKind::IfExpr {
                cond: Box::new(cond),
                then_expr: Box::new(then_branch),
                else_expr: acc.map(Box::new),
            },
            span,
        ));
    }
    acc.expect("cond chain is non-empty")
}
