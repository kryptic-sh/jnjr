//! Iterative expression compiler translating [`Expr`] nodes into bytecode.

use crate::ast::{
    BinOp,
    CallArg,
    CmpOp,
    Const,
    Expr,
    ExprKind,
    UnaryOp,
};
use crate::compiler::ChunkBuilder;
use crate::compiler::bytecode::{
    ArgKind,
    ArgSpec,
    ConstValue,
    Op,
};
use crate::error::{
    Error,
    Span,
};

/// Explicit work item for iterative expression compilation.
enum ExprTask<'a> {
    Eval(&'a Expr),
    Emit {
        op: Op,
        span: Span,
    },
    /// Emit a conditional jump and push its placeholder index onto `jump_stack`.
    EmitJumpPlaceholder {
        make_op: fn(u32) -> Op,
        span: Span,
    },
    /// Pop a jump index from `jump_stack` and patch it to the current instruction pointer.
    PatchJump,
    /// Swap the top two entries on `jump_stack` (used for `if/else` then/else patching).
    SwapJumps,
    /// Begin a chained comparison (`a op0 b op1 c ...`) by pushing an empty fail-jump list.
    BeginChain,
    /// After evaluating a middle operand `rhs` in a chained comparison:
    /// emit `DupUnder`, `cmp_op`, and record a `JumpIfFalse` into the active fail-jump list.
    ChainStep {
        op: Op,
        span: Span,
    },
    /// Finish a chained comparison: jump over the short-circuit false block,
    /// patch all recorded fail jumps to `Pop; LoadConst(false)`, and patch the end jump.
    EndChain {
        span: Span,
    },
}

impl ChunkBuilder {
    /// Compile an [`Expr`] iteratively onto the value stack.
    pub(crate) fn compile_expr(&mut self, root: &Expr) -> Result<(), Error> {
        let mut tasks: Vec<ExprTask<'_>> = vec![ExprTask::Eval(root)];
        let mut jump_stack: Vec<usize> = Vec::new();
        let mut chain_fails: Vec<Vec<usize>> = Vec::new();

        while let Some(task) = tasks.pop() {
            match task {
                ExprTask::Emit { op, span } => {
                    self.emit(op, span);
                }
                ExprTask::EmitJumpPlaceholder { make_op, span } => {
                    let idx = self.emit_jump(make_op, span);
                    jump_stack.push(idx);
                }
                ExprTask::PatchJump => {
                    let idx = jump_stack
                        .pop()
                        .expect("compiler jump_stack underflow while patching jump");
                    self.patch_jump(idx)?;
                }
                ExprTask::SwapJumps => {
                    let len = jump_stack.len();
                    jump_stack.swap(len - 2, len - 1);
                }
                ExprTask::BeginChain => {
                    chain_fails.push(Vec::new());
                }
                ExprTask::ChainStep { op, span } => {
                    self.emit(Op::DupUnder, span);
                    self.emit(op, span);
                    let fail_idx = self.emit_jump(Op::JumpIfFalse, span);
                    chain_fails
                        .last_mut()
                        .expect("compiler chain_fails underflow")
                        .push(fail_idx);
                }
                ExprTask::EndChain { span } => {
                    let fails = chain_fails
                        .pop()
                        .expect("compiler chain_fails underflow at EndChain");
                    let end_jump = self.emit_jump(Op::Jump, span);
                    for fail_idx in fails {
                        self.patch_jump(fail_idx)?;
                    }
                    self.emit(Op::Pop, span);
                    let false_idx = self.add_const(ConstValue::Bool(false))?;
                    self.emit(Op::LoadConst(false_idx), span);
                    self.patch_jump(end_jump)?;
                }
                ExprTask::Eval(expr) => {
                    self.expand_expr(expr, &mut tasks)?;
                }
            }
        }
        Ok(())
    }

    fn expand_expr<'a>(
        &mut self,
        expr: &'a Expr,
        tasks: &mut Vec<ExprTask<'a>>,
    ) -> Result<(), Error> {
        let span = expr.span;
        match &expr.kind {
            ExprKind::Const(c) => {
                let cv = match c {
                    Const::None => ConstValue::None,
                    Const::Bool(b) => ConstValue::Bool(*b),
                    Const::Int(i) => ConstValue::Int(*i),
                    Const::Float(f) => ConstValue::Float(*f),
                    Const::Str(s) => ConstValue::Str(s.as_str().into()),
                };
                let idx = self.add_const(cv)?;
                self.emit(Op::LoadConst(idx), span);
            }
            ExprKind::Var(name) => {
                let idx = self.add_name(name)?;
                self.emit(Op::LoadVar(idx), span);
            }
            ExprKind::List(items) => {
                let count =
                    u32::try_from(items.len()).map_err(|_| self.too_large(span, "list literal"))?;
                tasks.push(ExprTask::Emit {
                    op: Op::BuildList(count),
                    span,
                });
                for item in items.iter().rev() {
                    tasks.push(ExprTask::Eval(item));
                }
            }
            ExprKind::Tuple(items) => {
                let count = u32::try_from(items.len())
                    .map_err(|_| self.too_large(span, "tuple literal"))?;
                tasks.push(ExprTask::Emit {
                    op: Op::BuildTuple(count),
                    span,
                });
                for item in items.iter().rev() {
                    tasks.push(ExprTask::Eval(item));
                }
            }
            ExprKind::Dict(entries) => {
                let count = u32::try_from(entries.len())
                    .map_err(|_| self.too_large(span, "dict literal"))?;
                tasks.push(ExprTask::Emit {
                    op: Op::BuildMap(count),
                    span,
                });
                for (k, v) in entries.iter().rev() {
                    tasks.push(ExprTask::Eval(v));
                    tasks.push(ExprTask::Eval(k));
                }
            }
            ExprKind::UnaryOp { op, expr: inner } => {
                let vm_op = match op {
                    UnaryOp::Not => Op::UnaryNot,
                    UnaryOp::Neg => Op::UnaryNeg,
                    UnaryOp::Pos => Op::UnaryPos,
                };
                tasks.push(ExprTask::Emit { op: vm_op, span });
                tasks.push(ExprTask::Eval(inner));
            }
            ExprKind::BinOp {
                op: BinOp::And,
                left,
                right,
            } => {
                // left; JumpIfFalseOrPop(end); right; end:
                tasks.push(ExprTask::PatchJump);
                tasks.push(ExprTask::Eval(right));
                tasks.push(ExprTask::EmitJumpPlaceholder {
                    make_op: Op::JumpIfFalseOrPop,
                    span,
                });
                tasks.push(ExprTask::Eval(left));
            }
            ExprKind::BinOp {
                op: BinOp::Or,
                left,
                right,
            } => {
                // left; JumpIfTrueOrPop(end); right; end:
                tasks.push(ExprTask::PatchJump);
                tasks.push(ExprTask::Eval(right));
                tasks.push(ExprTask::EmitJumpPlaceholder {
                    make_op: Op::JumpIfTrueOrPop,
                    span,
                });
                tasks.push(ExprTask::Eval(left));
            }
            ExprKind::BinOp { op, left, right } => {
                let vm_op = match op {
                    BinOp::Concat => Op::BinConcat,
                    BinOp::Add => Op::BinAdd,
                    BinOp::Sub => Op::BinSub,
                    BinOp::Mul => Op::BinMul,
                    BinOp::Div => Op::BinDiv,
                    BinOp::FloorDiv => Op::BinFloorDiv,
                    BinOp::Mod => Op::BinMod,
                    BinOp::Pow => Op::BinPow,
                    BinOp::And | BinOp::Or => unreachable!("handled above"),
                };
                tasks.push(ExprTask::Emit { op: vm_op, span });
                tasks.push(ExprTask::Eval(right));
                tasks.push(ExprTask::Eval(left));
            }
            ExprKind::Compare { left, ops } => {
                if ops.len() == 1 {
                    let (cmp_op, rhs) = &ops[0];
                    tasks.push(ExprTask::Emit {
                        op: cmp_to_op(*cmp_op),
                        span,
                    });
                    tasks.push(ExprTask::Eval(rhs));
                    tasks.push(ExprTask::Eval(left));
                } else {
                    // Push in reverse execution order:
                    // BeginChain -> Eval(left) -> [Eval(rhs_i), ChainStep(op_i)]... -> Eval(last_rhs) -> Emit(last_op) -> EndChain
                    tasks.push(ExprTask::EndChain { span });
                    if let Some((last_op, last_rhs)) = ops.last() {
                        tasks.push(ExprTask::Emit {
                            op: cmp_to_op(*last_op),
                            span: last_rhs.span,
                        });
                        tasks.push(ExprTask::Eval(last_rhs));
                    }
                    for (cmp_op, rhs) in ops[..ops.len() - 1].iter().rev() {
                        tasks.push(ExprTask::ChainStep {
                            op: cmp_to_op(*cmp_op),
                            span: rhs.span,
                        });
                        tasks.push(ExprTask::Eval(rhs));
                    }
                    tasks.push(ExprTask::Eval(left));
                    tasks.push(ExprTask::BeginChain);
                }
            }
            ExprKind::IfExpr {
                cond,
                then_expr,
                else_expr,
            } => {
                // cond; JumpIfFalse(else); then_expr; Jump(end); else: else_expr|LoadUndefined; end:
                tasks.push(ExprTask::PatchJump); // patches Jump(end)
                if let Some(el) = else_expr {
                    tasks.push(ExprTask::Eval(el));
                } else {
                    tasks.push(ExprTask::Emit {
                        op: Op::LoadUndefined,
                        span,
                    });
                }
                tasks.push(ExprTask::PatchJump); // patches JumpIfFalse(else)
                tasks.push(ExprTask::SwapJumps); // put JumpIfFalse on top, Jump(end) below
                tasks.push(ExprTask::EmitJumpPlaceholder {
                    make_op: Op::Jump,
                    span,
                });
                tasks.push(ExprTask::Eval(then_expr));
                tasks.push(ExprTask::EmitJumpPlaceholder {
                    make_op: Op::JumpIfFalse,
                    span,
                });
                tasks.push(ExprTask::Eval(cond));
            }
            ExprKind::GetAttr { expr: target, attr } => {
                let name_idx = self.add_name(attr)?;
                tasks.push(ExprTask::Emit {
                    op: Op::GetAttr(name_idx),
                    span,
                });
                tasks.push(ExprTask::Eval(target));
            }
            ExprKind::GetItem {
                expr: target,
                index,
            } => {
                tasks.push(ExprTask::Emit {
                    op: Op::GetItem,
                    span,
                });
                tasks.push(ExprTask::Eval(index));
                tasks.push(ExprTask::Eval(target));
            }
            ExprKind::Slice {
                expr: target,
                start,
                stop,
                step,
            } => {
                tasks.push(ExprTask::Emit {
                    op: Op::Slice,
                    span,
                });
                for bound in [step.as_deref(), stop.as_deref(), start.as_deref()] {
                    if let Some(b) = bound {
                        tasks.push(ExprTask::Eval(b));
                    } else {
                        let none_idx = self.add_const(ConstValue::None)?;
                        tasks.push(ExprTask::Emit {
                            op: Op::LoadConst(none_idx),
                            span,
                        });
                    }
                }
                tasks.push(ExprTask::Eval(target));
            }
            ExprKind::Call { callee, args } => {
                let arg_spec_idx = self.build_arg_spec(args, span)?;
                if let ExprKind::GetAttr {
                    expr: receiver,
                    attr,
                } = &callee.kind
                {
                    let method_name = self.add_name(attr)?;
                    tasks.push(ExprTask::Emit {
                        op: Op::CallMethod {
                            method_name,
                            arg_spec_idx,
                        },
                        span,
                    });
                    push_call_arg_exprs(args, tasks);
                    tasks.push(ExprTask::Eval(receiver));
                } else {
                    tasks.push(ExprTask::Emit {
                        op: Op::Call { arg_spec_idx },
                        span,
                    });
                    push_call_arg_exprs(args, tasks);
                    tasks.push(ExprTask::Eval(callee));
                }
            }
            ExprKind::Filter {
                expr: input,
                name,
                args,
            } => {
                let filter_name = self.add_name(name)?;
                let arg_spec_idx = self.build_arg_spec(args, span)?;
                tasks.push(ExprTask::Emit {
                    op: Op::ApplyFilter {
                        filter_name,
                        arg_spec_idx,
                    },
                    span,
                });
                push_call_arg_exprs(args, tasks);
                tasks.push(ExprTask::Eval(input));
            }
            ExprKind::Test {
                expr: input,
                name,
                args,
                negated,
            } => {
                let test_name = self.add_name(name)?;
                let arg_spec_idx = self.build_arg_spec(args, span)?;
                tasks.push(ExprTask::Emit {
                    op: Op::ApplyTest {
                        test_name,
                        arg_spec_idx,
                        negated: *negated,
                    },
                    span,
                });
                push_call_arg_exprs(args, tasks);
                tasks.push(ExprTask::Eval(input));
            }
        }
        Ok(())
    }

    pub(crate) fn build_arg_spec(&mut self, args: &[CallArg], span: Span) -> Result<u32, Error> {
        let mut kinds = Vec::with_capacity(args.len());
        for arg in args {
            match arg {
                CallArg::Positional(_) => kinds.push(ArgKind::Positional),
                CallArg::Keyword { name, .. } => {
                    let name_idx = self.add_name(name)?;
                    kinds.push(ArgKind::Keyword(name_idx));
                }
                CallArg::StarArgs(_) => kinds.push(ArgKind::StarArgs),
                CallArg::KwArgs(_) => kinds.push(ArgKind::KwArgs),
            }
        }
        self.add_arg_spec(
            ArgSpec {
                args: kinds.into_boxed_slice(),
            },
            span,
        )
    }
}

fn push_call_arg_exprs<'a>(args: &'a [CallArg], tasks: &mut Vec<ExprTask<'a>>) {
    for arg in args.iter().rev() {
        let expr = match arg {
            CallArg::Positional(e)
            | CallArg::Keyword { value: e, .. }
            | CallArg::StarArgs(e)
            | CallArg::KwArgs(e) => e,
        };
        tasks.push(ExprTask::Eval(expr));
    }
}

const fn cmp_to_op(op: CmpOp) -> Op {
    match op {
        CmpOp::Eq => Op::CmpEq,
        CmpOp::Ne => Op::CmpNe,
        CmpOp::Lt => Op::CmpLt,
        CmpOp::Le => Op::CmpLe,
        CmpOp::Gt => Op::CmpGt,
        CmpOp::Ge => Op::CmpGe,
        CmpOp::In => Op::CmpIn,
        CmpOp::NotIn => Op::CmpNotIn,
    }
}
