//! Abstract syntax tree (AST) definitions for parsed Jinja2 templates.

use crate::error::Span;

/// Parsed Jinja2 template AST.
#[derive(Debug, Clone, PartialEq)]
pub struct TemplateAst {
    /// Top-level statements in source order.
    pub body: Vec<Stmt>,
}

impl TemplateAst {
    /// Construct a [`TemplateAst`] from a list of top-level statements.
    #[must_use]
    pub const fn new(body: Vec<Stmt>) -> Self {
        Self { body }
    }
}

/// A statement node paired with its source [`Span`].
#[derive(Debug, Clone, PartialEq)]
pub struct Stmt {
    /// Statement variant and payload.
    pub kind: StmtKind,
    /// Start location of the statement in the template source.
    pub span: Span,
}

impl Stmt {
    /// Construct a new [`Stmt`].
    #[must_use]
    pub const fn new(kind: StmtKind, span: Span) -> Self {
        Self { kind, span }
    }

    /// Consume this statement and return its [`StmtKind`] without cloning.
    #[must_use]
    pub fn into_kind(mut self) -> StmtKind {
        std::mem::replace(&mut self.kind, StmtKind::Break)
    }
}

impl Drop for Stmt {
    fn drop(&mut self) {
        // Iteratively drain nested statement lists so deeply nested trees
        // never overflow the call stack on drop.
        let mut stack = Vec::new();
        drain_stmt_children(&mut self.kind, &mut stack);
        while let Some(mut stmt) = stack.pop() {
            drain_stmt_children(&mut stmt.kind, &mut stack);
        }
    }
}

fn drain_stmt_children(kind: &mut StmtKind, out: &mut Vec<Stmt>) {
    match kind {
        StmtKind::If {
            branches,
            else_body,
        } => {
            for (_, body) in branches.iter_mut() {
                out.append(body);
            }
            out.append(else_body);
        }
        StmtKind::For {
            body, else_body, ..
        } => {
            out.append(body);
            out.append(else_body);
        }
        StmtKind::SetBlock { body, .. }
        | StmtKind::Macro { body, .. }
        | StmtKind::Call { body, .. }
        | StmtKind::With { body, .. }
        | StmtKind::Filter { body, .. }
        | StmtKind::Generation { body } => {
            out.append(body);
        }
        StmtKind::Text(_)
        | StmtKind::Output(_)
        | StmtKind::Break
        | StmtKind::Continue
        | StmtKind::Set { .. }
        | StmtKind::Do(_) => {}
    }
}

/// Statement variants supported by the Jinja2 engine.
#[derive(Debug, Clone, PartialEq)]
pub enum StmtKind {
    /// Literal template text outside tags.
    Text(String),
    /// Variable output tag (`{{ expr }}`).
    Output(Expr),
    /// Conditional block (`{% if %}...{% elif %}...{% else %}...{% endif %}`).
    ///
    /// `elif` branches are stored flat in `branches` so long chains stay O(1) deep.
    If {
        /// Ordered `(condition, body)` pairs for the initial `if` and each `elif`.
        branches: Vec<(Expr, Vec<Stmt>)>,
        /// Optional `else` body (empty when omitted).
        else_body: Vec<Stmt>,
    },
    /// Loop block (`{% for target in iter [if filter] [recursive] %}...{% else %}...{% endfor %}`).
    For {
        /// Loop variable binding target.
        target: Target,
        /// Iterable expression.
        iter: Expr,
        /// Optional `if` guard expression.
        filter: Option<Expr>,
        /// Whether `recursive` was specified on the loop.
        recursive: bool,
        /// Loop body statements.
        body: Vec<Stmt>,
        /// Optional `else` body executed when the loop runs zero iterations.
        else_body: Vec<Stmt>,
    },
    /// Loop exit statement (`{% break %}`).
    Break,
    /// Loop continuation statement (`{% continue %}`).
    Continue,
    /// Expression assignment (`{% set target = value %}`).
    Set {
        /// Assignment target (`x`, `a, b`, or `ns.attr`).
        target: Target,
        /// Assigned value expression.
        value: Expr,
    },
    /// Block assignment (`{% set target [| filter ...] %}...{% endset %}`).
    SetBlock {
        /// Assignment target (`x` or `ns.attr`).
        target: Target,
        /// Optional filters applied to the captured block output.
        filters: Vec<FilterCall>,
        /// Body statements captured into the target.
        body: Vec<Stmt>,
    },
    /// Macro definition (`{% macro name(params) %}...{% endmacro %}`).
    Macro {
        /// Macro name.
        name: String,
        /// Formal parameters and optional defaults.
        params: Vec<MacroParam>,
        /// Macro body statements.
        body: Vec<Stmt>,
    },
    /// Macro caller block (`{% call[(caller_params)] callee(args) %}...{% endcall %}`).
    Call {
        /// Callee expression (typically a macro name or attribute).
        callee: Expr,
        /// Arguments passed to `callee`.
        args: Vec<CallArg>,
        /// Formal parameters accepted by `caller(...)`.
        caller_params: Vec<MacroParam>,
        /// Body rendered when the macro invokes `caller(...)`.
        body: Vec<Stmt>,
    },
    /// Scoped binding block (`{% with [a = 1, b = 2] %}...{% endwith %}`).
    With {
        /// Variable bindings introduced in the block scope.
        bindings: Vec<WithBinding>,
        /// Block body statements.
        body: Vec<Stmt>,
    },
    /// Filter block (`{% filter name(args) [| ...] %}...{% endfilter %}`).
    Filter {
        /// One or more filters applied in order to the rendered body.
        filters: Vec<FilterCall>,
        /// Block body statements.
        body: Vec<Stmt>,
    },
    /// Expression statement (`{% do expr %}`).
    Do(Expr),
    /// Native Hugging Face assistant generation block (`{% generation %}...{% endgeneration %}`).
    Generation {
        /// Block body statements.
        body: Vec<Stmt>,
    },
}

/// A formal parameter in a `{% macro %}` or `{% call(...) %}` signature.
#[derive(Debug, Clone, PartialEq)]
pub struct MacroParam {
    /// Parameter name.
    pub name: String,
    /// Optional default value expression.
    pub default: Option<Expr>,
    /// Start location of the parameter name.
    pub span: Span,
}

/// A variable binding in a `{% with %}` block.
#[derive(Debug, Clone, PartialEq)]
pub struct WithBinding {
    /// Bound variable name.
    pub name: String,
    /// Value expression.
    pub value: Expr,
    /// Start location of the variable name.
    pub span: Span,
}

/// A filter invocation (used in `{% filter %}` and `{% set x | ... %}` blocks).
#[derive(Debug, Clone, PartialEq)]
pub struct FilterCall {
    /// Filter name.
    pub name: String,
    /// Filter arguments (excluding the piped input value).
    pub args: Vec<CallArg>,
    /// Start location of the filter name.
    pub span: Span,
}

/// Assignment or loop-variable target paired with its source [`Span`].
#[derive(Debug, Clone, PartialEq)]
pub struct Target {
    /// Target variant.
    pub kind: TargetKind,
    /// Start location of the target in the template source.
    pub span: Span,
}

impl Target {
    /// Construct a new [`Target`].
    #[must_use]
    pub const fn new(kind: TargetKind, span: Span) -> Self {
        Self { kind, span }
    }
}

/// Kind of assignment or loop-variable target.
#[derive(Debug, Clone, PartialEq)]
pub enum TargetKind {
    /// Simple variable name (`x`).
    Name(String),
    /// Tuple unpacking target (`a, b` or `(a, (b, c))`).
    Tuple(Vec<Target>),
    /// Namespace attribute assignment (`ns.attr`).
    Attr {
        /// Namespace variable name.
        namespace: String,
        /// Attribute name on the namespace.
        attr: String,
    },
}

/// An expression node paired with its source [`Span`].
#[derive(Debug, Clone, PartialEq)]
pub struct Expr {
    /// Expression variant and payload.
    pub kind: ExprKind,
    /// Start location of the expression in the template source.
    pub span: Span,
}

impl Expr {
    /// Construct a new [`Expr`].
    #[must_use]
    pub const fn new(kind: ExprKind, span: Span) -> Self {
        Self { kind, span }
    }

    /// Consume this expression and return its [`ExprKind`] without cloning.
    #[must_use]
    pub fn into_kind(mut self) -> ExprKind {
        std::mem::replace(&mut self.kind, ExprKind::Const(Const::None))
    }
}

impl Drop for Expr {
    fn drop(&mut self) {
        // Iteratively drain child expressions so long flat operator chains
        // (e.g. `1 + 1 + ... + 1` or `---...x`) never overflow the stack on drop.
        let mut stack = Vec::new();
        drain_expr_children(&mut self.kind, &mut stack);
        while let Some(mut expr) = stack.pop() {
            drain_expr_children(&mut expr.kind, &mut stack);
        }
    }
}

fn drain_expr_children(kind: &mut ExprKind, out: &mut Vec<Expr>) {
    let dummy_span = Span::new(0, 1, 1);
    let dummy = || Expr::new(ExprKind::Const(Const::None), dummy_span);

    match kind {
        ExprKind::Const(_) | ExprKind::Var(_) => {}
        ExprKind::List(items) | ExprKind::Tuple(items) => {
            out.append(items);
        }
        ExprKind::Dict(entries) => {
            for (k, v) in entries.drain(..) {
                out.push(k);
                out.push(v);
            }
        }
        ExprKind::UnaryOp { expr, .. } => {
            out.push(std::mem::replace(expr.as_mut(), dummy()));
        }
        ExprKind::BinOp { left, right, .. } => {
            out.push(std::mem::replace(left.as_mut(), dummy()));
            out.push(std::mem::replace(right.as_mut(), dummy()));
        }
        ExprKind::Compare { left, ops } => {
            out.push(std::mem::replace(left.as_mut(), dummy()));
            for (_, rhs) in ops.drain(..) {
                out.push(rhs);
            }
        }
        ExprKind::IfExpr {
            cond,
            then_expr,
            else_expr,
        } => {
            out.push(std::mem::replace(cond.as_mut(), dummy()));
            out.push(std::mem::replace(then_expr.as_mut(), dummy()));
            if let Some(el) = else_expr.take() {
                out.push(*el);
            }
        }
        ExprKind::GetAttr { expr, .. } => {
            out.push(std::mem::replace(expr.as_mut(), dummy()));
        }
        ExprKind::GetItem { expr, index } => {
            out.push(std::mem::replace(expr.as_mut(), dummy()));
            out.push(std::mem::replace(index.as_mut(), dummy()));
        }
        ExprKind::Slice {
            expr,
            start,
            stop,
            step,
        } => {
            out.push(std::mem::replace(expr.as_mut(), dummy()));
            if let Some(s) = start.take() {
                out.push(*s);
            }
            if let Some(s) = stop.take() {
                out.push(*s);
            }
            if let Some(s) = step.take() {
                out.push(*s);
            }
        }
        ExprKind::Call { callee, args } => {
            out.push(std::mem::replace(callee.as_mut(), dummy()));
            drain_call_args(args, out);
        }
        ExprKind::Filter { expr, args, .. } | ExprKind::Test { expr, args, .. } => {
            out.push(std::mem::replace(expr.as_mut(), dummy()));
            drain_call_args(args, out);
        }
    }
}

fn drain_call_args(args: &mut Vec<CallArg>, out: &mut Vec<Expr>) {
    for arg in args.drain(..) {
        match arg {
            CallArg::Positional(e)
            | CallArg::Keyword { value: e, .. }
            | CallArg::StarArgs(e)
            | CallArg::KwArgs(e) => out.push(e),
        }
    }
}

/// Expression variants supported by the Jinja2 engine.
#[derive(Debug, Clone, PartialEq)]
pub enum ExprKind {
    /// Literal constant (`none`, `true`, `false`, int, float, string).
    Const(Const),
    /// Variable reference.
    Var(String),
    /// List literal (`[a, b]`).
    List(Vec<Expr>),
    /// Tuple literal (`()`, `(a,)`, `(a, b)`, or bare `a, b`).
    Tuple(Vec<Expr>),
    /// Dictionary literal (`{k: v, ...}`), preserving source entry order.
    Dict(Vec<(Expr, Expr)>),
    /// Unary prefix operation (`not x`, `-x`, `+x`).
    UnaryOp {
        /// Unary operator.
        op: UnaryOp,
        /// Operand expression.
        expr: Box<Expr>,
    },
    /// Binary operation (`or`, `and`, `~`, `+`, `-`, `*`, `/`, `//`, `%`, `**`).
    BinOp {
        /// Binary operator.
        op: BinOp,
        /// Left-hand operand.
        left: Box<Expr>,
        /// Right-hand operand.
        right: Box<Expr>,
    },
    /// Comparison chain (`a == b`, `0 <= x < 10`, `x in y`, `x not in y`).
    Compare {
        /// Leftmost operand.
        left: Box<Expr>,
        /// One or more `(operator, right_operand)` pairs evaluated left-to-right.
        ops: Vec<(CmpOp, Expr)>,
    },
    /// Inline conditional expression (`then_expr if cond [else else_expr]`).
    IfExpr {
        /// Condition expression.
        cond: Box<Expr>,
        /// Value evaluated when `cond` is truthy.
        then_expr: Box<Expr>,
        /// Optional value evaluated when `cond` is falsy (`None` yields `Undefined`).
        else_expr: Option<Box<Expr>>,
    },
    /// Attribute access (`expr.attr`).
    GetAttr {
        /// Target object expression.
        expr: Box<Expr>,
        /// Attribute name.
        attr: String,
    },
    /// Subscript access (`expr[index]` or `expr.0`).
    GetItem {
        /// Target sequence or mapping expression.
        expr: Box<Expr>,
        /// Index or key expression.
        index: Box<Expr>,
    },
    /// Slice access (`expr[start:stop:step]`).
    Slice {
        /// Target sequence expression.
        expr: Box<Expr>,
        /// Optional slice start.
        start: Option<Box<Expr>>,
        /// Optional slice stop.
        stop: Option<Box<Expr>>,
        /// Optional slice step.
        step: Option<Box<Expr>>,
    },
    /// Function or method call (`callee(args...)`).
    Call {
        /// Callee expression.
        callee: Box<Expr>,
        /// Call arguments.
        args: Vec<CallArg>,
    },
    /// Filter application (`expr | name[(args...)]`).
    Filter {
        /// Input expression.
        expr: Box<Expr>,
        /// Filter name.
        name: String,
        /// Additional filter arguments.
        args: Vec<CallArg>,
    },
    /// Test application (`expr is [not] name[(args...) | arg]`).
    Test {
        /// Input expression.
        expr: Box<Expr>,
        /// Test name.
        name: String,
        /// Additional test arguments.
        args: Vec<CallArg>,
        /// Whether `is not` was used.
        negated: bool,
    },
}

/// Literal constant value in the AST.
#[derive(Debug, Clone, PartialEq)]
pub enum Const {
    /// Null literal (`none` / `None`).
    None,
    /// Boolean literal (`true` / `True` / `false` / `False`).
    Bool(bool),
    /// Integer literal.
    Int(i128),
    /// Floating-point literal.
    Float(f64),
    /// String literal.
    Str(String),
}

/// Unary prefix operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnaryOp {
    /// Logical negation (`not x`).
    Not,
    /// Numeric negation (`-x`).
    Neg,
    /// Unary plus (`+x`).
    Pos,
}

/// Binary operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BinOp {
    /// Logical disjunction (`or`).
    Or,
    /// Logical conjunction (`and`).
    And,
    /// String concatenation (`~`).
    Concat,
    /// Addition (`+`).
    Add,
    /// Subtraction (`-`).
    Sub,
    /// Multiplication (`*`).
    Mul,
    /// True division (`/`).
    Div,
    /// Floor division (`//`).
    FloorDiv,
    /// Modulo / printf formatting (`%`).
    Mod,
    /// Exponentiation (`**`).
    Pow,
}

/// Comparison operator used in [`ExprKind::Compare`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CmpOp {
    /// Equal (`==`).
    Eq,
    /// Not equal (`!=`).
    Ne,
    /// Less than (`<`).
    Lt,
    /// Less than or equal (`<=`).
    Le,
    /// Greater than (`>`).
    Gt,
    /// Greater than or equal (`>=`).
    Ge,
    /// Membership (`in`).
    In,
    /// Negated membership (`not in`).
    NotIn,
}

/// An argument in a function, method, filter, or test call.
#[derive(Debug, Clone, PartialEq)]
pub enum CallArg {
    /// Positional argument (`expr`).
    Positional(Expr),
    /// Keyword argument (`name=expr`).
    Keyword {
        /// Argument name.
        name: String,
        /// Argument value expression.
        value: Expr,
        /// Start location of the argument name.
        span: Span,
    },
    /// Starred positional unpacking (`*expr`).
    StarArgs(Expr),
    /// Double-starred keyword unpacking (`**expr`).
    KwArgs(Expr),
}
