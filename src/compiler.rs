//! Bytecode compiler translating [`TemplateAst`] into an immutable,
//! `Send + Sync` [`CompiledTemplate`].

pub mod bytecode;
mod expr;
#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::sync::Arc;

pub use bytecode::{
    ArgKind,
    ArgSpec,
    Chunk,
    CompiledTemplate,
    ConstValue,
    MacroDef,
    MacroParamMeta,
    Op,
};

use crate::ast::{
    CallArg,
    Expr,
    FilterCall,
    MacroParam,
    Stmt,
    StmtKind,
    Target,
    TargetKind,
    TemplateAst,
};
use crate::error::{
    Error,
    ErrorKind,
    Span,
};
use crate::lexer::WhitespaceConfig;
use crate::limits::Limits;
use crate::parser::{
    ParseOptions,
    parse,
    parse_with_options,
};

/// Parse and compile a Jinja2 template source string into a [`CompiledTemplate`].
///
/// # Errors
///
/// Returns lexer, parser, or compiler errors (e.g., [`ErrorKind::TemplateTooLarge`],
/// [`ErrorKind::MaxDepthExceeded`], or [`ErrorKind::Syntax`]).
pub fn compile_source(
    source: &str,
    whitespace: WhitespaceConfig,
    limits: &Limits,
) -> Result<CompiledTemplate, Error> {
    let ast = parse(source, whitespace, limits)?;
    compile(&ast, limits)
}

/// Parse and compile a named Jinja2 template source string with explicit
/// [`ParseOptions`].
///
/// # Errors
///
/// Returns lexer, parser, or compiler errors (e.g., [`ErrorKind::TemplateTooLarge`],
/// [`ErrorKind::MaxDepthExceeded`], or [`ErrorKind::Syntax`]).
pub fn compile_named_source(
    name: &str,
    source: &str,
    whitespace: WhitespaceConfig,
    limits: &Limits,
    options: ParseOptions,
) -> Result<CompiledTemplate, Error> {
    let ast = parse_with_options(source, whitespace, limits, options)?;
    compile_named(name, &ast, limits)
}

/// Compile a parsed [`TemplateAst`] into an immutable [`CompiledTemplate`].
///
/// # Errors
///
/// Returns [`ErrorKind::Syntax`] for invalid control flow (such as `break` or
/// `continue` outside a loop), [`ErrorKind::MaxDepthExceeded`] if nesting
/// exceeds `limits.max_ast_depth`, or [`ErrorKind::LimitExceeded`] if bytecode
/// tables overflow 32-bit indices.
pub fn compile(ast: &TemplateAst, limits: &Limits) -> Result<CompiledTemplate, Error> {
    compile_named("<template>", ast, limits)
}

/// Compile a parsed [`TemplateAst`] under a caller-supplied template `name`.
///
/// # Errors
///
/// Returns [`ErrorKind::Syntax`] for invalid control flow,
/// [`ErrorKind::MaxDepthExceeded`] if nesting exceeds `limits.max_ast_depth`,
/// or [`ErrorKind::LimitExceeded`] if bytecode tables overflow 32-bit indices.
pub fn compile_named(
    name: &str,
    ast: &TemplateAst,
    limits: &Limits,
) -> Result<CompiledTemplate, Error> {
    let mut compiler = Compiler {
        chunks: Vec::new(),
        limits,
    };
    let main_id = compiler.reserve_chunk(name);
    let mut builder = ChunkBuilder::new(name);
    compiler.compile_stmts(&mut builder, &ast.body, 0)?;
    let end_span = ast
        .body
        .last()
        .map_or_else(|| Span::new(0, 1, 1), |s| s.span);
    builder.emit(Op::Return, end_span);
    compiler.finish_chunk(main_id, builder);
    Ok(CompiledTemplate::new(compiler.into_chunks()))
}

struct Compiler<'a> {
    chunks: Vec<Option<Chunk>>,
    limits: &'a Limits,
}

impl Compiler<'_> {
    fn reserve_chunk(&mut self, _name: &str) -> usize {
        let id = self.chunks.len();
        self.chunks.push(None);
        id
    }

    fn finish_chunk(&mut self, id: usize, builder: ChunkBuilder) {
        self.chunks[id] = Some(builder.finish());
    }

    fn into_chunks(self) -> Vec<Chunk> {
        self.chunks
            .into_iter()
            .map(|c| c.expect("all reserved chunks must be finalized"))
            .collect()
    }

    fn compile_stmts(
        &mut self,
        builder: &mut ChunkBuilder,
        stmts: &[Stmt],
        depth: usize,
    ) -> Result<(), Error> {
        self.limits.check_ast_depth(depth)?;
        for stmt in stmts {
            self.compile_stmt(builder, stmt, depth)?;
        }
        Ok(())
    }

    fn compile_stmt(
        &mut self,
        builder: &mut ChunkBuilder,
        stmt: &Stmt,
        depth: usize,
    ) -> Result<(), Error> {
        let span = stmt.span;
        match &stmt.kind {
            StmtKind::Text(text) => {
                if !text.is_empty() {
                    let idx = builder.add_const(ConstValue::Str(text.as_str().into()))?;
                    builder.emit(Op::EmitText(idx), span);
                }
            }
            StmtKind::Output(expr) => {
                builder.compile_expr(expr)?;
                builder.emit(Op::EmitValue, span);
            }
            StmtKind::Do(expr) => {
                builder.compile_expr(expr)?;
                builder.emit(Op::Pop, span);
            }
            StmtKind::If {
                branches,
                else_body,
            } => {
                let mut end_jumps = Vec::with_capacity(branches.len());
                for (cond, body) in branches {
                    builder.compile_expr(cond)?;
                    let false_jump = builder.emit_jump(Op::JumpIfFalse, cond.span);
                    self.compile_stmts(builder, body, depth + 1)?;
                    let end_jump = builder.emit_jump(Op::Jump, span);
                    end_jumps.push(end_jump);
                    builder.patch_jump(false_jump)?;
                }
                if !else_body.is_empty() {
                    self.compile_stmts(builder, else_body, depth + 1)?;
                }
                for jump in end_jumps {
                    builder.patch_jump(jump)?;
                }
            }
            StmtKind::For {
                target,
                iter,
                filter,
                recursive,
                body,
                else_body,
            } => {
                if *recursive {
                    let chunk_id = self.compile_recursive_loop_chunk(
                        target,
                        filter.as_ref(),
                        body,
                        else_body,
                        span,
                        depth + 1,
                    )?;
                    builder.compile_expr(iter)?;
                    let chunk_u32 = u32::try_from(chunk_id)
                        .map_err(|_| builder.too_large(span, "chunk table"))?;
                    builder.emit(Op::RunRecursiveLoop(chunk_u32), span);
                } else {
                    builder.compile_expr(iter)?;
                    self.compile_for_body(
                        builder,
                        target,
                        filter.as_ref(),
                        None,
                        body,
                        else_body,
                        span,
                        depth + 1,
                    )?;
                }
            }
            StmtKind::Break => {
                let Some(loop_ctx) = builder.loops.last() else {
                    return Err(
                        Error::new(ErrorKind::Syntax, "'break' outside loop").with_span(span)
                    );
                };
                let scopes_to_pop = builder.scope_depth - loop_ctx.scope_depth;
                let gens_to_exit = builder.gen_depth - loop_ctx.gen_depth;
                let captures_to_pop = builder.capture_depth - loop_ctx.capture_depth;
                emit_unwind(builder, scopes_to_pop, gens_to_exit, captures_to_pop, span);
                let jmp = builder.emit_jump(Op::Jump, span);
                builder
                    .loops
                    .last_mut()
                    .expect("checked above")
                    .break_jumps
                    .push(jmp);
            }
            StmtKind::Continue => {
                let Some(loop_ctx) = builder.loops.last() else {
                    return Err(
                        Error::new(ErrorKind::Syntax, "'continue' outside loop").with_span(span)
                    );
                };
                let scopes_to_pop = builder.scope_depth - loop_ctx.scope_depth;
                let gens_to_exit = builder.gen_depth - loop_ctx.gen_depth;
                let captures_to_pop = builder.capture_depth - loop_ctx.capture_depth;
                let continue_target = loop_ctx.continue_target;
                emit_unwind(builder, scopes_to_pop, gens_to_exit, captures_to_pop, span);
                builder.emit(Op::Jump(continue_target), span);
            }
            StmtKind::Set { target, value } => {
                builder.compile_expr(value)?;
                compile_target_store(builder, target)?;
            }
            StmtKind::SetBlock {
                target,
                filters,
                body,
            } => {
                builder.emit(Op::PushCapture, span);
                builder.capture_depth += 1;
                self.compile_stmts(builder, body, depth + 1)?;
                builder.capture_depth -= 1;
                builder.emit(Op::PopCapture, span);
                compile_filter_chain(builder, filters)?;
                compile_target_store(builder, target)?;
            }
            StmtKind::Macro { name, params, body } => {
                let chunk_id = self.compile_macro_chunk(name, body, span, depth + 1)?;
                let (macro_idx, num_defaults) =
                    register_macro(builder, name, chunk_id, params, false, span)?;
                builder.emit(
                    Op::MakeMacro {
                        macro_idx,
                        num_defaults,
                    },
                    span,
                );
                let name_idx = builder.add_name(name)?;
                builder.emit(Op::StoreVar(name_idx), span);
            }
            StmtKind::Call {
                callee,
                args,
                caller_params,
                body,
            } => {
                let chunk_id = self.compile_macro_chunk("caller", body, span, depth + 1)?;
                builder.compile_expr(callee)?;
                compile_call_args(builder, args)?;
                let arg_spec_idx = builder.build_arg_spec(args, span)?;
                let (caller_macro_idx, num_caller_defaults) =
                    register_macro(builder, "caller", chunk_id, caller_params, true, span)?;
                builder.emit(
                    Op::CallWithCaller {
                        caller_macro_idx,
                        num_caller_defaults,
                        arg_spec_idx,
                    },
                    span,
                );
                builder.emit(Op::EmitValue, span);
            }
            StmtKind::With { bindings, body } => {
                // Evaluate all RHS expressions in the enclosing scope first.
                for binding in bindings {
                    builder.compile_expr(&binding.value)?;
                }
                builder.emit(Op::PushScope, span);
                builder.scope_depth += 1;
                for binding in bindings.iter().rev() {
                    let idx = builder.add_name(&binding.name)?;
                    builder.emit(Op::StoreVar(idx), binding.span);
                }
                self.compile_stmts(builder, body, depth + 1)?;
                builder.scope_depth -= 1;
                builder.emit(Op::PopScope, span);
            }
            StmtKind::Filter { filters, body } => {
                builder.emit(Op::PushCapture, span);
                builder.capture_depth += 1;
                self.compile_stmts(builder, body, depth + 1)?;
                builder.capture_depth -= 1;
                builder.emit(Op::PopCapture, span);
                compile_filter_chain(builder, filters)?;
                builder.emit(Op::EmitValue, span);
            }
            StmtKind::Generation { body } => {
                builder.emit(Op::EnterGeneration, span);
                builder.gen_depth += 1;
                self.compile_stmts(builder, body, depth + 1)?;
                builder.gen_depth -= 1;
                builder.emit(Op::ExitGeneration, span);
            }
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "compiles a for-loop body with optional filter, recursive chunk id, and else body"
    )]
    fn compile_for_body(
        &mut self,
        builder: &mut ChunkBuilder,
        target: &Target,
        filter: Option<&Expr>,
        recursive_chunk: Option<u32>,
        body: &[Stmt],
        else_body: &[Stmt],
        span: Span,
        depth: usize,
    ) -> Result<(), Error> {
        // Optional `if` filter pre-pass so loop.length / loop.last / loop.nextitem
        // and `else` reflect the filtered sequence (matching Jinja2 3.1.6).
        if let Some(filter_expr) = filter {
            builder.emit(Op::PushFilterIter, span);
            let filter_start = builder.current_ip_u32(span)?;
            let filter_done = builder.emit_jump(Op::FilterIterNext, span);
            builder.emit(Op::PushScope, span);
            compile_target_store(builder, target)?;
            builder.compile_expr(filter_expr)?;
            builder.emit(Op::PopScope, span);
            builder.emit(Op::FilterIterKeep, filter_expr.span);
            builder.emit(Op::Jump(filter_start), span);
            builder.patch_jump(filter_done)?;
            builder.emit(Op::FinishFilterIter, span);
        }

        builder.emit(Op::PushLoop { recursive_chunk }, span);
        let loop_start = builder.current_ip_u32(span)?;
        let exhausted_jump = builder.emit_jump(Op::LoopNext, span);

        // `LoopNext` pushes the per-iteration lexical scope (binding `loop`) when advancing.
        builder.scope_depth += 1;
        compile_target_store(builder, target)?;

        builder.loops.push(LoopCompileFrame {
            continue_target: loop_start,
            break_jumps: Vec::new(),
            scope_depth: builder.scope_depth - 1,
            gen_depth: builder.gen_depth,
            capture_depth: builder.capture_depth,
        });

        self.compile_stmts(builder, body, depth)?;

        let frame = builder.loops.pop().expect("loop frame pushed above");
        builder.scope_depth -= 1;
        builder.emit(Op::PopScope, span);
        builder.emit(Op::Jump(loop_start), span);

        // Exhausted path (normal loop exit): run `else_body` if loop ran 0 iterations.
        builder.patch_jump(exhausted_jump)?;
        if !else_body.is_empty() {
            let skip_else = builder.emit_jump(Op::JumpIfLoopIterated, span);
            self.compile_stmts(builder, else_body, depth)?;
            builder.patch_jump(skip_else)?;
        }

        // Break targets jump here (skipping `else_body`, landing on `PopLoop`).
        for brk in frame.break_jumps {
            builder.patch_jump(brk)?;
        }
        builder.emit(Op::PopLoop, span);
        Ok(())
    }

    fn compile_recursive_loop_chunk(
        &mut self,
        target: &Target,
        filter: Option<&Expr>,
        body: &[Stmt],
        else_body: &[Stmt],
        span: Span,
        depth: usize,
    ) -> Result<usize, Error> {
        let chunk_id = self.reserve_chunk("<loop>");
        let chunk_u32 = u32::try_from(chunk_id)
            .map_err(|_| Error::new(ErrorKind::LimitExceeded, "too many chunks").with_span(span))?;
        let mut loop_builder = ChunkBuilder::new("<loop>");
        self.compile_for_body(
            &mut loop_builder,
            target,
            filter,
            Some(chunk_u32),
            body,
            else_body,
            span,
            depth,
        )?;
        loop_builder.emit(Op::Return, span);
        self.finish_chunk(chunk_id, loop_builder);
        Ok(chunk_id)
    }

    fn compile_macro_chunk(
        &mut self,
        name: &str,
        body: &[Stmt],
        span: Span,
        depth: usize,
    ) -> Result<usize, Error> {
        let chunk_id = self.reserve_chunk(name);
        let mut macro_builder = ChunkBuilder::new(name);
        self.compile_stmts(&mut macro_builder, body, depth)?;
        macro_builder.emit(Op::Return, span);
        self.finish_chunk(chunk_id, macro_builder);
        Ok(chunk_id)
    }
}

fn compile_call_args(builder: &mut ChunkBuilder, args: &[CallArg]) -> Result<(), Error> {
    for arg in args {
        let expr = match arg {
            CallArg::Positional(e)
            | CallArg::Keyword { value: e, .. }
            | CallArg::StarArgs(e)
            | CallArg::KwArgs(e) => e,
        };
        builder.compile_expr(expr)?;
    }
    Ok(())
}

fn compile_filter_chain(builder: &mut ChunkBuilder, filters: &[FilterCall]) -> Result<(), Error> {
    for filter in filters {
        compile_call_args(builder, &filter.args)?;
        let filter_name = builder.add_name(&filter.name)?;
        let arg_spec_idx = builder.build_arg_spec(&filter.args, filter.span)?;
        builder.emit(
            Op::ApplyFilter {
                filter_name,
                arg_spec_idx,
            },
            filter.span,
        );
    }
    Ok(())
}

fn register_macro(
    builder: &mut ChunkBuilder,
    name: &str,
    chunk_id: usize,
    params: &[MacroParam],
    capture_locals: bool,
    span: Span,
) -> Result<(u32, u32), Error> {
    let mut meta = Vec::with_capacity(params.len());
    let mut num_defaults: u32 = 0;
    for param in params {
        let has_default = if let Some(default_expr) = &param.default {
            builder.compile_expr(default_expr)?;
            num_defaults = num_defaults
                .checked_add(1)
                .ok_or_else(|| builder.too_large(param.span, "macro defaults"))?;
            true
        } else {
            false
        };
        meta.push(MacroParamMeta {
            name: Arc::from(param.name.as_str()),
            has_default,
        });
    }
    let macro_idx = builder.add_macro(
        MacroDef {
            name: Arc::from(name),
            chunk_id,
            params: meta.into_boxed_slice(),
            capture_locals,
        },
        span,
    )?;
    Ok((macro_idx, num_defaults))
}

fn compile_target_store(builder: &mut ChunkBuilder, root: &Target) -> Result<(), Error> {
    let mut stack = vec![root];
    while let Some(target) = stack.pop() {
        match &target.kind {
            TargetKind::Name(name) => {
                let idx = builder.add_name(name)?;
                builder.emit(Op::StoreVar(idx), target.span);
            }
            TargetKind::Attr { namespace, attr } => {
                let ns = builder.add_name(namespace)?;
                let attr_idx = builder.add_name(attr)?;
                builder.emit(Op::SetNsAttr { ns, attr: attr_idx }, target.span);
            }
            TargetKind::Tuple(items) => {
                let count = u32::try_from(items.len())
                    .map_err(|_| builder.too_large(target.span, "unpack target"))?;
                builder.emit(Op::Unpack(count), target.span);
                for item in items.iter().rev() {
                    stack.push(item);
                }
            }
        }
    }
    Ok(())
}

fn emit_unwind(
    builder: &mut ChunkBuilder,
    scopes: usize,
    gens: usize,
    captures: usize,
    span: Span,
) {
    for _ in 0..captures {
        builder.emit(Op::PopCapture, span);
        builder.emit(Op::Pop, span);
    }
    for _ in 0..gens {
        builder.emit(Op::ExitGeneration, span);
    }
    for _ in 0..scopes {
        builder.emit(Op::PopScope, span);
    }
}

struct LoopCompileFrame {
    continue_target: u32,
    break_jumps: Vec<usize>,
    scope_depth: usize,
    gen_depth: usize,
    capture_depth: usize,
}

pub(crate) struct ChunkBuilder {
    name: Arc<str>,
    code: Vec<Op>,
    spans: Vec<Span>,
    constants: Vec<ConstValue>,
    names: Vec<Arc<str>>,
    name_map: HashMap<Arc<str>, u32>,
    arg_specs: Vec<ArgSpec>,
    macros: Vec<MacroDef>,
    loops: Vec<LoopCompileFrame>,
    scope_depth: usize,
    gen_depth: usize,
    capture_depth: usize,
}

impl ChunkBuilder {
    fn new(name: &str) -> Self {
        Self {
            name: Arc::from(name),
            code: Vec::new(),
            spans: Vec::new(),
            constants: Vec::new(),
            names: Vec::new(),
            name_map: HashMap::new(),
            arg_specs: Vec::new(),
            macros: Vec::new(),
            loops: Vec::new(),
            scope_depth: 0,
            gen_depth: 0,
            capture_depth: 0,
        }
    }

    pub(crate) fn emit(&mut self, op: Op, span: Span) {
        self.code.push(op);
        self.spans.push(span);
    }

    pub(crate) fn emit_jump(&mut self, make_op: fn(u32) -> Op, span: Span) -> usize {
        let idx = self.code.len();
        self.emit(make_op(u32::MAX), span);
        idx
    }

    pub(crate) fn patch_jump(&mut self, jump_idx: usize) -> Result<(), Error> {
        let span = self.spans[jump_idx];
        let target = self.current_ip_u32(span)?;
        match &mut self.code[jump_idx] {
            Op::Jump(t)
            | Op::JumpIfFalse(t)
            | Op::JumpIfFalseOrPop(t)
            | Op::JumpIfTrueOrPop(t)
            | Op::FilterIterNext(t)
            | Op::LoopNext(t)
            | Op::JumpIfLoopIterated(t) => *t = target,
            other => unreachable!("attempted to patch non-jump instruction {other:?}"),
        }
        Ok(())
    }

    fn current_ip_u32(&self, span: Span) -> Result<u32, Error> {
        u32::try_from(self.code.len()).map_err(|_| self.too_large(span, "bytecode chunk"))
    }

    pub(crate) fn add_const(&mut self, value: ConstValue) -> Result<u32, Error> {
        let idx = u32::try_from(self.constants.len()).map_err(|_| {
            Error::new(
                ErrorKind::LimitExceeded,
                "constant pool exceeded 32-bit index limit",
            )
        })?;
        self.constants.push(value);
        Ok(idx)
    }

    pub(crate) fn add_name(&mut self, name: &str) -> Result<u32, Error> {
        if let Some(&idx) = self.name_map.get(name) {
            return Ok(idx);
        }
        let idx = u32::try_from(self.names.len()).map_err(|_| {
            Error::new(
                ErrorKind::LimitExceeded,
                "name table exceeded 32-bit index limit",
            )
        })?;
        let arc: Arc<str> = Arc::from(name);
        self.names.push(Arc::clone(&arc));
        self.name_map.insert(arc, idx);
        Ok(idx)
    }

    pub(crate) fn add_arg_spec(&mut self, spec: ArgSpec, span: Span) -> Result<u32, Error> {
        let idx = u32::try_from(self.arg_specs.len())
            .map_err(|_| self.too_large(span, "argument spec table"))?;
        self.arg_specs.push(spec);
        Ok(idx)
    }

    fn add_macro(&mut self, def: MacroDef, span: Span) -> Result<u32, Error> {
        let idx =
            u32::try_from(self.macros.len()).map_err(|_| self.too_large(span, "macro table"))?;
        self.macros.push(def);
        Ok(idx)
    }

    pub(crate) fn too_large(&self, span: Span, what: &str) -> Error {
        Error::new(
            ErrorKind::LimitExceeded,
            format!("{what} in '{}' exceeds 32-bit index limit", self.name),
        )
        .with_span(span)
    }

    fn finish(self) -> Chunk {
        Chunk {
            name: self.name,
            code: self.code.into_boxed_slice(),
            spans: self.spans.into_boxed_slice(),
            constants: self.constants.into_boxed_slice(),
            names: self.names.into_boxed_slice(),
            arg_specs: self.arg_specs.into_boxed_slice(),
            macros: self.macros.into_boxed_slice(),
        }
    }
}
