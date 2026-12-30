//! Iterative, depth-bounded assignment and loop-variable target parser.

use crate::ast::{
    Target,
    TargetKind,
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

struct ParenTarget {
    open_span: Span,
    items: Vec<Target>,
    is_tuple: bool,
}

impl Parser<'_> {
    /// Parse an assignment or loop-variable target (`x`, `a, b`, `(a, (b, c))`, or `ns.attr`)
    /// iteratively so deep parenthesized targets stay O(1) on the Rust call stack.
    pub(super) fn parse_target(&mut self, allow_namespace: bool) -> Result<Target, Error> {
        let base_depth = self.expr_depth;
        let result = self.parse_target_iter(allow_namespace);
        self.expr_depth = base_depth;
        result
    }

    fn parse_target_iter(&mut self, allow_namespace: bool) -> Result<Target, Error> {
        let mut parens: Vec<ParenTarget> = Vec::new();
        let mut top_items: Vec<Target> = Vec::new();
        let mut top_start: Option<Span> = None;

        loop {
            while let Some(open_span) = self.eat_kind(&TokenKind::LParen) {
                self.enter_expr_depth(open_span)?;
                if matches!(
                    self.peek(),
                    Some(Token {
                        kind: TokenKind::RParen,
                        ..
                    })
                ) {
                    return Err(self.syntax_err("empty tuple assignment target", open_span));
                }
                parens.push(ParenTarget {
                    open_span,
                    items: Vec::new(),
                    is_tuple: false,
                });
            }

            let allow_ns_here = allow_namespace && parens.is_empty() && top_items.is_empty();
            let (name, span) = self.expect_var_name("assignment target")?;
            let mut target = if allow_ns_here && self.eat_kind(&TokenKind::Dot).is_some() {
                let (attr, _) = self.expect_any_name("attribute name")?;
                Target::new(
                    TargetKind::Attr {
                        namespace: name,
                        attr,
                    },
                    span,
                )
            } else {
                Target::new(TargetKind::Name(name), span)
            };

            loop {
                if let Some(frame) = parens.last_mut() {
                    frame.items.push(target);
                    if self.eat_kind(&TokenKind::Comma).is_some() {
                        frame.is_tuple = true;
                        if self.eat_kind(&TokenKind::RParen).is_none() {
                            break;
                        }
                        let done = parens.pop().expect("checked last_mut");
                        self.leave_expr_depth();
                        target = Target::new(TargetKind::Tuple(done.items), done.open_span);
                        continue;
                    }
                    self.expect_kind(&TokenKind::RParen, "')'")?;
                    let done = parens.pop().expect("checked last_mut");
                    self.leave_expr_depth();
                    target = if done.is_tuple {
                        Target::new(TargetKind::Tuple(done.items), done.open_span)
                    } else {
                        done.items
                            .into_iter()
                            .next()
                            .expect("non-empty paren target")
                    };
                    continue;
                }

                if top_start.is_none() {
                    if self.eat_kind(&TokenKind::Comma).is_some() {
                        if matches!(target.kind, TargetKind::Attr { .. }) {
                            return Err(self.syntax_err(
                                "cannot unpack tuple into namespace attribute",
                                target.span,
                            ));
                        }
                        top_start = Some(target.span);
                        top_items.push(target);
                        if self.is_target_terminator() {
                            return Ok(Target::new(
                                TargetKind::Tuple(top_items),
                                top_start.expect("just set"),
                            ));
                        }
                        break;
                    }
                    return Ok(target);
                }

                top_items.push(target);
                if self.eat_kind(&TokenKind::Comma).is_some() && !self.is_target_terminator() {
                    break;
                }
                return Ok(Target::new(
                    TargetKind::Tuple(top_items),
                    top_start.expect("top_start set"),
                ));
            }
        }
    }

    fn is_target_terminator(&self) -> bool {
        matches!(
            self.peek(),
            None | Some(Token {
                kind: TokenKind::Assign
                    | TokenKind::BlockEnd
                    | TokenKind::Keyword(Keyword::In)
                    | TokenKind::Pipe,
                ..
            })
        )
    }
}
