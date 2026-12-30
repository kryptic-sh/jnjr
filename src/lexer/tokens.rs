//! Token types, keywords, and whitespace configuration for the Jinja2 lexer.

use std::fmt;

use crate::error::Span;

/// Configuration for Jinja2 template whitespace stripping and trailing newline behavior.
///
/// [`Default`] matches Python Jinja2 3.1.6 (`trim_blocks = false`,
/// `lstrip_blocks = false`, `keep_trailing_newline = false`). Use
/// [`Self::chat_template`] for Hugging Face / `llama.cpp` chat template defaults.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WhitespaceConfig {
    /// Strip a single trailing `\n` or `\r\n` immediately after `{% ... %}` and `{# ... #}`.
    pub trim_blocks: bool,
    /// Strip leading spaces/tabs before `{% ... %}` and `{# ... #}` on a line unless `+` is used.
    pub lstrip_blocks: bool,
    /// Preserve a single trailing `\n` or `\r\n` at the end of the template source.
    pub keep_trailing_newline: bool,
}

impl WhitespaceConfig {
    /// Whitespace defaults matching Hugging Face / `llama.cpp` chat templates
    /// (`trim_blocks = true`, `lstrip_blocks = true`, `keep_trailing_newline = false`).
    #[must_use]
    pub const fn chat_template() -> Self {
        Self {
            trim_blocks: true,
            lstrip_blocks: true,
            keep_trailing_newline: false,
        }
    }
}

/// Reserved or contextual Jinja2 / Python keywords recognized inside `{{ ... }}` and `{% ... %}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Keyword {
    /// Logical conjunction (`and`).
    And,
    /// Logical disjunction (`or`).
    Or,
    /// Logical negation (`not`).
    Not,
    /// Membership operator / loop target separator (`in`).
    In,
    /// Test operator (`is`).
    Is,
    /// Conditional branch / expression (`if`).
    If,
    /// Fallback branch / expression (`else`).
    Else,
    /// Chained conditional branch (`elif`).
    Elif,
    /// End of `if` block (`endif`).
    EndIf,
    /// Loop block (`for`).
    For,
    /// End of `for` block (`endfor`).
    EndFor,
    /// Loop exit statement (`break`).
    Break,
    /// Loop continuation statement (`continue`).
    Continue,
    /// Recursive loop modifier (`recursive`).
    Recursive,
    /// Variable assignment (`set`).
    Set,
    /// End of block `set` (`endset`).
    EndSet,
    /// Macro definition (`macro`).
    Macro,
    /// End of macro definition (`endmacro`).
    EndMacro,
    /// Macro caller block (`call`).
    Call,
    /// End of `call` block (`endcall`).
    EndCall,
    /// Scoped variable block (`with`).
    With,
    /// End of `with` block (`endwith`).
    EndWith,
    /// Filter block (`filter`).
    Filter,
    /// End of `filter` block (`endfilter`).
    EndFilter,
    /// Hugging Face assistant generation block (`generation`).
    Generation,
    /// End of `generation` block (`endgeneration`).
    EndGeneration,
    /// Raw literal block keyword (`raw`).
    Raw,
    /// End of `raw` block keyword (`endraw`).
    EndRaw,
    /// Jinja2 lowercase boolean literal (`true`).
    True,
    /// Python capitalized boolean literal (`True`).
    PyTrue,
    /// Jinja2 lowercase boolean literal (`false`).
    False,
    /// Python capitalized boolean literal (`False`).
    PyFalse,
    /// Jinja2 lowercase null literal (`none`).
    None,
    /// Python capitalized null literal (`None`).
    PyNone,
}

impl Keyword {
    /// Return the exact source spelling of this keyword.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::And => "and",
            Self::Or => "or",
            Self::Not => "not",
            Self::In => "in",
            Self::Is => "is",
            Self::If => "if",
            Self::Else => "else",
            Self::Elif => "elif",
            Self::EndIf => "endif",
            Self::For => "for",
            Self::EndFor => "endfor",
            Self::Break => "break",
            Self::Continue => "continue",
            Self::Recursive => "recursive",
            Self::Set => "set",
            Self::EndSet => "endset",
            Self::Macro => "macro",
            Self::EndMacro => "endmacro",
            Self::Call => "call",
            Self::EndCall => "endcall",
            Self::With => "with",
            Self::EndWith => "endwith",
            Self::Filter => "filter",
            Self::EndFilter => "endfilter",
            Self::Generation => "generation",
            Self::EndGeneration => "endgeneration",
            Self::Raw => "raw",
            Self::EndRaw => "endraw",
            Self::True => "true",
            Self::PyTrue => "True",
            Self::False => "false",
            Self::PyFalse => "False",
            Self::None => "none",
            Self::PyNone => "None",
        }
    }

    /// Match an identifier string against the Jinja2 / Python keyword table.
    #[must_use]
    pub fn from_str_exact(s: &str) -> Option<Self> {
        match s {
            "and" => Some(Self::And),
            "or" => Some(Self::Or),
            "not" => Some(Self::Not),
            "in" => Some(Self::In),
            "is" => Some(Self::Is),
            "if" => Some(Self::If),
            "else" => Some(Self::Else),
            "elif" => Some(Self::Elif),
            "endif" => Some(Self::EndIf),
            "for" => Some(Self::For),
            "endfor" => Some(Self::EndFor),
            "break" => Some(Self::Break),
            "continue" => Some(Self::Continue),
            "recursive" => Some(Self::Recursive),
            "set" => Some(Self::Set),
            "endset" => Some(Self::EndSet),
            "macro" => Some(Self::Macro),
            "endmacro" => Some(Self::EndMacro),
            "call" => Some(Self::Call),
            "endcall" => Some(Self::EndCall),
            "with" => Some(Self::With),
            "endwith" => Some(Self::EndWith),
            "filter" => Some(Self::Filter),
            "endfilter" => Some(Self::EndFilter),
            "generation" => Some(Self::Generation),
            "endgeneration" => Some(Self::EndGeneration),
            "raw" => Some(Self::Raw),
            "endraw" => Some(Self::EndRaw),
            "true" => Some(Self::True),
            "True" => Some(Self::PyTrue),
            "false" => Some(Self::False),
            "False" => Some(Self::PyFalse),
            "none" => Some(Self::None),
            "None" => Some(Self::PyNone),
            _ => None,
        }
    }

    /// Return the boolean value if this keyword is a boolean constant (`true`/`True`/`false`/`False`).
    #[must_use]
    pub const fn as_bool(self) -> Option<bool> {
        match self {
            Self::True | Self::PyTrue => Some(true),
            Self::False | Self::PyFalse => Some(false),
            _ => None,
        }
    }

    /// Whether this keyword is the null constant (`none` or `None`).
    #[must_use]
    pub const fn is_none(self) -> bool {
        matches!(self, Self::None | Self::PyNone)
    }
}

/// Kind of a token emitted by [`tokenize`](super::tokenize).
#[derive(Debug, Clone, PartialEq)]
pub enum TokenKind {
    /// Literal template text outside tags (or from `{% raw %}...{% endraw %}`).
    Text(String),
    /// Opening variable tag (`{{`, `{{-`, `{{+`).
    VarStart,
    /// Closing variable tag (`}}`, `-}}`).
    VarEnd,
    /// Opening statement block tag (`{%`, `{%-`, `{%+`).
    BlockStart,
    /// Closing statement block tag (`%}`, `-%}`, `+%}`).
    BlockEnd,
    /// Identifier name.
    Ident(String),
    /// Keyword token.
    Keyword(Keyword),
    /// Unescaped string literal (with adjacent literals already concatenated).
    Str(String),
    /// Integer literal.
    Int(i128),
    /// Floating-point literal.
    Float(f64),
    /// Addition (`+`).
    Plus,
    /// Subtraction / unary minus (`-`).
    Minus,
    /// Multiplication (`*`).
    Star,
    /// Exponentiation (`**`).
    DoubleStar,
    /// True division (`/`).
    Slash,
    /// Floor division (`//`).
    DoubleSlash,
    /// Modulo / printf format (`%`).
    Percent,
    /// String concatenation (`~`).
    Tilde,
    /// Filter pipe (`|`).
    Pipe,
    /// Assignment (`=`).
    Assign,
    /// Equality (`==`).
    Eq,
    /// Inequality (`!=`).
    Ne,
    /// Less than (`<`).
    Lt,
    /// Less than or equal (`<=`).
    Le,
    /// Greater than (`>`).
    Gt,
    /// Greater than or equal (`>=`).
    Ge,
    /// Attribute / index access (`.`).
    Dot,
    /// Separator comma (`,`).
    Comma,
    /// Dict / slice / ternary colon (`:`).
    Colon,
    /// Left parenthesis (`(`).
    LParen,
    /// Right parenthesis (`)`).
    RParen,
    /// Left bracket (`[`).
    LBracket,
    /// Right bracket (`]`).
    RBracket,
    /// Left brace (`{`).
    LBrace,
    /// Right brace (`}`).
    RBrace,
}

impl TokenKind {
    /// Return the identifier text if this token can act as a name (attribute, keyword arg, or variable).
    #[must_use]
    pub fn as_name(&self) -> Option<&str> {
        match self {
            Self::Ident(s) => Some(s.as_str()),
            Self::Keyword(kw) => Some(kw.as_str()),
            _ => None,
        }
    }
}

impl fmt::Display for TokenKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Text(_) => f.write_str("template text"),
            Self::VarStart => f.write_str("'{{'"),
            Self::VarEnd => f.write_str("'}}'"),
            Self::BlockStart => f.write_str("'{%'"),
            Self::BlockEnd => f.write_str("'%}'"),
            Self::Ident(s) => write!(f, "identifier '{s}'"),
            Self::Keyword(kw) => write!(f, "'{}'", kw.as_str()),
            Self::Str(_) => f.write_str("string"),
            Self::Int(n) => write!(f, "{n}"),
            Self::Float(n) => write!(f, "{n}"),
            Self::Plus => f.write_str("'+'"),
            Self::Minus => f.write_str("'-'"),
            Self::Star => f.write_str("'*'"),
            Self::DoubleStar => f.write_str("'**'"),
            Self::Slash => f.write_str("'/'"),
            Self::DoubleSlash => f.write_str("'//'"),
            Self::Percent => f.write_str("'%'"),
            Self::Tilde => f.write_str("'~'"),
            Self::Pipe => f.write_str("'|'"),
            Self::Assign => f.write_str("'='"),
            Self::Eq => f.write_str("'=='"),
            Self::Ne => f.write_str("'!='"),
            Self::Lt => f.write_str("'<'"),
            Self::Le => f.write_str("'<='"),
            Self::Gt => f.write_str("'>'"),
            Self::Ge => f.write_str("'>='"),
            Self::Dot => f.write_str("'.'"),
            Self::Comma => f.write_str("','"),
            Self::Colon => f.write_str("':'"),
            Self::LParen => f.write_str("'('"),
            Self::RParen => f.write_str("')'"),
            Self::LBracket => f.write_str("'['"),
            Self::RBracket => f.write_str("']'"),
            Self::LBrace => f.write_str("'{'"),
            Self::RBrace => f.write_str("'}'"),
        }
    }
}

/// A lexed token paired with its 1-based source [`Span`].
#[derive(Debug, Clone, PartialEq)]
pub struct Token {
    /// Token variant and payload.
    pub kind: TokenKind,
    /// Start location of the token in the template source.
    pub span: Span,
}

impl Token {
    /// Construct a new [`Token`].
    #[must_use]
    pub const fn new(kind: TokenKind, span: Span) -> Self {
        Self { kind, span }
    }
}
