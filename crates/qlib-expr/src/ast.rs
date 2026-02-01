//! Abstract Syntax Tree definitions for alpha expressions.

use ordered_float::OrderedFloat;
use serde::{Deserialize, Serialize};
use std::fmt;

/// Binary operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Mod,
    And,
    Or,
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
}

impl BinaryOp {
    /// Get the operator symbol.
    pub fn symbol(&self) -> &'static str {
        match self {
            BinaryOp::Add => "+",
            BinaryOp::Sub => "-",
            BinaryOp::Mul => "*",
            BinaryOp::Div => "/",
            BinaryOp::Pow => "^",
            BinaryOp::Mod => "%",
            BinaryOp::And => "&&",
            BinaryOp::Or => "||",
            BinaryOp::Lt => "<",
            BinaryOp::Le => "<=",
            BinaryOp::Gt => ">",
            BinaryOp::Ge => ">=",
            BinaryOp::Eq => "==",
            BinaryOp::Ne => "!=",
        }
    }

    /// Get the operator precedence (higher = binds tighter).
    pub fn precedence(&self) -> u8 {
        match self {
            BinaryOp::Or => 1,
            BinaryOp::And => 2,
            BinaryOp::Lt
            | BinaryOp::Le
            | BinaryOp::Gt
            | BinaryOp::Ge
            | BinaryOp::Eq
            | BinaryOp::Ne => 3,
            BinaryOp::Add | BinaryOp::Sub => 4,
            BinaryOp::Mul | BinaryOp::Div | BinaryOp::Mod => 5,
            BinaryOp::Pow => 6,
        }
    }

    /// Check if operator is left-associative.
    pub fn is_left_assoc(&self) -> bool {
        !matches!(self, BinaryOp::Pow)
    }
}

impl fmt::Display for BinaryOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.symbol())
    }
}

/// Unary operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum UnaryOp {
    /// Negation (-x)
    Neg,
    /// Logical not (!x)
    Not,
    /// Absolute value (|x|)
    Abs,
    /// Sign (sign(x))
    Sign,
    /// Natural log (log(x))
    Log,
    /// Exponential (exp(x))
    Exp,
    /// Square root (sqrt(x))
    Sqrt,
}

impl UnaryOp {
    /// Get the operator name.
    pub fn name(&self) -> &'static str {
        match self {
            UnaryOp::Neg => "-",
            UnaryOp::Not => "!",
            UnaryOp::Abs => "Abs",
            UnaryOp::Sign => "Sign",
            UnaryOp::Log => "Log",
            UnaryOp::Exp => "Exp",
            UnaryOp::Sqrt => "Sqrt",
        }
    }
}

impl fmt::Display for UnaryOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.name())
    }
}

/// Expression AST node.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Expr {
    /// Literal number.
    Number(OrderedFloat<f64>),

    /// Boolean literal.
    Bool(bool),

    /// Field reference (e.g., $close, $volume).
    Field(String),

    /// Binary operation.
    BinaryOp {
        op: BinaryOp,
        left: Box<Expr>,
        right: Box<Expr>,
    },

    /// Unary operation.
    UnaryOp { op: UnaryOp, expr: Box<Expr> },

    /// Function call (e.g., Mean($close, 5)).
    Function { name: String, args: Vec<Expr> },

    /// Conditional expression (if-then-else).
    Conditional {
        condition: Box<Expr>,
        then_expr: Box<Expr>,
        else_expr: Box<Expr>,
    },
}

impl Expr {
    /// Create a number expression.
    pub fn number(value: f64) -> Self {
        Expr::Number(OrderedFloat(value))
    }

    /// Create a boolean expression.
    pub fn bool(value: bool) -> Self {
        Expr::Bool(value)
    }

    /// Create a field reference.
    pub fn field(name: impl Into<String>) -> Self {
        Expr::Field(name.into())
    }

    /// Create a binary operation.
    pub fn binary(op: BinaryOp, left: Expr, right: Expr) -> Self {
        Expr::BinaryOp {
            op,
            left: Box::new(left),
            right: Box::new(right),
        }
    }

    /// Create a unary operation.
    pub fn unary(op: UnaryOp, expr: Expr) -> Self {
        Expr::UnaryOp {
            op,
            expr: Box::new(expr),
        }
    }

    /// Create a function call.
    pub fn function(name: impl Into<String>, args: Vec<Expr>) -> Self {
        Expr::Function {
            name: name.into(),
            args,
        }
    }

    /// Create a conditional expression.
    pub fn conditional(condition: Expr, then_expr: Expr, else_expr: Expr) -> Self {
        Expr::Conditional {
            condition: Box::new(condition),
            then_expr: Box::new(then_expr),
            else_expr: Box::new(else_expr),
        }
    }

    /// Add two expressions.
    #[allow(clippy::should_implement_trait)]
    pub fn add(self, other: Expr) -> Self {
        Expr::binary(BinaryOp::Add, self, other)
    }

    /// Subtract two expressions.
    #[allow(clippy::should_implement_trait)]
    pub fn sub(self, other: Expr) -> Self {
        Expr::binary(BinaryOp::Sub, self, other)
    }

    /// Multiply two expressions.
    #[allow(clippy::should_implement_trait)]
    pub fn mul(self, other: Expr) -> Self {
        Expr::binary(BinaryOp::Mul, self, other)
    }

    /// Divide two expressions.
    #[allow(clippy::should_implement_trait)]
    pub fn div(self, other: Expr) -> Self {
        Expr::binary(BinaryOp::Div, self, other)
    }

    /// Check if this expression references any fields.
    pub fn has_fields(&self) -> bool {
        match self {
            Expr::Field(_) => true,
            Expr::Number(_) | Expr::Bool(_) => false,
            Expr::BinaryOp { left, right, .. } => left.has_fields() || right.has_fields(),
            Expr::UnaryOp { expr, .. } => expr.has_fields(),
            Expr::Function { args, .. } => args.iter().any(|a| a.has_fields()),
            Expr::Conditional {
                condition,
                then_expr,
                else_expr,
            } => condition.has_fields() || then_expr.has_fields() || else_expr.has_fields(),
        }
    }

    /// Get all field names referenced by this expression.
    pub fn get_fields(&self) -> Vec<String> {
        let mut fields = Vec::new();
        self.collect_fields(&mut fields);
        fields.sort();
        fields.dedup();
        fields
    }

    fn collect_fields(&self, fields: &mut Vec<String>) {
        match self {
            Expr::Field(name) => fields.push(name.clone()),
            Expr::Number(_) | Expr::Bool(_) => {}
            Expr::BinaryOp { left, right, .. } => {
                left.collect_fields(fields);
                right.collect_fields(fields);
            }
            Expr::UnaryOp { expr, .. } => expr.collect_fields(fields),
            Expr::Function { args, .. } => {
                for arg in args {
                    arg.collect_fields(fields);
                }
            }
            Expr::Conditional {
                condition,
                then_expr,
                else_expr,
            } => {
                condition.collect_fields(fields);
                then_expr.collect_fields(fields);
                else_expr.collect_fields(fields);
            }
        }
    }

    /// Get the maximum lookback period needed for this expression.
    pub fn max_lookback(&self) -> usize {
        match self {
            Expr::Number(_) | Expr::Bool(_) | Expr::Field(_) => 0,
            Expr::BinaryOp { left, right, .. } => left.max_lookback().max(right.max_lookback()),
            Expr::UnaryOp { expr, .. } => expr.max_lookback(),
            Expr::Function { name, args } => {
                let arg_lookback = args.iter().map(|a| a.max_lookback()).max().unwrap_or(0);

                // Check for rolling functions with window parameter
                let window_lookback = match name.to_lowercase().as_str() {
                    "mean" | "sum" | "std" | "var" | "min" | "max" | "ema" | "wma" | "corr"
                    | "cov" | "tsrank" | "tskurt" | "tsskew" => {
                        // Second argument is usually the window size
                        args.get(1)
                            .and_then(|arg| match arg {
                                Expr::Number(n) => Some(n.0 as usize),
                                _ => None,
                            })
                            .unwrap_or(0)
                    }
                    "ref" | "delta" => {
                        // First argument after the field is the offset
                        args.get(1)
                            .and_then(|arg| match arg {
                                Expr::Number(n) => Some(n.0.abs() as usize),
                                _ => None,
                            })
                            .unwrap_or(0)
                    }
                    _ => 0,
                };

                arg_lookback.max(window_lookback)
            }
            Expr::Conditional {
                condition,
                then_expr,
                else_expr,
            } => condition
                .max_lookback()
                .max(then_expr.max_lookback())
                .max(else_expr.max_lookback()),
        }
    }
}

impl fmt::Display for Expr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Expr::Number(n) => write!(f, "{}", n),
            Expr::Bool(b) => write!(f, "{}", b),
            Expr::Field(name) => write!(f, "${}", name),
            Expr::BinaryOp { op, left, right } => {
                write!(f, "({} {} {})", left, op, right)
            }
            Expr::UnaryOp { op, expr } => match op {
                UnaryOp::Neg => write!(f, "(-{})", expr),
                UnaryOp::Not => write!(f, "(!{})", expr),
                _ => write!(f, "{}({})", op, expr),
            },
            Expr::Function { name, args } => {
                write!(f, "{}(", name)?;
                for (i, arg) in args.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{}", arg)?;
                }
                write!(f, ")")
            }
            Expr::Conditional {
                condition,
                then_expr,
                else_expr,
            } => {
                write!(f, "If({}, {}, {})", condition, then_expr, else_expr)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_expr_creation() {
        let expr = Expr::field("close").div(Expr::field("open"));
        assert!(expr.has_fields());
        assert_eq!(expr.get_fields(), vec!["close", "open"]);
    }

    #[test]
    fn test_expr_display() {
        let expr = Expr::function("Mean", vec![Expr::field("close"), Expr::number(5.0)]);
        assert_eq!(expr.to_string(), "Mean($close, 5)");
    }

    #[test]
    fn test_max_lookback() {
        let expr = Expr::function("Mean", vec![Expr::field("close"), Expr::number(20.0)]);
        assert_eq!(expr.max_lookback(), 20);

        let expr = Expr::function(
            "Mean",
            vec![
                Expr::function("Mean", vec![Expr::field("close"), Expr::number(5.0)]),
                Expr::number(10.0),
            ],
        );
        assert_eq!(expr.max_lookback(), 10);
    }

    #[test]
    fn test_binary_op_precedence() {
        assert!(BinaryOp::Mul.precedence() > BinaryOp::Add.precedence());
        assert!(BinaryOp::Pow.precedence() > BinaryOp::Mul.precedence());
    }
}
