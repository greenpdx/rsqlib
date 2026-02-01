//! Expression DSL for qlib alpha expressions.
//!
//! This crate provides:
//! - AST definitions for alpha expressions
//! - Parser using pest grammar
//! - Rolling operators (Mean, Sum, Std, EMA, etc.)
//! - Time reference operators (Ref, Delta)
//! - Expression evaluator

mod ast;
mod evaluator;
mod operators;
mod parser;

pub use ast::{BinaryOp, Expr, UnaryOp};
pub use evaluator::{EvalContext, ExprEvaluator};
pub use operators::{
    corr, count, cov, ema, idxmax, idxmin, mad, max, mean, median, min, normalize, prod, quantile,
    rank, resi, rsquare, slope, std_dev, sum, var, wma, zscore, CrossSectionalOperator, Operator,
    PairOperator, PairRollingOperator, RollingOperator, TimeOperator,
};
pub use parser::{parse_expr, ExprParser};
