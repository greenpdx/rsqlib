//! Expression evaluator.

use indexmap::IndexMap;
use ndarray::{Array1, ArrayView1};
use polars::prelude::*;
use qlib_core::{Error, Result};
use std::collections::HashMap;

use crate::ast::{BinaryOp, Expr, UnaryOp};
use crate::operators::{CrossSectionalOperator, Operator, RollingOperator, TimeOperator};

/// Evaluation context containing data for expression evaluation.
pub struct EvalContext {
    /// Data columns indexed by field name.
    data: IndexMap<String, Array1<f64>>,
    /// Number of data points.
    len: usize,
}

impl EvalContext {
    /// Create a new evaluation context from a DataFrame.
    pub fn from_dataframe(df: &DataFrame, fields: &[&str]) -> Result<Self> {
        let len = df.height();
        let mut data = IndexMap::new();

        for &field in fields {
            if let Ok(col) = df.column(field) {
                let values = col
                    .cast(&DataType::Float64)
                    .map_err(|e| Error::Expression(format!("Cannot cast {field} to float: {e}")))?
                    .f64()
                    .map_err(|e| Error::Expression(format!("Cannot get f64 for {field}: {e}")))?
                    .to_vec()
                    .into_iter()
                    .map(|opt| opt.unwrap_or(f64::NAN))
                    .collect();

                data.insert(field.to_string(), Array1::from_vec(values));
            }
        }

        Ok(EvalContext { data, len })
    }

    /// Create a context from a hashmap of arrays.
    pub fn from_arrays(data: IndexMap<String, Array1<f64>>) -> Result<Self> {
        let len = data.values().next().map(|a| a.len()).unwrap_or(0);

        // Verify all arrays have the same length
        for (name, arr) in &data {
            if arr.len() != len {
                return Err(Error::Expression(format!(
                    "Array length mismatch: {} has {} elements, expected {}",
                    name,
                    arr.len(),
                    len
                )));
            }
        }

        Ok(EvalContext { data, len })
    }

    /// Get a field's data.
    pub fn get_field(&self, name: &str) -> Result<ArrayView1<'_, f64>> {
        self.data
            .get(name)
            .map(|arr| arr.view())
            .ok_or_else(|| Error::Expression(format!("Field not found: {name}")))
    }

    /// Get the data length.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Check if the context is empty.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Add a field to the context.
    pub fn add_field(&mut self, name: String, data: Array1<f64>) -> Result<()> {
        if data.len() != self.len && self.len > 0 {
            return Err(Error::Expression(format!(
                "Array length mismatch: {} has {} elements, expected {}",
                name,
                data.len(),
                self.len
            )));
        }
        if self.len == 0 {
            self.len = data.len();
        }
        self.data.insert(name, data);
        Ok(())
    }
}

/// Expression evaluator.
pub struct ExprEvaluator {
    /// Cache for intermediate results.
    cache: HashMap<String, Array1<f64>>,
}

impl ExprEvaluator {
    /// Create a new evaluator.
    pub fn new() -> Self {
        ExprEvaluator {
            cache: HashMap::new(),
        }
    }

    /// Evaluate an expression in the given context.
    pub fn evaluate(&mut self, expr: &Expr, ctx: &EvalContext) -> Result<Array1<f64>> {
        let cache_key = expr.to_string();

        if let Some(cached) = self.cache.get(&cache_key) {
            return Ok(cached.clone());
        }

        let result = self.eval_inner(expr, ctx)?;

        self.cache.insert(cache_key, result.clone());
        Ok(result)
    }

    fn eval_inner(&mut self, expr: &Expr, ctx: &EvalContext) -> Result<Array1<f64>> {
        match expr {
            Expr::Number(n) => Ok(Array1::from_elem(ctx.len(), n.0)),

            Expr::Bool(b) => Ok(Array1::from_elem(ctx.len(), if *b { 1.0 } else { 0.0 })),

            Expr::Field(name) => {
                let data = ctx.get_field(name)?;
                Ok(data.to_owned())
            }

            Expr::BinaryOp { op, left, right } => {
                let left_val = self.evaluate(left, ctx)?;
                let right_val = self.evaluate(right, ctx)?;
                self.eval_binary_op(*op, &left_val, &right_val)
            }

            Expr::UnaryOp { op, expr } => {
                let val = self.evaluate(expr, ctx)?;
                self.eval_unary_op(*op, &val)
            }

            Expr::Function { name, args } => self.eval_function(name, args, ctx),

            Expr::Conditional {
                condition,
                then_expr,
                else_expr,
            } => {
                let cond = self.evaluate(condition, ctx)?;
                let then_val = self.evaluate(then_expr, ctx)?;
                let else_val = self.evaluate(else_expr, ctx)?;

                let result: Array1<f64> = cond
                    .iter()
                    .zip(then_val.iter())
                    .zip(else_val.iter())
                    .map(|((&c, &t), &e)| if c != 0.0 { t } else { e })
                    .collect();

                Ok(result)
            }
        }
    }

    fn eval_binary_op(
        &self,
        op: BinaryOp,
        left: &Array1<f64>,
        right: &Array1<f64>,
    ) -> Result<Array1<f64>> {
        let result = match op {
            BinaryOp::Add => left + right,
            BinaryOp::Sub => left - right,
            BinaryOp::Mul => left * right,
            BinaryOp::Div => left / right,
            BinaryOp::Pow => left
                .iter()
                .zip(right.iter())
                .map(|(&l, &r)| l.powf(r))
                .collect(),
            BinaryOp::Mod => left
                .iter()
                .zip(right.iter())
                .map(|(&l, &r)| l % r)
                .collect(),
            BinaryOp::And => left
                .iter()
                .zip(right.iter())
                .map(|(&l, &r)| if l != 0.0 && r != 0.0 { 1.0 } else { 0.0 })
                .collect(),
            BinaryOp::Or => left
                .iter()
                .zip(right.iter())
                .map(|(&l, &r)| if l != 0.0 || r != 0.0 { 1.0 } else { 0.0 })
                .collect(),
            BinaryOp::Lt => left
                .iter()
                .zip(right.iter())
                .map(|(&l, &r)| if l < r { 1.0 } else { 0.0 })
                .collect(),
            BinaryOp::Le => left
                .iter()
                .zip(right.iter())
                .map(|(&l, &r)| if l <= r { 1.0 } else { 0.0 })
                .collect(),
            BinaryOp::Gt => left
                .iter()
                .zip(right.iter())
                .map(|(&l, &r)| if l > r { 1.0 } else { 0.0 })
                .collect(),
            BinaryOp::Ge => left
                .iter()
                .zip(right.iter())
                .map(|(&l, &r)| if l >= r { 1.0 } else { 0.0 })
                .collect(),
            BinaryOp::Eq => left
                .iter()
                .zip(right.iter())
                .map(|(&l, &r)| {
                    if (l - r).abs() < f64::EPSILON {
                        1.0
                    } else {
                        0.0
                    }
                })
                .collect(),
            BinaryOp::Ne => left
                .iter()
                .zip(right.iter())
                .map(|(&l, &r)| {
                    if (l - r).abs() >= f64::EPSILON {
                        1.0
                    } else {
                        0.0
                    }
                })
                .collect(),
        };

        Ok(result)
    }

    fn eval_unary_op(&self, op: UnaryOp, val: &Array1<f64>) -> Result<Array1<f64>> {
        let result = match op {
            UnaryOp::Neg => -val,
            UnaryOp::Not => val
                .iter()
                .map(|&v| if v == 0.0 { 1.0 } else { 0.0 })
                .collect(),
            UnaryOp::Abs => val.iter().map(|v| v.abs()).collect(),
            UnaryOp::Sign => val.iter().map(|v| v.signum()).collect(),
            UnaryOp::Log => val.iter().map(|v| v.ln()).collect(),
            UnaryOp::Exp => val.iter().map(|v| v.exp()).collect(),
            UnaryOp::Sqrt => val.iter().map(|v| v.sqrt()).collect(),
        };

        Ok(result)
    }

    fn eval_function(
        &mut self,
        name: &str,
        args: &[Expr],
        ctx: &EvalContext,
    ) -> Result<Array1<f64>> {
        let name_lower = name.to_lowercase();

        match name_lower.as_str() {
            // Rolling operators
            "mean" | "ma" | "sma" => {
                let (data, window) = self.get_data_and_window(args, ctx)?;
                RollingOperator::Mean(window).apply(data.view())
            }
            "sum" => {
                let (data, window) = self.get_data_and_window(args, ctx)?;
                RollingOperator::Sum(window).apply(data.view())
            }
            "std" | "stdev" => {
                let (data, window) = self.get_data_and_window(args, ctx)?;
                RollingOperator::Std(window).apply(data.view())
            }
            "var" | "variance" => {
                let (data, window) = self.get_data_and_window(args, ctx)?;
                RollingOperator::Var(window).apply(data.view())
            }
            "min" | "tsmin" => {
                let (data, window) = self.get_data_and_window(args, ctx)?;
                RollingOperator::Min(window).apply(data.view())
            }
            "max" | "tsmax" => {
                let (data, window) = self.get_data_and_window(args, ctx)?;
                RollingOperator::Max(window).apply(data.view())
            }
            "ema" => {
                let (data, window) = self.get_data_and_window(args, ctx)?;
                RollingOperator::EMA(window).apply(data.view())
            }
            "wma" => {
                let (data, window) = self.get_data_and_window(args, ctx)?;
                RollingOperator::WMA(window).apply(data.view())
            }
            "tsrank" | "rolling_rank" => {
                let (data, window) = self.get_data_and_window(args, ctx)?;
                RollingOperator::Rank(window).apply(data.view())
            }
            "skew" | "tsskew" => {
                let (data, window) = self.get_data_and_window(args, ctx)?;
                RollingOperator::Skew(window).apply(data.view())
            }
            "kurt" | "tskurt" => {
                let (data, window) = self.get_data_and_window(args, ctx)?;
                RollingOperator::Kurt(window).apply(data.view())
            }

            // Time operators
            "ref" | "delay" | "shift" => {
                let (data, offset) = self.get_data_and_window(args, ctx)?;
                TimeOperator::Ref(-(offset as i32)).apply(data.view())
            }
            "delta" | "diff" => {
                let (data, offset) = self.get_data_and_window(args, ctx)?;
                TimeOperator::Delta(-(offset as i32)).apply(data.view())
            }
            "pctchange" | "returns" => {
                let (data, offset) = self.get_data_and_window(args, ctx)?;
                TimeOperator::PctChange(-(offset as i32)).apply(data.view())
            }

            // Cross-sectional operators
            "csrank" | "rank" => {
                if args.len() != 1 {
                    return Err(Error::Expression("Rank requires 1 argument".to_string()));
                }
                let data = self.evaluate(&args[0], ctx)?;
                let values: Vec<f64> = data.iter().copied().collect();
                let result = CrossSectionalOperator::Rank.apply_cross_section(&values);
                Ok(Array1::from_vec(result))
            }
            "cszscore" | "zscore" => {
                if args.len() != 1 {
                    return Err(Error::Expression("ZScore requires 1 argument".to_string()));
                }
                let data = self.evaluate(&args[0], ctx)?;
                let values: Vec<f64> = data.iter().copied().collect();
                let result = CrossSectionalOperator::ZScore.apply_cross_section(&values);
                Ok(Array1::from_vec(result))
            }
            "csnormalize" | "normalize" => {
                if args.len() != 1 {
                    return Err(Error::Expression(
                        "Normalize requires 1 argument".to_string(),
                    ));
                }
                let data = self.evaluate(&args[0], ctx)?;
                let values: Vec<f64> = data.iter().copied().collect();
                let result = CrossSectionalOperator::Normalize.apply_cross_section(&values);
                Ok(Array1::from_vec(result))
            }

            // Correlation
            "corr" | "correlation" => {
                if args.len() != 3 {
                    return Err(Error::Expression("Corr requires 3 arguments".to_string()));
                }
                let x = self.evaluate(&args[0], ctx)?;
                let y = self.evaluate(&args[1], ctx)?;
                let window = self.get_window(&args[2])?;
                self.rolling_corr(&x, &y, window)
            }

            // Covariance
            "cov" | "covariance" => {
                if args.len() != 3 {
                    return Err(Error::Expression("Cov requires 3 arguments".to_string()));
                }
                let x = self.evaluate(&args[0], ctx)?;
                let y = self.evaluate(&args[1], ctx)?;
                let window = self.get_window(&args[2])?;
                self.rolling_cov(&x, &y, window)
            }

            // Clip values
            "clip" => {
                if args.len() != 3 {
                    return Err(Error::Expression("Clip requires 3 arguments".to_string()));
                }
                let data = self.evaluate(&args[0], ctx)?;
                let lower = self.get_window(&args[1])? as f64;
                let upper = self.get_window(&args[2])? as f64;
                Ok(data.iter().map(|&v| v.clamp(lower, upper)).collect())
            }

            // Fill NA
            "fillna" => {
                if args.len() != 2 {
                    return Err(Error::Expression("FillNA requires 2 arguments".to_string()));
                }
                let data = self.evaluate(&args[0], ctx)?;
                let fill_value = self.get_window(&args[1])? as f64;
                Ok(data
                    .iter()
                    .map(|&v| if v.is_nan() { fill_value } else { v })
                    .collect())
            }

            _ => Err(Error::Expression(format!("Unknown function: {name}"))),
        }
    }

    fn get_data_and_window(
        &mut self,
        args: &[Expr],
        ctx: &EvalContext,
    ) -> Result<(Array1<f64>, usize)> {
        if args.len() < 2 {
            return Err(Error::Expression(
                "Function requires at least 2 arguments (data, window)".to_string(),
            ));
        }

        let data = self.evaluate(&args[0], ctx)?;
        let window = self.get_window(&args[1])?;

        Ok((data, window))
    }

    fn get_window(&self, expr: &Expr) -> Result<usize> {
        match expr {
            Expr::Number(n) => {
                if n.0 <= 0.0 {
                    return Err(Error::Expression("Window must be positive".to_string()));
                }
                Ok(n.0 as usize)
            }
            _ => Err(Error::Expression("Window must be a number".to_string())),
        }
    }

    fn rolling_corr(&self, x: &Array1<f64>, y: &Array1<f64>, window: usize) -> Result<Array1<f64>> {
        let n = x.len();
        let mut result = Array1::from_elem(n, f64::NAN);

        for i in (window - 1)..n {
            let x_slice: Vec<f64> = x
                .iter()
                .skip(i + 1 - window)
                .take(window)
                .copied()
                .collect();
            let y_slice: Vec<f64> = y
                .iter()
                .skip(i + 1 - window)
                .take(window)
                .copied()
                .collect();

            let valid: Vec<(f64, f64)> = x_slice
                .into_iter()
                .zip(y_slice)
                .filter(|(a, b)| !a.is_nan() && !b.is_nan())
                .collect();

            if valid.len() < 2 {
                continue;
            }

            let n_valid = valid.len() as f64;
            let x_mean: f64 = valid.iter().map(|(a, _)| a).sum::<f64>() / n_valid;
            let y_mean: f64 = valid.iter().map(|(_, b)| b).sum::<f64>() / n_valid;

            let cov: f64 = valid
                .iter()
                .map(|(a, b)| (a - x_mean) * (b - y_mean))
                .sum::<f64>();
            let x_var: f64 = valid.iter().map(|(a, _)| (a - x_mean).powi(2)).sum::<f64>();
            let y_var: f64 = valid.iter().map(|(_, b)| (b - y_mean).powi(2)).sum::<f64>();

            let denom = (x_var * y_var).sqrt();
            if denom > 0.0 {
                result[i] = cov / denom;
            }
        }

        Ok(result)
    }

    fn rolling_cov(&self, x: &Array1<f64>, y: &Array1<f64>, window: usize) -> Result<Array1<f64>> {
        let n = x.len();
        let mut result = Array1::from_elem(n, f64::NAN);

        for i in (window - 1)..n {
            let x_slice: Vec<f64> = x
                .iter()
                .skip(i + 1 - window)
                .take(window)
                .copied()
                .collect();
            let y_slice: Vec<f64> = y
                .iter()
                .skip(i + 1 - window)
                .take(window)
                .copied()
                .collect();

            let valid: Vec<(f64, f64)> = x_slice
                .into_iter()
                .zip(y_slice)
                .filter(|(a, b)| !a.is_nan() && !b.is_nan())
                .collect();

            if valid.len() < 2 {
                continue;
            }

            let n_valid = valid.len() as f64;
            let x_mean: f64 = valid.iter().map(|(a, _)| a).sum::<f64>() / n_valid;
            let y_mean: f64 = valid.iter().map(|(_, b)| b).sum::<f64>() / n_valid;

            let cov: f64 = valid
                .iter()
                .map(|(a, b)| (a - x_mean) * (b - y_mean))
                .sum::<f64>()
                / (n_valid - 1.0);

            result[i] = cov;
        }

        Ok(result)
    }

    /// Clear the evaluation cache.
    pub fn clear_cache(&mut self) {
        self.cache.clear();
    }
}

impl Default for ExprEvaluator {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse_expr;
    use approx::assert_relative_eq;

    fn create_test_context() -> EvalContext {
        let mut data = IndexMap::new();
        data.insert(
            "close".to_string(),
            Array1::from_vec(vec![100.0, 101.0, 102.0, 103.0, 104.0]),
        );
        data.insert(
            "open".to_string(),
            Array1::from_vec(vec![99.0, 100.0, 101.0, 102.0, 103.0]),
        );
        data.insert(
            "volume".to_string(),
            Array1::from_vec(vec![1000.0, 1100.0, 1200.0, 1300.0, 1400.0]),
        );
        EvalContext::from_arrays(data).unwrap()
    }

    #[test]
    fn test_eval_number() {
        let ctx = create_test_context();
        let mut evaluator = ExprEvaluator::new();

        let expr = parse_expr("42").unwrap();
        let result = evaluator.evaluate(&expr, &ctx).unwrap();

        assert_eq!(result.len(), 5);
        assert!(result.iter().all(|&v| v == 42.0));
    }

    #[test]
    fn test_eval_field() {
        let ctx = create_test_context();
        let mut evaluator = ExprEvaluator::new();

        let expr = parse_expr("$close").unwrap();
        let result = evaluator.evaluate(&expr, &ctx).unwrap();

        assert_relative_eq!(result[0], 100.0, epsilon = 1e-10);
        assert_relative_eq!(result[4], 104.0, epsilon = 1e-10);
    }

    #[test]
    fn test_eval_binary_ops() {
        let ctx = create_test_context();
        let mut evaluator = ExprEvaluator::new();

        // Addition
        let expr = parse_expr("$close + $open").unwrap();
        let result = evaluator.evaluate(&expr, &ctx).unwrap();
        assert_relative_eq!(result[0], 199.0, epsilon = 1e-10);

        // Division
        let expr = parse_expr("$close / $open").unwrap();
        let result = evaluator.evaluate(&expr, &ctx).unwrap();
        assert!(result[0] > 1.0);
    }

    #[test]
    fn test_eval_rolling_mean() {
        let ctx = create_test_context();
        let mut evaluator = ExprEvaluator::new();

        let expr = parse_expr("Mean($close, 3)").unwrap();
        let result = evaluator.evaluate(&expr, &ctx).unwrap();

        assert!(result[0].is_nan());
        assert!(result[1].is_nan());
        assert_relative_eq!(result[2], 101.0, epsilon = 1e-10); // (100+101+102)/3
        assert_relative_eq!(result[3], 102.0, epsilon = 1e-10); // (101+102+103)/3
    }

    #[test]
    fn test_eval_ref() {
        let ctx = create_test_context();
        let mut evaluator = ExprEvaluator::new();

        let expr = parse_expr("Ref($close, 2)").unwrap();
        let result = evaluator.evaluate(&expr, &ctx).unwrap();

        assert!(result[0].is_nan());
        assert!(result[1].is_nan());
        assert_relative_eq!(result[2], 100.0, epsilon = 1e-10);
        assert_relative_eq!(result[3], 101.0, epsilon = 1e-10);
    }

    #[test]
    fn test_eval_conditional() {
        let ctx = create_test_context();
        let mut evaluator = ExprEvaluator::new();

        let expr = parse_expr("If($close > $open, 1, 0)").unwrap();
        let result = evaluator.evaluate(&expr, &ctx).unwrap();

        // close > open for all our test data
        assert!(result.iter().all(|&v| v == 1.0));
    }

    #[test]
    fn test_eval_complex_expression() {
        let ctx = create_test_context();
        let mut evaluator = ExprEvaluator::new();

        // A typical alpha expression: normalized momentum
        let expr = parse_expr("(Mean($close, 3) - Mean($close, 5)) / Std($close, 5)").unwrap();
        let result = evaluator.evaluate(&expr, &ctx).unwrap();

        // First 4 values should be NaN due to lookback requirements
        assert!(result[0].is_nan());
        assert!(result[1].is_nan());
        assert!(result[2].is_nan());
        assert!(result[3].is_nan());
        // Last value should be computed
        assert!(!result[4].is_nan());
    }
}
