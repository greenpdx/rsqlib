//! Parser for qlib alpha expressions.

use pest::iterators::Pair;
use pest::Parser;
use pest_derive::Parser;
use qlib_core::{Error, Result};

use crate::ast::{BinaryOp, Expr, UnaryOp};

#[derive(Parser)]
#[grammar = "expr.pest"]
pub struct ExprParser;

/// Parse an expression string into an AST.
pub fn parse_expr(input: &str) -> Result<Expr> {
    let pairs = ExprParser::parse(Rule::expression, input)
        .map_err(|e| Error::Parse(format!("Parse error: {e}")))?;

    let pair = pairs
        .into_iter()
        .next()
        .ok_or_else(|| Error::Parse("Empty input".to_string()))?;

    parse_expression(pair)
}

fn parse_expression(pair: Pair<Rule>) -> Result<Expr> {
    match pair.as_rule() {
        Rule::expression => {
            let inner = pair.into_inner().next().unwrap();
            parse_expression(inner)
        }
        Rule::expr => {
            let inner = pair.into_inner().next().unwrap();
            parse_expression(inner)
        }
        Rule::or_expr => parse_binary_chain(pair, |op| match op {
            "||" | "or" => Some(BinaryOp::Or),
            _ => None,
        }),
        Rule::and_expr => parse_binary_chain(pair, |op| match op {
            "&&" | "and" => Some(BinaryOp::And),
            _ => None,
        }),
        Rule::comparison => parse_comparison(pair),
        Rule::additive => parse_binary_chain(pair, |op| match op {
            "+" => Some(BinaryOp::Add),
            "-" => Some(BinaryOp::Sub),
            _ => None,
        }),
        Rule::multiplicative => parse_binary_chain(pair, |op| match op {
            "*" => Some(BinaryOp::Mul),
            "/" => Some(BinaryOp::Div),
            "%" => Some(BinaryOp::Mod),
            _ => None,
        }),
        Rule::power => parse_power(pair),
        Rule::unary => parse_unary(pair),
        Rule::primary => {
            let inner = pair.into_inner().next().unwrap();
            parse_expression(inner)
        }
        Rule::conditional => parse_conditional(pair),
        Rule::function_call => parse_function_call(pair),
        Rule::field => parse_field(pair),
        Rule::number => parse_number(pair),
        Rule::boolean => parse_boolean(pair),
        _ => Err(Error::Parse(format!(
            "Unexpected rule: {:?}",
            pair.as_rule()
        ))),
    }
}

fn parse_binary_chain<F>(pair: Pair<Rule>, op_matcher: F) -> Result<Expr>
where
    F: Fn(&str) -> Option<BinaryOp>,
{
    let mut inner = pair.into_inner();
    let mut left = parse_expression(inner.next().unwrap())?;

    while let Some(op_pair) = inner.next() {
        let op_str = op_pair.as_str();
        let op = op_matcher(op_str)
            .ok_or_else(|| Error::Parse(format!("Unknown operator: {op_str}")))?;
        let right = parse_expression(inner.next().unwrap())?;
        left = Expr::binary(op, left, right);
    }

    Ok(left)
}

fn parse_comparison(pair: Pair<Rule>) -> Result<Expr> {
    let mut inner = pair.into_inner();
    let left = parse_expression(inner.next().unwrap())?;

    if let Some(op_pair) = inner.next() {
        let op = match op_pair.as_str() {
            "<" => BinaryOp::Lt,
            "<=" => BinaryOp::Le,
            ">" => BinaryOp::Gt,
            ">=" => BinaryOp::Ge,
            "==" => BinaryOp::Eq,
            "!=" => BinaryOp::Ne,
            op => return Err(Error::Parse(format!("Unknown comparison operator: {op}"))),
        };
        let right = parse_expression(inner.next().unwrap())?;
        Ok(Expr::binary(op, left, right))
    } else {
        Ok(left)
    }
}

fn parse_power(pair: Pair<Rule>) -> Result<Expr> {
    let mut inner = pair.into_inner();
    let base = parse_expression(inner.next().unwrap())?;

    if inner.next().is_some() {
        // Skip the operator
        let exp = parse_expression(inner.next().unwrap())?;
        Ok(Expr::binary(BinaryOp::Pow, base, exp))
    } else {
        Ok(base)
    }
}

fn parse_unary(pair: Pair<Rule>) -> Result<Expr> {
    let mut inner = pair.into_inner();
    let first = inner.next().unwrap();

    if first.as_rule() == Rule::unary_op {
        let op = match first.as_str() {
            "-" => UnaryOp::Neg,
            "!" | "not" => UnaryOp::Not,
            op => return Err(Error::Parse(format!("Unknown unary operator: {op}"))),
        };
        let expr = parse_expression(inner.next().unwrap())?;
        Ok(Expr::unary(op, expr))
    } else {
        parse_expression(first)
    }
}

fn parse_conditional(pair: Pair<Rule>) -> Result<Expr> {
    let mut inner = pair.into_inner();
    let condition = parse_expression(inner.next().unwrap())?;
    let then_expr = parse_expression(inner.next().unwrap())?;
    let else_expr = parse_expression(inner.next().unwrap())?;
    Ok(Expr::conditional(condition, then_expr, else_expr))
}

fn parse_function_call(pair: Pair<Rule>) -> Result<Expr> {
    let mut inner = pair.into_inner();
    let name = inner.next().unwrap().as_str().to_string();

    let args: Vec<Expr> = inner.map(|p| parse_expression(p)).collect::<Result<_>>()?;

    // Handle unary function operators
    if args.len() == 1 {
        let maybe_op = match name.to_lowercase().as_str() {
            "abs" => Some(UnaryOp::Abs),
            "sign" => Some(UnaryOp::Sign),
            "log" | "ln" => Some(UnaryOp::Log),
            "exp" => Some(UnaryOp::Exp),
            "sqrt" => Some(UnaryOp::Sqrt),
            _ => None,
        };

        if let Some(op) = maybe_op {
            return Ok(Expr::unary(op, args.into_iter().next().unwrap()));
        }
    }

    Ok(Expr::function(name, args))
}

fn parse_field(pair: Pair<Rule>) -> Result<Expr> {
    let s = pair.as_str();
    // Remove the $ prefix
    let name = s.strip_prefix('$').unwrap_or(s);
    Ok(Expr::field(name))
}

fn parse_number(pair: Pair<Rule>) -> Result<Expr> {
    let s = pair.as_str();
    let value: f64 = s
        .parse()
        .map_err(|e| Error::Parse(format!("Invalid number '{s}': {e}")))?;
    Ok(Expr::number(value))
}

fn parse_boolean(pair: Pair<Rule>) -> Result<Expr> {
    match pair.as_str().to_lowercase().as_str() {
        "true" => Ok(Expr::bool(true)),
        "false" => Ok(Expr::bool(false)),
        s => Err(Error::Parse(format!("Invalid boolean: {s}"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_number() {
        let expr = parse_expr("42").unwrap();
        assert_eq!(expr, Expr::number(42.0));

        let expr = parse_expr("3.14").unwrap();
        assert_eq!(expr, Expr::number(3.14));

        let expr = parse_expr("-5").unwrap();
        match expr {
            Expr::UnaryOp {
                op: UnaryOp::Neg, ..
            } => {}
            _ => panic!("Expected unary negation"),
        }
    }

    #[test]
    fn test_parse_field() {
        let expr = parse_expr("$close").unwrap();
        assert_eq!(expr, Expr::field("close"));

        let expr = parse_expr("$volume").unwrap();
        assert_eq!(expr, Expr::field("volume"));
    }

    #[test]
    fn test_parse_binary_ops() {
        let expr = parse_expr("$close + $open").unwrap();
        match expr {
            Expr::BinaryOp {
                op: BinaryOp::Add, ..
            } => {}
            _ => panic!("Expected addition"),
        }

        let expr = parse_expr("$close * 2").unwrap();
        match expr {
            Expr::BinaryOp {
                op: BinaryOp::Mul, ..
            } => {}
            _ => panic!("Expected multiplication"),
        }
    }

    #[test]
    fn test_parse_precedence() {
        // Multiplication should bind tighter than addition
        let expr = parse_expr("1 + 2 * 3").unwrap();
        // Should parse as 1 + (2 * 3)
        match expr {
            Expr::BinaryOp {
                op: BinaryOp::Add,
                right,
                ..
            } => match *right {
                Expr::BinaryOp {
                    op: BinaryOp::Mul, ..
                } => {}
                _ => panic!("Expected multiplication on right"),
            },
            _ => panic!("Expected addition at top"),
        }
    }

    #[test]
    fn test_parse_function() {
        let expr = parse_expr("Mean($close, 5)").unwrap();
        match expr {
            Expr::Function { name, args } => {
                assert_eq!(name, "Mean");
                assert_eq!(args.len(), 2);
            }
            _ => panic!("Expected function"),
        }
    }

    #[test]
    fn test_parse_nested_functions() {
        let expr = parse_expr("Mean($close, 5) / Std($close, 20)").unwrap();
        match expr {
            Expr::BinaryOp {
                op: BinaryOp::Div, ..
            } => {}
            _ => panic!("Expected division"),
        }
    }

    #[test]
    fn test_parse_conditional() {
        let expr = parse_expr("If($close > $open, 1, 0)").unwrap();
        match expr {
            Expr::Conditional { .. } => {}
            _ => panic!("Expected conditional"),
        }
    }

    #[test]
    fn test_parse_comparison() {
        let expr = parse_expr("$close > $open").unwrap();
        match expr {
            Expr::BinaryOp {
                op: BinaryOp::Gt, ..
            } => {}
            _ => panic!("Expected greater-than comparison"),
        }
    }

    #[test]
    fn test_parse_complex_expression() {
        let expr = parse_expr("(Mean($close, 5) - Mean($close, 20)) / Std($close, 20)").unwrap();
        assert!(expr.has_fields());
        assert_eq!(expr.get_fields(), vec!["close"]);
        assert_eq!(expr.max_lookback(), 20);
    }

    #[test]
    fn test_parse_unary_functions() {
        let expr = parse_expr("Abs($close - $open)").unwrap();
        match expr {
            Expr::UnaryOp {
                op: UnaryOp::Abs, ..
            } => {}
            _ => panic!("Expected Abs unary op"),
        }

        let expr = parse_expr("Log($volume)").unwrap();
        match expr {
            Expr::UnaryOp {
                op: UnaryOp::Log, ..
            } => {}
            _ => panic!("Expected Log unary op"),
        }
    }
}
