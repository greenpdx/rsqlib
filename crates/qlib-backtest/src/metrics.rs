//! Performance metrics for backtesting.

use serde::{Deserialize, Serialize};

/// Performance metrics container.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PerformanceMetrics {
    /// Total return (percentage).
    pub total_return: f64,
    /// Annualized return.
    pub annualized_return: f64,
    /// Annualized volatility.
    pub volatility: f64,
    /// Sharpe ratio (risk-free rate assumed 0).
    pub sharpe_ratio: f64,
    /// Sortino ratio (downside risk only).
    pub sortino_ratio: f64,
    /// Calmar ratio (return / max drawdown).
    pub calmar_ratio: f64,
    /// Maximum drawdown (percentage).
    pub max_drawdown: f64,
    /// Maximum drawdown duration (days).
    pub max_drawdown_duration: usize,
    /// Win rate (percentage of profitable periods).
    pub win_rate: f64,
    /// Profit factor (gross profit / gross loss).
    pub profit_factor: f64,
    /// Average gain per winning period.
    pub avg_win: f64,
    /// Average loss per losing period.
    pub avg_loss: f64,
    /// Best period return.
    pub best_period: f64,
    /// Worst period return.
    pub worst_period: f64,
    /// Information coefficient (rank correlation with returns).
    pub ic: f64,
    /// IC Information Ratio.
    pub icir: f64,
    /// Beta to benchmark.
    pub beta: f64,
    /// Alpha (excess return).
    pub alpha: f64,
    /// Tracking error to benchmark.
    pub tracking_error: f64,
    /// Number of trading periods.
    pub num_periods: usize,
}

impl Default for PerformanceMetrics {
    fn default() -> Self {
        PerformanceMetrics {
            total_return: 0.0,
            annualized_return: 0.0,
            volatility: 0.0,
            sharpe_ratio: 0.0,
            sortino_ratio: 0.0,
            calmar_ratio: 0.0,
            max_drawdown: 0.0,
            max_drawdown_duration: 0,
            win_rate: 0.0,
            profit_factor: 0.0,
            avg_win: 0.0,
            avg_loss: 0.0,
            best_period: 0.0,
            worst_period: 0.0,
            ic: 0.0,
            icir: 0.0,
            beta: 0.0,
            alpha: 0.0,
            tracking_error: 0.0,
            num_periods: 0,
        }
    }
}

impl PerformanceMetrics {
    /// Create from a series of portfolio values.
    pub fn from_values(values: &[f64], periods_per_year: f64) -> Self {
        if values.len() < 2 {
            return Self::default();
        }

        let returns = calculate_returns(values);
        let num_periods = returns.len();

        // Total and annualized return
        let total_return = (values.last().unwrap() - values[0]) / values[0];
        let annualized_return =
            (1.0 + total_return).powf(periods_per_year / num_periods as f64) - 1.0;

        // Volatility
        let volatility = calculate_std(&returns) * periods_per_year.sqrt();

        // Sharpe ratio
        let sharpe_ratio = if volatility > 0.0 {
            annualized_return / volatility
        } else {
            0.0
        };

        // Sortino ratio
        let sortino_ratio = calculate_sortino(&returns, periods_per_year);

        // Max drawdown
        let (max_drawdown, max_drawdown_duration) = calculate_max_drawdown_with_duration(values);

        // Calmar ratio
        let calmar_ratio = if max_drawdown > 0.0 {
            annualized_return / max_drawdown
        } else {
            0.0
        };

        // Win rate and profit analysis
        let (win_rate, profit_factor, avg_win, avg_loss) = calculate_win_metrics(&returns);

        // Best and worst periods
        let best_period = returns.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
        let worst_period = returns.iter().fold(f64::INFINITY, |a, &b| a.min(b));

        PerformanceMetrics {
            total_return,
            annualized_return,
            volatility,
            sharpe_ratio,
            sortino_ratio,
            calmar_ratio,
            max_drawdown,
            max_drawdown_duration,
            win_rate,
            profit_factor,
            avg_win,
            avg_loss,
            best_period,
            worst_period,
            num_periods,
            ..Default::default()
        }
    }

    /// Format metrics as a string.
    pub fn summary(&self) -> String {
        format!(
            "Performance Metrics\n\
             ==================\n\
             Total Return:     {:.2}%\n\
             Annual Return:    {:.2}%\n\
             Volatility:       {:.2}%\n\
             Sharpe Ratio:     {:.3}\n\
             Sortino Ratio:    {:.3}\n\
             Max Drawdown:     {:.2}%\n\
             Calmar Ratio:     {:.3}\n\
             Win Rate:         {:.2}%\n\
             Profit Factor:    {:.3}\n\
             Avg Win:          {:.4}%\n\
             Avg Loss:         {:.4}%\n\
             Best Period:      {:.4}%\n\
             Worst Period:     {:.4}%\n\
             Periods:          {}",
            self.total_return * 100.0,
            self.annualized_return * 100.0,
            self.volatility * 100.0,
            self.sharpe_ratio,
            self.sortino_ratio,
            self.max_drawdown * 100.0,
            self.calmar_ratio,
            self.win_rate * 100.0,
            self.profit_factor,
            self.avg_win * 100.0,
            self.avg_loss * 100.0,
            self.best_period * 100.0,
            self.worst_period * 100.0,
            self.num_periods,
        )
    }
}

/// Calculate period returns from values.
pub fn calculate_returns(values: &[f64]) -> Vec<f64> {
    values.windows(2).map(|w| (w[1] - w[0]) / w[0]).collect()
}

/// Calculate mean of a series.
pub fn calculate_mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.iter().sum::<f64>() / values.len() as f64
}

/// Calculate standard deviation of a series.
pub fn calculate_std(values: &[f64]) -> f64 {
    if values.len() < 2 {
        return 0.0;
    }
    let mean = calculate_mean(values);
    let variance =
        values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (values.len() - 1) as f64;
    variance.sqrt()
}

/// Calculate Sharpe ratio.
pub fn calculate_sharpe(returns: &[f64], risk_free_rate: f64, periods_per_year: f64) -> f64 {
    if returns.is_empty() {
        return 0.0;
    }

    let mean_return = calculate_mean(returns);
    let std_return = calculate_std(returns);

    if std_return == 0.0 {
        return 0.0;
    }

    let excess_return = mean_return - risk_free_rate / periods_per_year;
    (excess_return / std_return) * periods_per_year.sqrt()
}

/// Calculate Sortino ratio (using only downside deviation).
pub fn calculate_sortino(returns: &[f64], periods_per_year: f64) -> f64 {
    if returns.is_empty() {
        return 0.0;
    }

    let mean_return = calculate_mean(returns);

    // Calculate downside deviation
    let negative_returns: Vec<f64> = returns.iter().filter(|&&r| r < 0.0).copied().collect();
    if negative_returns.is_empty() {
        return f64::INFINITY;
    }

    let downside_std = calculate_std(&negative_returns);
    if downside_std == 0.0 {
        return 0.0;
    }

    (mean_return / downside_std) * periods_per_year.sqrt()
}

/// Calculate maximum drawdown from a value series.
pub fn calculate_max_drawdown(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }

    let mut max_value = values[0];
    let mut max_drawdown = 0.0_f64;

    for &value in values {
        if value > max_value {
            max_value = value;
        }
        let drawdown = (max_value - value) / max_value;
        max_drawdown = max_drawdown.max(drawdown);
    }

    max_drawdown
}

/// Calculate maximum drawdown and its duration.
fn calculate_max_drawdown_with_duration(values: &[f64]) -> (f64, usize) {
    if values.is_empty() {
        return (0.0, 0);
    }

    let mut max_value = values[0];
    let mut max_value_idx = 0;
    let mut max_drawdown = 0.0_f64;
    let mut max_drawdown_duration = 0;

    for (i, &value) in values.iter().enumerate() {
        if value > max_value {
            max_value = value;
            max_value_idx = i;
        }
        let drawdown = (max_value - value) / max_value;
        if drawdown > max_drawdown {
            max_drawdown = drawdown;
            max_drawdown_duration = i - max_value_idx;
        }
    }

    (max_drawdown, max_drawdown_duration)
}

/// Calculate win rate and profit metrics.
fn calculate_win_metrics(returns: &[f64]) -> (f64, f64, f64, f64) {
    if returns.is_empty() {
        return (0.0, 0.0, 0.0, 0.0);
    }

    let wins: Vec<f64> = returns.iter().filter(|&&r| r > 0.0).copied().collect();
    let losses: Vec<f64> = returns.iter().filter(|&&r| r < 0.0).copied().collect();

    let win_rate = wins.len() as f64 / returns.len() as f64;

    let gross_profit: f64 = wins.iter().sum();
    let gross_loss: f64 = losses.iter().map(|l| l.abs()).sum();

    let profit_factor = if gross_loss > 0.0 {
        gross_profit / gross_loss
    } else if gross_profit > 0.0 {
        f64::INFINITY
    } else {
        0.0
    };

    let avg_win = if wins.is_empty() {
        0.0
    } else {
        gross_profit / wins.len() as f64
    };

    let avg_loss = if losses.is_empty() {
        0.0
    } else {
        gross_loss / losses.len() as f64
    };

    (win_rate, profit_factor, avg_win, -avg_loss)
}

/// Calculate beta to a benchmark.
pub fn calculate_beta(returns: &[f64], benchmark_returns: &[f64]) -> f64 {
    if returns.len() != benchmark_returns.len() || returns.len() < 2 {
        return 0.0;
    }

    let mean_r = calculate_mean(returns);
    let mean_b = calculate_mean(benchmark_returns);

    let mut cov = 0.0;
    let mut var_b = 0.0;

    for i in 0..returns.len() {
        let r_diff = returns[i] - mean_r;
        let b_diff = benchmark_returns[i] - mean_b;
        cov += r_diff * b_diff;
        var_b += b_diff * b_diff;
    }

    if var_b == 0.0 {
        0.0
    } else {
        cov / var_b
    }
}

/// Calculate alpha (Jensen's alpha).
pub fn calculate_alpha(
    returns: &[f64],
    benchmark_returns: &[f64],
    risk_free_rate: f64,
    periods_per_year: f64,
) -> f64 {
    let beta = calculate_beta(returns, benchmark_returns);
    let mean_r = calculate_mean(returns) * periods_per_year;
    let mean_b = calculate_mean(benchmark_returns) * periods_per_year;

    mean_r - risk_free_rate - beta * (mean_b - risk_free_rate)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_calculate_returns() {
        let values = vec![100.0, 110.0, 105.0, 115.0];
        let returns = calculate_returns(&values);
        assert_eq!(returns.len(), 3);
        assert!((returns[0] - 0.1).abs() < 0.001);
    }

    #[test]
    fn test_calculate_sharpe() {
        let returns = vec![0.01, 0.02, -0.01, 0.03, 0.01, -0.02, 0.02];
        let sharpe = calculate_sharpe(&returns, 0.0, 252.0);
        // Should be positive for positive average returns
        assert!(sharpe > 0.0);
    }

    #[test]
    fn test_calculate_max_drawdown() {
        let values = vec![100.0, 110.0, 90.0, 95.0, 85.0, 100.0];
        let dd = calculate_max_drawdown(&values);
        // Max drawdown from 110 to 85 = (110-85)/110 = 22.7%
        assert!((dd - 0.227).abs() < 0.01);
    }

    #[test]
    fn test_performance_metrics() {
        let values: Vec<f64> = (0..252)
            .map(|i| 100.0 * (1.0 + 0.0003 * i as f64 + 0.01 * (i as f64 * 0.1).sin()))
            .collect();

        let metrics = PerformanceMetrics::from_values(&values, 252.0);

        assert!(metrics.total_return > 0.0);
        assert_eq!(metrics.num_periods, 251);
        assert!(metrics.max_drawdown >= 0.0);
        assert!(metrics.max_drawdown <= 1.0);
    }

    #[test]
    fn test_calculate_beta() {
        // Perfectly correlated returns with benchmark
        let returns = vec![0.01, -0.02, 0.03, -0.01, 0.02];
        let benchmark = vec![0.01, -0.02, 0.03, -0.01, 0.02];
        let beta = calculate_beta(&returns, &benchmark);
        assert!((beta - 1.0).abs() < 0.001);

        // Higher volatility than benchmark
        let returns_2x = vec![0.02, -0.04, 0.06, -0.02, 0.04];
        let beta_2x = calculate_beta(&returns_2x, &benchmark);
        assert!((beta_2x - 2.0).abs() < 0.001);
    }
}
