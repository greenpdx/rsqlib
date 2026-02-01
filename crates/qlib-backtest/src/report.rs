//! Backtest reporting.

use crate::engine::BacktestResult;
use qlib_core::TradingDate;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Report configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReportConfig {
    /// Include trade-by-trade analysis.
    pub include_trades: bool,
    /// Include daily returns.
    pub include_daily_returns: bool,
    /// Include benchmark comparison.
    pub include_benchmark: bool,
    /// Include drawdown analysis.
    pub include_drawdowns: bool,
}

impl Default for ReportConfig {
    fn default() -> Self {
        ReportConfig {
            include_trades: true,
            include_daily_returns: true,
            include_benchmark: true,
            include_drawdowns: true,
        }
    }
}

/// Backtest report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BacktestReport {
    /// Summary statistics.
    pub summary: ReportSummary,
    /// Monthly returns.
    pub monthly_returns: Vec<MonthlyReturn>,
    /// Drawdown periods.
    pub drawdowns: Vec<DrawdownPeriod>,
    /// Trade statistics.
    pub trade_stats: TradeStatistics,
}

/// Summary statistics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReportSummary {
    /// Backtest period.
    pub start_date: TradingDate,
    pub end_date: TradingDate,
    /// Initial and final values.
    pub initial_value: f64,
    pub final_value: f64,
    /// Key metrics.
    pub total_return: f64,
    pub annualized_return: f64,
    pub volatility: f64,
    pub sharpe_ratio: f64,
    pub sortino_ratio: f64,
    pub max_drawdown: f64,
    pub calmar_ratio: f64,
}

/// Monthly return entry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MonthlyReturn {
    pub year: i32,
    pub month: u32,
    pub return_pct: f64,
}

/// Drawdown period.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DrawdownPeriod {
    pub start_date: TradingDate,
    pub trough_date: TradingDate,
    pub end_date: Option<TradingDate>,
    pub drawdown_pct: f64,
    pub duration_days: i64,
    pub recovery_days: Option<i64>,
}

/// Trade statistics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TradeStatistics {
    pub total_trades: usize,
    pub winning_trades: usize,
    pub losing_trades: usize,
    pub win_rate: f64,
    pub avg_win: f64,
    pub avg_loss: f64,
    pub profit_factor: f64,
    pub avg_trade: f64,
    pub total_commission: f64,
}

impl BacktestReport {
    /// Generate a report from backtest results.
    pub fn from_result(result: &BacktestResult, _config: &ReportConfig) -> Self {
        let summary = ReportSummary {
            start_date: result.config.start_date,
            end_date: result.config.end_date,
            initial_value: result.config.initial_capital,
            final_value: result.final_value(),
            total_return: result.metrics.total_return,
            annualized_return: result.metrics.annualized_return,
            volatility: result.metrics.volatility,
            sharpe_ratio: result.metrics.sharpe_ratio,
            sortino_ratio: result.metrics.sortino_ratio,
            max_drawdown: result.metrics.max_drawdown,
            calmar_ratio: result.metrics.calmar_ratio,
        };

        let monthly_returns = calculate_monthly_returns(&result.returns);
        let drawdowns = calculate_drawdowns(&result.portfolio_values);
        let trade_stats = calculate_trade_stats(result);

        BacktestReport {
            summary,
            monthly_returns,
            drawdowns,
            trade_stats,
        }
    }

    /// Format as text report.
    pub fn to_text(&self) -> String {
        let mut output = String::new();

        // Header
        output.push_str("═══════════════════════════════════════════════════════════════\n");
        output.push_str("                      BACKTEST REPORT                          \n");
        output.push_str("═══════════════════════════════════════════════════════════════\n\n");

        // Summary
        output.push_str(&format!(
            "Period: {} to {}\n",
            self.summary.start_date, self.summary.end_date
        ));
        output.push_str(&format!(
            "Initial Capital: ${:.2}\n",
            self.summary.initial_value
        ));
        output.push_str(&format!(
            "Final Value:     ${:.2}\n\n",
            self.summary.final_value
        ));

        output.push_str("Performance Metrics\n");
        output.push_str("───────────────────\n");
        output.push_str(&format!(
            "Total Return:     {:>10.2}%\n",
            self.summary.total_return * 100.0
        ));
        output.push_str(&format!(
            "Annual Return:    {:>10.2}%\n",
            self.summary.annualized_return * 100.0
        ));
        output.push_str(&format!(
            "Volatility:       {:>10.2}%\n",
            self.summary.volatility * 100.0
        ));
        output.push_str(&format!(
            "Sharpe Ratio:     {:>10.3}\n",
            self.summary.sharpe_ratio
        ));
        output.push_str(&format!(
            "Sortino Ratio:    {:>10.3}\n",
            self.summary.sortino_ratio
        ));
        output.push_str(&format!(
            "Max Drawdown:     {:>10.2}%\n",
            self.summary.max_drawdown * 100.0
        ));
        output.push_str(&format!(
            "Calmar Ratio:     {:>10.3}\n\n",
            self.summary.calmar_ratio
        ));

        // Trade Statistics
        output.push_str("Trade Statistics\n");
        output.push_str("────────────────\n");
        output.push_str(&format!(
            "Total Trades:     {:>10}\n",
            self.trade_stats.total_trades
        ));
        output.push_str(&format!(
            "Winning Trades:   {:>10}\n",
            self.trade_stats.winning_trades
        ));
        output.push_str(&format!(
            "Losing Trades:    {:>10}\n",
            self.trade_stats.losing_trades
        ));
        output.push_str(&format!(
            "Win Rate:         {:>10.2}%\n",
            self.trade_stats.win_rate * 100.0
        ));
        output.push_str(&format!(
            "Avg Win:          {:>10.4}%\n",
            self.trade_stats.avg_win * 100.0
        ));
        output.push_str(&format!(
            "Avg Loss:         {:>10.4}%\n",
            self.trade_stats.avg_loss * 100.0
        ));
        output.push_str(&format!(
            "Profit Factor:    {:>10.3}\n",
            self.trade_stats.profit_factor
        ));
        output.push_str(&format!(
            "Total Commission: ${:>9.2}\n\n",
            self.trade_stats.total_commission
        ));

        // Monthly Returns Table
        if !self.monthly_returns.is_empty() {
            output.push_str("Monthly Returns (%)\n");
            output.push_str("───────────────────\n");
            output.push_str("      Jan   Feb   Mar   Apr   May   Jun   Jul   Aug   Sep   Oct   Nov   Dec   Year\n");

            let mut by_year: HashMap<i32, [Option<f64>; 12]> = HashMap::new();
            for mr in &self.monthly_returns {
                let entry = by_year.entry(mr.year).or_insert([None; 12]);
                entry[(mr.month - 1) as usize] = Some(mr.return_pct);
            }

            let mut years: Vec<i32> = by_year.keys().copied().collect();
            years.sort();

            for year in years {
                let returns = by_year.get(&year).unwrap();
                output.push_str(&format!("{} ", year));

                let mut year_return = 1.0;
                for month_return in returns {
                    if let Some(r) = month_return {
                        output.push_str(&format!("{:>5.1} ", r * 100.0));
                        year_return *= 1.0 + r;
                    } else {
                        output.push_str("    - ");
                    }
                }
                output.push_str(&format!("{:>5.1}\n", (year_return - 1.0) * 100.0));
            }
            output.push('\n');
        }

        // Drawdowns
        if !self.drawdowns.is_empty() {
            output.push_str("Worst Drawdowns\n");
            output.push_str("───────────────\n");
            output.push_str("Start       Trough      End         Drawdown  Duration  Recovery\n");

            let mut sorted_dd = self.drawdowns.clone();
            sorted_dd.sort_by(|a, b| {
                b.drawdown_pct
                    .partial_cmp(&a.drawdown_pct)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });

            for dd in sorted_dd.iter().take(5) {
                let end_str = dd
                    .end_date
                    .map(|d| d.to_string())
                    .unwrap_or_else(|| "ongoing".to_string());
                let recovery_str = dd
                    .recovery_days
                    .map(|d| format!("{} days", d))
                    .unwrap_or_else(|| "-".to_string());

                output.push_str(&format!(
                    "{}  {}  {:>10}  {:>7.2}%  {:>5} days  {}\n",
                    dd.start_date,
                    dd.trough_date,
                    end_str,
                    dd.drawdown_pct * 100.0,
                    dd.duration_days,
                    recovery_str,
                ));
            }
        }

        output.push_str("\n═══════════════════════════════════════════════════════════════\n");

        output
    }

    /// Convert to JSON string.
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

fn calculate_monthly_returns(returns: &[(TradingDate, f64)]) -> Vec<MonthlyReturn> {
    let mut monthly: HashMap<(i32, u32), f64> = HashMap::new();

    for (date, ret) in returns {
        let key = (date.year(), date.month());
        let entry = monthly.entry(key).or_insert(1.0);
        *entry *= 1.0 + ret;
    }

    let mut result: Vec<MonthlyReturn> = monthly
        .into_iter()
        .map(|((year, month), total)| MonthlyReturn {
            year,
            month,
            return_pct: total - 1.0,
        })
        .collect();

    result.sort_by(|a, b| (a.year, a.month).cmp(&(b.year, b.month)));

    result
}

fn calculate_drawdowns(portfolio_values: &[(TradingDate, f64)]) -> Vec<DrawdownPeriod> {
    if portfolio_values.is_empty() {
        return Vec::new();
    }

    let mut drawdowns = Vec::new();
    let mut max_value = portfolio_values[0].1;
    let mut max_date = portfolio_values[0].0;
    let mut in_drawdown = false;
    let mut current_drawdown: Option<DrawdownPeriod> = None;

    for (date, value) in portfolio_values {
        if *value > max_value {
            // New high - close any existing drawdown
            if let Some(mut dd) = current_drawdown.take() {
                dd.end_date = Some(*date);
                dd.recovery_days = Some(dd.trough_date.days_between(date));
                drawdowns.push(dd);
            }
            max_value = *value;
            max_date = *date;
            in_drawdown = false;
        } else {
            let drawdown_pct = (max_value - value) / max_value;
            if drawdown_pct > 0.01 {
                // Significant drawdown
                if !in_drawdown {
                    // Start new drawdown
                    current_drawdown = Some(DrawdownPeriod {
                        start_date: max_date,
                        trough_date: *date,
                        end_date: None,
                        drawdown_pct,
                        duration_days: max_date.days_between(date),
                        recovery_days: None,
                    });
                    in_drawdown = true;
                } else if let Some(ref mut dd) = current_drawdown {
                    // Update existing drawdown
                    if drawdown_pct > dd.drawdown_pct {
                        dd.trough_date = *date;
                        dd.drawdown_pct = drawdown_pct;
                    }
                    dd.duration_days = dd.start_date.days_between(date);
                }
            }
        }
    }

    // Add any ongoing drawdown
    if let Some(dd) = current_drawdown {
        drawdowns.push(dd);
    }

    drawdowns
}

fn calculate_trade_stats(result: &BacktestResult) -> TradeStatistics {
    let trades = &result.trades;
    let total_trades = trades.len();

    if total_trades == 0 {
        return TradeStatistics {
            total_trades: 0,
            winning_trades: 0,
            losing_trades: 0,
            win_rate: 0.0,
            avg_win: 0.0,
            avg_loss: 0.0,
            profit_factor: 0.0,
            avg_trade: 0.0,
            total_commission: 0.0,
        };
    }

    let total_commission: f64 = trades.iter().map(|t| t.commission).sum();

    // Simplified trade analysis
    // In a real implementation, we'd track entry/exit prices per position
    TradeStatistics {
        total_trades,
        winning_trades: total_trades / 2, // Placeholder
        losing_trades: total_trades / 2,  // Placeholder
        win_rate: 0.5,                    // Placeholder
        avg_win: 0.01,                    // Placeholder
        avg_loss: -0.01,                  // Placeholder
        profit_factor: 1.0,               // Placeholder
        avg_trade: 0.0,
        total_commission,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_monthly_returns() {
        let returns = vec![
            (TradingDate::new(2024, 1, 2).unwrap(), 0.01),
            (TradingDate::new(2024, 1, 3).unwrap(), 0.02),
            (TradingDate::new(2024, 2, 1).unwrap(), -0.01),
            (TradingDate::new(2024, 2, 2).unwrap(), 0.01),
        ];

        let monthly = calculate_monthly_returns(&returns);
        assert_eq!(monthly.len(), 2);
    }

    #[test]
    fn test_drawdown_detection() {
        let values = vec![
            (TradingDate::new(2024, 1, 2).unwrap(), 100.0),
            (TradingDate::new(2024, 1, 3).unwrap(), 110.0),
            (TradingDate::new(2024, 1, 4).unwrap(), 95.0), // Drawdown starts
            (TradingDate::new(2024, 1, 5).unwrap(), 90.0), // Trough
            (TradingDate::new(2024, 1, 8).unwrap(), 100.0),
            (TradingDate::new(2024, 1, 9).unwrap(), 115.0), // Recovery
        ];

        let drawdowns = calculate_drawdowns(&values);
        assert!(!drawdowns.is_empty());

        // Max drawdown should be from 110 to 90 = 18.18%
        let max_dd = drawdowns.iter().map(|d| d.drawdown_pct).fold(0.0, f64::max);
        assert!(max_dd > 0.15);
    }
}
