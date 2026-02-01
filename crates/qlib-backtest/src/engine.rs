//! Backtest engine for running simulations.

#[cfg(test)]
use qlib_core::Price;
use qlib_core::{Error, Frequency, Instrument, Quantity, Result, Side, TradingDate};
use qlib_data::Calendar;
use qlib_portfolio::{AccountConfig, Order, Portfolio, PortfolioMetrics};
use qlib_strategy::{Strategy, StrategyOutput, TradeDecision};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use crate::exchange::{BarData, ExchangeConfig, SimulatedExchange};
use crate::metrics::PerformanceMetrics;

/// Backtest configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BacktestConfig {
    /// Initial capital.
    pub initial_capital: f64,
    /// Start date.
    pub start_date: TradingDate,
    /// End date.
    pub end_date: TradingDate,
    /// Data frequency.
    pub frequency: Frequency,
    /// Benchmark instrument (for comparison).
    pub benchmark: Option<Instrument>,
    /// Exchange configuration.
    #[serde(default)]
    pub exchange: ExchangeConfig,
    /// Account configuration.
    #[serde(default)]
    pub account: AccountConfig,
}

impl BacktestConfig {
    /// Create a new backtest configuration.
    pub fn new(initial_capital: f64, start_date: TradingDate, end_date: TradingDate) -> Self {
        BacktestConfig {
            initial_capital,
            start_date,
            end_date,
            frequency: Frequency::Day,
            benchmark: None,
            exchange: ExchangeConfig::default(),
            account: AccountConfig::with_cash(initial_capital),
        }
    }

    /// Set the benchmark.
    pub fn with_benchmark(mut self, benchmark: Instrument) -> Self {
        self.benchmark = Some(benchmark);
        self
    }

    /// Set the frequency.
    pub fn with_frequency(mut self, frequency: Frequency) -> Self {
        self.frequency = frequency;
        self
    }
}

/// Backtest result containing all simulation data.
#[derive(Debug, Clone)]
pub struct BacktestResult {
    /// Performance metrics.
    pub metrics: PerformanceMetrics,
    /// Portfolio metrics.
    pub portfolio_metrics: PortfolioMetrics,
    /// Daily portfolio values.
    pub portfolio_values: Vec<(TradingDate, f64)>,
    /// Daily returns.
    pub returns: Vec<(TradingDate, f64)>,
    /// Benchmark returns (if available).
    pub benchmark_returns: Option<Vec<(TradingDate, f64)>>,
    /// Trade log.
    pub trades: Vec<TradeLog>,
    /// Configuration used.
    pub config: BacktestConfig,
}

impl BacktestResult {
    /// Get the final portfolio value.
    pub fn final_value(&self) -> f64 {
        self.portfolio_values.last().map(|(_, v)| *v).unwrap_or(0.0)
    }

    /// Get the total return.
    pub fn total_return(&self) -> f64 {
        self.metrics.total_return
    }

    /// Get the Sharpe ratio.
    pub fn sharpe_ratio(&self) -> f64 {
        self.metrics.sharpe_ratio
    }

    /// Get the maximum drawdown.
    pub fn max_drawdown(&self) -> f64 {
        self.metrics.max_drawdown
    }

    /// Print a summary of the results.
    pub fn summary(&self) -> String {
        format!(
            "Backtest Results\n\
             ================\n\
             Period: {} to {}\n\
             Initial Capital: ${:.2}\n\
             Final Value: ${:.2}\n\
             \n\
             {}",
            self.config.start_date,
            self.config.end_date,
            self.config.initial_capital,
            self.final_value(),
            self.metrics.summary()
        )
    }
}

/// Trade log entry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TradeLog {
    /// Trade date.
    pub date: TradingDate,
    /// Instrument traded.
    pub instrument: Instrument,
    /// Trade side.
    pub side: Side,
    /// Quantity.
    pub quantity: i64,
    /// Execution price.
    pub price: f64,
    /// Commission.
    pub commission: f64,
    /// Trade value.
    pub value: f64,
}

/// Backtest engine for running simulations.
pub struct BacktestEngine {
    config: BacktestConfig,
    exchange: SimulatedExchange,
    portfolio: Portfolio,
    calendar: Calendar,
    market_data: HashMap<TradingDate, HashMap<Instrument, BarData>>,
    trade_log: Vec<TradeLog>,
}

impl BacktestEngine {
    /// Create a new backtest engine.
    pub fn new(config: BacktestConfig, calendar: Calendar) -> Self {
        let exchange = SimulatedExchange::new(config.exchange.clone());
        let portfolio = Portfolio::new(config.account.clone(), config.start_date);

        BacktestEngine {
            config,
            exchange,
            portfolio,
            calendar,
            market_data: HashMap::new(),
            trade_log: Vec::new(),
        }
    }

    /// Set market data for all instruments.
    pub fn set_market_data(&mut self, data: HashMap<TradingDate, HashMap<Instrument, BarData>>) {
        self.market_data = data;
    }

    /// Add market data for a single date.
    pub fn add_market_data(&mut self, date: TradingDate, data: HashMap<Instrument, BarData>) {
        self.market_data.insert(date, data);
    }

    /// Run the backtest with a strategy.
    pub fn run<S: Strategy>(&mut self, strategy: &S) -> Result<BacktestResult> {
        let trading_days = self
            .calendar
            .trading_days_between(self.config.start_date, self.config.end_date);

        if trading_days.is_empty() {
            return Err(Error::Backtest("No trading days in range".to_string()));
        }

        let mut portfolio_values = Vec::new();
        let mut returns = Vec::new();
        let mut prev_value = self.config.initial_capital;

        for date in trading_days {
            // Get market data for today
            let market_data = match self.market_data.get(&date) {
                Some(data) => data.clone(),
                None => continue, // Skip days without data
            };

            // Update portfolio prices
            self.exchange
                .update_portfolio_prices(&mut self.portfolio, &market_data, date);

            // Record portfolio value
            let current_value = self.portfolio.total_value().to_f64();
            portfolio_values.push((date, current_value));

            // Calculate return
            if prev_value > 0.0 {
                let daily_return = (current_value - prev_value) / prev_value;
                returns.push((date, daily_return));
            }
            prev_value = current_value;

            // Get strategy decisions
            // Convert portfolio holdings to the format expected by strategy
            let current_holdings = self.portfolio.get_weights();

            // Create a simple ModelOutput for the strategy
            // In a real implementation, this would come from a model
            let predictions = create_mock_predictions(&market_data, date);
            let strategy_output = strategy.generate_decisions(&predictions, &current_holdings)?;

            // Execute trade decisions
            self.execute_decisions(&strategy_output, &market_data, date)?;

            // Take portfolio snapshot
            self.portfolio.snapshot(date);
        }

        // Calculate final metrics
        let values: Vec<f64> = portfolio_values.iter().map(|(_, v)| *v).collect();
        let metrics = PerformanceMetrics::from_values(&values, 252.0);
        let portfolio_metrics = self.portfolio.calculate_metrics();

        Ok(BacktestResult {
            metrics,
            portfolio_metrics,
            portfolio_values,
            returns,
            benchmark_returns: None,
            trades: self.trade_log.clone(),
            config: self.config.clone(),
        })
    }

    /// Execute trade decisions.
    /// Sells are executed before buys to free up cash for new positions.
    fn execute_decisions(
        &mut self,
        output: &StrategyOutput,
        market_data: &HashMap<Instrument, BarData>,
        date: TradingDate,
    ) -> Result<()> {
        let decisions = output.get_decisions(date);

        // Separate sells and buys - execute sells first to free up cash
        let sells: Vec<_> = decisions.iter().filter(|d| d.side == Side::Sell).collect();
        let buys: Vec<_> = decisions.iter().filter(|d| d.side == Side::Buy).collect();

        // Execute sells first
        for decision in sells {
            self.execute_decision(decision, market_data, date)?;
        }

        // Then execute buys
        for decision in buys {
            self.execute_decision(decision, market_data, date)?;
        }

        Ok(())
    }

    /// Execute a single trade decision.
    fn execute_decision(
        &mut self,
        decision: &TradeDecision,
        market_data: &HashMap<Instrument, BarData>,
        date: TradingDate,
    ) -> Result<()> {
        let bar = match market_data.get(&decision.instrument) {
            Some(bar) => bar,
            None => return Ok(()), // Skip if no market data
        };

        // Calculate quantity from target weight if not specified
        let quantity = decision.quantity.unwrap_or_else(|| {
            let portfolio_value = self.portfolio.total_value().to_f64();
            let target_value = portfolio_value * decision.target_weight;
            let price = bar.close.to_f64();
            if price > 0.0 {
                Quantity::new((target_value / price).floor() as i64)
            } else {
                Quantity::zero()
            }
        });

        if quantity.is_zero() {
            return Ok(());
        }

        // For buy orders, ensure we don't exceed available cash
        let adjusted_quantity = if decision.side == Side::Buy {
            let available = self.portfolio.cash().to_f64();
            let price = bar.close.to_f64();
            let max_shares = (available / price).floor() as i64;
            Quantity::new(quantity.as_i64().min(max_shares))
        } else {
            quantity
        };

        if adjusted_quantity.is_zero() {
            return Ok(());
        }

        // Create and submit order - use limit order at close price for accurate cost estimation
        let order = Order::limit(
            decision.instrument.clone(),
            decision.side,
            adjusted_quantity,
            bar.close,
        );

        // Execute order directly (simplified - no order queuing)
        let (exec_price, fill_qty, commission) = self.exchange.execute_order(&order, bar)?;

        // Execute in portfolio
        let order_id = self.portfolio.submit_order(order)?;
        self.portfolio
            .execute_order(order_id, exec_price, fill_qty, commission, date)?;

        // Log trade
        self.trade_log.push(TradeLog {
            date,
            instrument: decision.instrument.clone(),
            side: decision.side,
            quantity: fill_qty.as_i64(),
            price: exec_price.to_f64(),
            commission: commission.to_f64(),
            value: exec_price.to_f64() * fill_qty.as_i64() as f64,
        });

        Ok(())
    }

    /// Get the current portfolio.
    pub fn portfolio(&self) -> &Portfolio {
        &self.portfolio
    }

    /// Get the trade log.
    pub fn trade_log(&self) -> &[TradeLog] {
        &self.trade_log
    }
}

/// Create mock predictions from market data (for testing).
fn create_mock_predictions(
    market_data: &HashMap<Instrument, BarData>,
    date: TradingDate,
) -> qlib_model::ModelOutput {
    use ndarray::Array1;

    let instruments: Vec<Instrument> = market_data.keys().cloned().collect();
    let n = instruments.len();

    // Use returns as mock predictions
    let predictions: Vec<f64> = market_data
        .values()
        .map(|bar| (bar.close.to_f64() - bar.open.to_f64()) / bar.open.to_f64())
        .collect();

    qlib_model::ModelOutput::new(Array1::from_vec(predictions), vec![date; n], instruments)
}

#[cfg(test)]
mod tests {
    use super::*;
    use qlib_core::Exchange;
    use qlib_strategy::TopKStrategy;
    use rust_decimal_macros::dec;

    fn create_test_market_data() -> HashMap<TradingDate, HashMap<Instrument, BarData>> {
        let mut data = HashMap::new();

        let instruments = vec![
            Instrument::new("AAPL", Exchange::NASDAQ),
            Instrument::new("MSFT", Exchange::NASDAQ),
            Instrument::new("GOOGL", Exchange::NASDAQ),
        ];

        // Create 10 days of data
        for day in 1..=10 {
            let date = TradingDate::new(2024, 1, day + 1).unwrap();
            let mut day_data = HashMap::new();

            for (i, inst) in instruments.iter().enumerate() {
                let base = 100.0 + (i * 10) as f64;
                let price = base + (day as f64 * 0.5 * (i as f64 + 1.0));
                day_data.insert(
                    inst.clone(),
                    BarData {
                        open: Price::from_f64(price - 1.0),
                        high: Price::from_f64(price + 2.0),
                        low: Price::from_f64(price - 2.0),
                        close: Price::from_f64(price),
                        volume: 1000000,
                    },
                );
            }

            data.insert(date, day_data);
        }

        data
    }

    #[test]
    fn test_backtest_engine_creation() {
        let start = TradingDate::new(2024, 1, 2).unwrap();
        let end = TradingDate::new(2024, 1, 31).unwrap();

        let config = BacktestConfig::new(100000.0, start, end);
        let calendar = Calendar::basic("TEST", start, end);

        let engine = BacktestEngine::new(config, calendar);

        assert_eq!(engine.portfolio().cash().to_f64(), 100000.0);
    }

    #[test]
    fn test_backtest_run() {
        let start = TradingDate::new(2024, 1, 2).unwrap();
        let end = TradingDate::new(2024, 1, 15).unwrap();

        let config = BacktestConfig::new(100000.0, start, end);
        let calendar = Calendar::basic("TEST", start, end);

        let mut engine = BacktestEngine::new(config, calendar);
        engine.set_market_data(create_test_market_data());

        let strategy = TopKStrategy::default_config(2);

        let result = engine.run(&strategy).unwrap();

        assert!(!result.portfolio_values.is_empty());
        assert!(result.final_value() > 0.0);
    }
}
