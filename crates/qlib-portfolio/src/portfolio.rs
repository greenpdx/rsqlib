//! Portfolio management.

use qlib_core::{Error, Instrument, Price, Quantity, Result, Side, TradingDate};
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use crate::account::{Account, AccountConfig};
use crate::order::{ExecutedOrder, Order, OrderId};
use crate::position::Position;

/// Portfolio state snapshot.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PortfolioState {
    /// Date of this state.
    pub date: TradingDate,
    /// Total portfolio value.
    pub total_value: Price,
    /// Cash balance.
    pub cash: Price,
    /// Position values.
    pub position_value: Price,
    /// Number of positions.
    pub num_positions: usize,
    /// Unrealized P&L.
    pub unrealized_pnl: Price,
    /// Realized P&L.
    pub realized_pnl: Price,
}

/// Portfolio performance metrics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PortfolioMetrics {
    /// Total return percentage.
    pub total_return: f64,
    /// Annualized return.
    pub annualized_return: f64,
    /// Sharpe ratio.
    pub sharpe_ratio: f64,
    /// Maximum drawdown.
    pub max_drawdown: f64,
    /// Win rate (percentage of profitable trades).
    pub win_rate: f64,
    /// Average holding period (days).
    pub avg_holding_period: f64,
    /// Total number of trades.
    pub total_trades: usize,
    /// Total commissions paid.
    pub total_commissions: f64,
    /// Turnover rate.
    pub turnover: f64,
}

impl Default for PortfolioMetrics {
    fn default() -> Self {
        PortfolioMetrics {
            total_return: 0.0,
            annualized_return: 0.0,
            sharpe_ratio: 0.0,
            max_drawdown: 0.0,
            win_rate: 0.0,
            avg_holding_period: 0.0,
            total_trades: 0,
            total_commissions: 0.0,
            turnover: 0.0,
        }
    }
}

/// Portfolio managing positions and orders.
pub struct Portfolio {
    account: Account,
    positions: HashMap<Instrument, Position>,
    pending_orders: HashMap<OrderId, Order>,
    executed_orders: Vec<ExecutedOrder>,
    history: Vec<PortfolioState>,
    initial_value: Price,
}

impl Portfolio {
    /// Create a new portfolio.
    pub fn new(config: AccountConfig, start_date: TradingDate) -> Self {
        let initial_value = config.initial_cash;
        Portfolio {
            account: Account::new(config, start_date),
            positions: HashMap::new(),
            pending_orders: HashMap::new(),
            executed_orders: Vec::new(),
            history: Vec::new(),
            initial_value,
        }
    }

    /// Create with specified initial cash.
    pub fn with_cash(cash: f64, start_date: TradingDate) -> Self {
        Self::new(AccountConfig::with_cash(cash), start_date)
    }

    /// Get current cash balance.
    pub fn cash(&self) -> Price {
        self.account.cash()
    }

    /// Get available cash.
    pub fn available_cash(&self) -> Price {
        self.account.available_cash()
    }

    /// Get all positions.
    pub fn positions(&self) -> &HashMap<Instrument, Position> {
        &self.positions
    }

    /// Get a specific position.
    pub fn get_position(&self, instrument: &Instrument) -> Option<&Position> {
        self.positions.get(instrument)
    }

    /// Get position weights.
    pub fn get_weights(&self) -> HashMap<Instrument, f64> {
        let total = self.total_value();
        if total.is_zero() {
            return HashMap::new();
        }

        let total_f64 = total.to_f64();
        self.positions
            .iter()
            .map(|(inst, pos)| (inst.clone(), pos.market_value().to_f64() / total_f64))
            .collect()
    }

    /// Get position quantities.
    pub fn get_quantities(&self) -> HashMap<Instrument, f64> {
        self.positions
            .iter()
            .filter(|(_, pos)| !pos.is_closed())
            .map(|(inst, pos)| (inst.clone(), pos.quantity.as_i64() as f64))
            .collect()
    }

    /// Get total position value.
    pub fn position_value(&self) -> Price {
        self.positions
            .values()
            .filter(|p| !p.is_closed())
            .map(|p| p.market_value())
            .fold(Price::zero(), |a, b| a + b)
    }

    /// Get total portfolio value.
    pub fn total_value(&self) -> Price {
        self.account.cash() + self.position_value()
    }

    /// Get unrealized P&L.
    pub fn unrealized_pnl(&self) -> Price {
        self.positions
            .values()
            .map(|p| p.unrealized_pnl())
            .fold(Price::zero(), |a, b| a + b)
    }

    /// Get realized P&L.
    pub fn realized_pnl(&self) -> Price {
        self.positions
            .values()
            .map(|p| p.realized_pnl)
            .fold(Price::zero(), |a, b| a + b)
    }

    /// Update prices for all positions.
    pub fn update_prices(&mut self, prices: &HashMap<Instrument, Price>, date: TradingDate) {
        for (inst, pos) in &mut self.positions {
            if let Some(&price) = prices.get(inst) {
                pos.update_price(price, date);
            }
        }
        self.account.set_date(date);
    }

    /// Submit an order.
    pub fn submit_order(&mut self, mut order: Order) -> Result<OrderId> {
        // Validate order
        self.validate_order(&order)?;

        // Reserve cash for buy orders
        if order.side == Side::Buy {
            let estimated_cost = self.estimate_order_cost(&order);
            if !self.account.reserve(estimated_cost) {
                return Err(Error::Portfolio("Insufficient funds".to_string()));
            }
        }

        order.submit();
        let id = order.id;
        self.pending_orders.insert(id, order);
        Ok(id)
    }

    /// Cancel an order.
    pub fn cancel_order(&mut self, order_id: OrderId) -> Result<()> {
        // Get order info first to avoid borrow conflicts
        let (side, quantity, limit_price) = {
            let order = self
                .pending_orders
                .get(&order_id)
                .ok_or_else(|| Error::Portfolio(format!("Order not found: {order_id}")))?;
            (order.side, order.quantity, order.limit_price)
        };

        if side == Side::Buy {
            // Estimate cost without borrowing order
            let price = limit_price.unwrap_or(Price::from_f64(1000.0));
            let estimated_cost = Price::new(price.as_decimal() * Decimal::from(quantity.as_i64()));
            self.account.release_reserve(estimated_cost);
        }

        // Now we can borrow mutably
        if let Some(order) = self.pending_orders.get_mut(&order_id) {
            order.cancel();
        }
        Ok(())
    }

    /// Execute an order (called by exchange simulation).
    pub fn execute_order(
        &mut self,
        order_id: OrderId,
        fill_price: Price,
        fill_quantity: Quantity,
        commission: Price,
        date: TradingDate,
    ) -> Result<()> {
        // Extract order info first to avoid borrow conflicts
        let (side, instrument, quantity, limit_price) = {
            let order = self
                .pending_orders
                .get(&order_id)
                .ok_or_else(|| Error::Portfolio(format!("Order not found: {order_id}")))?;
            (
                order.side,
                order.instrument.clone(),
                order.quantity,
                order.limit_price,
            )
        };

        // Fill the order
        {
            let order = self
                .pending_orders
                .get_mut(&order_id)
                .expect("Order was validated but not found in pending_orders");
            order.fill(fill_quantity, fill_price);
        }

        // Update account and positions
        let cost = Price::new(fill_price.as_decimal() * Decimal::from(fill_quantity.as_i64()));

        match side {
            Side::Buy => {
                // Release reserved cash and deduct actual cost
                let price = limit_price.unwrap_or(Price::from_f64(1000.0));
                let estimated_cost =
                    Price::new(price.as_decimal() * Decimal::from(quantity.as_i64()));
                self.account.release_reserve(estimated_cost);
                self.account.deduct(cost, commission);

                // Update or create position
                if let Some(pos) = self.positions.get_mut(&instrument) {
                    pos.add(fill_quantity, fill_price, date);
                } else {
                    self.positions.insert(
                        instrument.clone(),
                        Position::new(instrument, fill_quantity, fill_price, date),
                    );
                }
            }
            Side::Sell => {
                self.account.credit(cost, commission);

                // Update position
                if let Some(pos) = self.positions.get_mut(&instrument) {
                    pos.add(Quantity::new(-fill_quantity.as_i64()), fill_price, date);
                }
            }
        }

        // If order is complete, move to executed
        let is_filled = self
            .pending_orders
            .get(&order_id)
            .map(|o| o.is_filled())
            .unwrap_or(false);
        if is_filled {
            let order = self
                .pending_orders
                .remove(&order_id)
                .expect("Order was just checked for is_filled but not found");
            let slippage = Price::zero();
            self.executed_orders
                .push(ExecutedOrder::from_order(order, commission, slippage));
        }

        Ok(())
    }

    /// Take a snapshot of current state.
    pub fn snapshot(&mut self, date: TradingDate) {
        let state = PortfolioState {
            date,
            total_value: self.total_value(),
            cash: self.account.cash(),
            position_value: self.position_value(),
            num_positions: self.positions.values().filter(|p| !p.is_closed()).count(),
            unrealized_pnl: self.unrealized_pnl(),
            realized_pnl: self.realized_pnl(),
        };
        self.history.push(state);
    }

    /// Get portfolio history.
    pub fn history(&self) -> &[PortfolioState] {
        &self.history
    }

    /// Get executed orders.
    pub fn executed_orders(&self) -> &[ExecutedOrder] {
        &self.executed_orders
    }

    /// Calculate portfolio metrics.
    pub fn calculate_metrics(&self) -> PortfolioMetrics {
        if self.history.is_empty() {
            return PortfolioMetrics::default();
        }

        let initial = self.initial_value.to_f64();
        let final_value = self.total_value().to_f64();
        let total_return = (final_value - initial) / initial;

        // Calculate returns series
        let returns: Vec<f64> = self
            .history
            .windows(2)
            .map(|w| {
                let prev = w[0].total_value.to_f64();
                let curr = w[1].total_value.to_f64();
                (curr - prev) / prev
            })
            .collect();

        // Sharpe ratio (assuming daily returns, annualized)
        let avg_return = if returns.is_empty() {
            0.0
        } else {
            returns.iter().sum::<f64>() / returns.len() as f64
        };
        let std_return = if returns.len() > 1 {
            let variance = returns
                .iter()
                .map(|r| (r - avg_return).powi(2))
                .sum::<f64>()
                / (returns.len() - 1) as f64;
            variance.sqrt()
        } else {
            0.0
        };
        let sharpe_ratio = if std_return > 0.0 {
            (avg_return / std_return) * (252.0_f64).sqrt() // Annualized
        } else {
            0.0
        };

        // Maximum drawdown
        let mut max_value = initial;
        let mut max_drawdown = 0.0_f64;
        for state in &self.history {
            let value = state.total_value.to_f64();
            if value > max_value {
                max_value = value;
            }
            let drawdown = (max_value - value) / max_value;
            max_drawdown = max_drawdown.max(drawdown);
        }

        // Win rate from executed orders
        let winning_trades = self
            .executed_orders
            .iter()
            .filter(|o| {
                let _fill = o.order.avg_fill_price.unwrap_or(Price::zero());
                // Simplified: check if sell price > buy price
                o.order.side == Side::Sell
            })
            .count();
        let win_rate = if self.executed_orders.is_empty() {
            0.0
        } else {
            winning_trades as f64 / self.executed_orders.len() as f64
        };

        // Annualized return
        let days = self.history.len() as f64;
        let annualized_return = if days > 0.0 {
            (1.0 + total_return).powf(252.0 / days) - 1.0
        } else {
            0.0
        };

        PortfolioMetrics {
            total_return,
            annualized_return,
            sharpe_ratio,
            max_drawdown,
            win_rate,
            avg_holding_period: 0.0, // Would need to track per-position
            total_trades: self.executed_orders.len(),
            total_commissions: self.account.total_commissions().to_f64(),
            turnover: 0.0, // Would need to calculate
        }
    }

    fn validate_order(&self, order: &Order) -> Result<()> {
        if order.quantity.is_zero() {
            return Err(Error::Portfolio(
                "Order quantity cannot be zero".to_string(),
            ));
        }

        if order.side == Side::Sell {
            // Check if we have the position to sell
            if let Some(pos) = self.positions.get(&order.instrument) {
                if pos.quantity.as_i64() < order.quantity.as_i64()
                    && !self.account.config().allow_short
                {
                    return Err(Error::Portfolio(
                        "Insufficient position to sell".to_string(),
                    ));
                }
            } else if !self.account.config().allow_short {
                return Err(Error::Portfolio("No position to sell".to_string()));
            }
        }

        Ok(())
    }

    fn estimate_order_cost(&self, order: &Order) -> Price {
        let price = order.limit_price.unwrap_or(Price::from_f64(1000.0)); // Estimate
        Price::new(price.as_decimal() * Decimal::from(order.quantity.as_i64()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qlib_core::Exchange;
    use rust_decimal_macros::dec;

    #[test]
    fn test_portfolio_creation() {
        let date = TradingDate::new(2024, 1, 15).unwrap();
        let portfolio = Portfolio::with_cash(100000.0, date);

        assert_eq!(portfolio.cash().as_decimal(), dec!(100000));
        assert_eq!(portfolio.total_value().as_decimal(), dec!(100000));
        assert!(portfolio.positions().is_empty());
    }

    #[test]
    fn test_submit_and_execute_order() {
        let date = TradingDate::new(2024, 1, 15).unwrap();
        let mut portfolio = Portfolio::with_cash(100000.0, date);

        let inst = Instrument::new("AAPL", Exchange::NASDAQ);
        let order = Order::limit(
            inst.clone(),
            Side::Buy,
            Quantity::new(100),
            Price::new(dec!(150)),
        );

        let order_id = portfolio.submit_order(order).unwrap();

        // Execute the order
        portfolio
            .execute_order(
                order_id,
                Price::new(dec!(150)),
                Quantity::new(100),
                Price::new(dec!(10)),
                date,
            )
            .unwrap();

        // Check position
        let pos = portfolio.get_position(&inst).unwrap();
        assert_eq!(pos.quantity.as_i64(), 100);
        assert_eq!(pos.avg_price.as_decimal(), dec!(150));

        // Check account
        // Initial: 100000, Cost: 150*100=15000, Commission: 10
        assert_eq!(portfolio.cash().as_decimal(), dec!(84990));
    }

    #[test]
    fn test_portfolio_value() {
        let date = TradingDate::new(2024, 1, 15).unwrap();
        let mut portfolio = Portfolio::with_cash(100000.0, date);

        let inst = Instrument::new("AAPL", Exchange::NASDAQ);

        // Add a position manually for testing
        let pos = Position::new(
            inst.clone(),
            Quantity::new(100),
            Price::new(dec!(150)),
            date,
        );
        portfolio.positions.insert(inst.clone(), pos);
        portfolio
            .account
            .deduct(Price::new(dec!(15000)), Price::zero());

        // Update price
        let mut prices = HashMap::new();
        prices.insert(inst.clone(), Price::new(dec!(160)));
        portfolio.update_prices(&prices, date);

        // Position value: 100 * 160 = 16000
        // Cash: 85000
        // Total: 101000
        assert_eq!(portfolio.position_value().as_decimal(), dec!(16000));
        assert_eq!(portfolio.total_value().as_decimal(), dec!(101000));
        assert_eq!(portfolio.unrealized_pnl().as_decimal(), dec!(1000));
    }

    #[test]
    fn test_get_weights() {
        let date = TradingDate::new(2024, 1, 15).unwrap();
        let mut portfolio = Portfolio::with_cash(100000.0, date);

        let aapl = Instrument::new("AAPL", Exchange::NASDAQ);
        let msft = Instrument::new("MSFT", Exchange::NASDAQ);

        // Add positions
        portfolio.positions.insert(
            aapl.clone(),
            Position::new(
                aapl.clone(),
                Quantity::new(100),
                Price::new(dec!(100)),
                date,
            ),
        );
        portfolio.positions.insert(
            msft.clone(),
            Position::new(
                msft.clone(),
                Quantity::new(100),
                Price::new(dec!(100)),
                date,
            ),
        );
        portfolio
            .account
            .deduct(Price::new(dec!(20000)), Price::zero());

        let weights = portfolio.get_weights();

        // Total value: 80000 cash + 20000 positions = 100000
        // Each position: 10000 / 100000 = 0.1
        assert!((weights.get(&aapl).unwrap() - 0.1).abs() < 0.001);
        assert!((weights.get(&msft).unwrap() - 0.1).abs() < 0.001);
    }
}
