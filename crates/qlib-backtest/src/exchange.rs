//! Simulated exchange for backtesting.

use qlib_core::{Error, Instrument, Price, Quantity, Result, Side, TradingDate};
use qlib_portfolio::{Order, OrderId, Portfolio};
use rust_decimal::Decimal;
use rust_decimal_macros::dec;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use crate::commission::{CommissionModel, PercentCommission};

/// Slippage model for simulating market impact.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum SlippageModel {
    /// No slippage.
    None,
    /// Fixed percentage slippage.
    Fixed(f64),
    /// Volume-based slippage (larger orders have more impact).
    VolumeBased { base_rate: f64, volume_impact: f64 },
    /// Spread-based slippage.
    Spread(f64),
}

impl SlippageModel {
    /// Calculate slipped price.
    pub fn apply(
        &self,
        price: Price,
        side: Side,
        quantity: Quantity,
        volume: Option<u64>,
    ) -> Price {
        let slip_rate = match self {
            SlippageModel::None => dec!(0),
            SlippageModel::Fixed(rate) => Decimal::try_from(*rate).unwrap_or(dec!(0)),
            SlippageModel::VolumeBased {
                base_rate,
                volume_impact,
            } => {
                let base = Decimal::try_from(*base_rate).unwrap_or(dec!(0));
                let impact = Decimal::try_from(*volume_impact).unwrap_or(dec!(0));
                let qty = Decimal::from(quantity.as_i64().abs());
                let vol = volume.map(Decimal::from).unwrap_or(dec!(1000000));
                let vol_ratio = qty / vol;
                base + impact * vol_ratio
            }
            SlippageModel::Spread(spread) => Decimal::try_from(*spread / 2.0).unwrap_or(dec!(0)),
        };

        let adjustment = price.as_decimal() * slip_rate;
        match side {
            Side::Buy => Price::new(price.as_decimal() + adjustment),
            Side::Sell => Price::new(price.as_decimal() - adjustment),
        }
    }
}

impl Default for SlippageModel {
    fn default() -> Self {
        SlippageModel::Fixed(0.0005) // 0.05% default slippage
    }
}

/// Exchange configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExchangeConfig {
    /// Slippage model.
    pub slippage: SlippageModel,
    /// Whether partial fills are allowed.
    pub allow_partial_fills: bool,
    /// Price field to use for execution (open, high, low, close, vwap).
    pub execution_price: String,
    /// Delay in executing orders (0 = same bar, 1 = next bar).
    pub execution_delay: usize,
}

impl Default for ExchangeConfig {
    fn default() -> Self {
        ExchangeConfig {
            slippage: SlippageModel::default(),
            allow_partial_fills: true,
            execution_price: "close".to_string(),
            execution_delay: 0,
        }
    }
}

/// Market data for a single bar.
#[derive(Debug, Clone)]
pub struct BarData {
    pub open: Price,
    pub high: Price,
    pub low: Price,
    pub close: Price,
    pub volume: u64,
}

impl BarData {
    /// Get price by name.
    pub fn get_price(&self, name: &str) -> Price {
        match name.to_lowercase().as_str() {
            "open" => self.open,
            "high" => self.high,
            "low" => self.low,
            "close" => self.close,
            "vwap" => self.close, // Simplified
            _ => self.close,
        }
    }
}

/// Simulated exchange for order execution.
pub struct SimulatedExchange {
    config: ExchangeConfig,
    commission_model: Box<dyn CommissionModel>,
    pending_orders: Vec<(OrderId, TradingDate)>,
}

impl SimulatedExchange {
    /// Create a new simulated exchange.
    pub fn new(config: ExchangeConfig) -> Self {
        SimulatedExchange {
            config,
            commission_model: Box::new(PercentCommission::default_rate()),
            pending_orders: Vec::new(),
        }
    }

    /// Create with default configuration.
    pub fn default_config() -> Self {
        Self::new(ExchangeConfig::default())
    }

    /// Set the commission model.
    pub fn with_commission<C: CommissionModel + 'static>(mut self, model: C) -> Self {
        self.commission_model = Box::new(model);
        self
    }

    /// Queue an order for execution.
    pub fn queue_order(&mut self, order_id: OrderId, date: TradingDate) {
        self.pending_orders.push((order_id, date));
    }

    /// Process all pending orders with current market data.
    pub fn process_orders(
        &mut self,
        portfolio: &mut Portfolio,
        _market_data: &HashMap<Instrument, BarData>,
        current_date: TradingDate,
    ) -> Result<Vec<OrderId>> {
        let mut executed = Vec::new();

        // Collect orders to process
        let orders_to_process: Vec<OrderId> = self
            .pending_orders
            .iter()
            .filter(|(_, date)| {
                // Execute after delay
                date.days_between(&current_date) >= self.config.execution_delay as i64
            })
            .map(|(id, _)| *id)
            .collect();

        for order_id in orders_to_process {
            // Get order details from portfolio's pending orders
            let order_info = portfolio
                .positions()
                .keys()
                .next() // Placeholder - need actual order access
                .cloned();

            // For now, skip if we can't get order info
            // In a real implementation, we'd have access to the order book
            if order_info.is_none() {
                continue;
            }

            // Remove from pending
            self.pending_orders.retain(|(id, _)| *id != order_id);
            executed.push(order_id);
        }

        Ok(executed)
    }

    /// Execute a single order.
    pub fn execute_order(
        &self,
        order: &Order,
        bar_data: &BarData,
    ) -> Result<(Price, Quantity, Price)> {
        // Get base execution price
        let base_price = bar_data.get_price(&self.config.execution_price);

        // Check if order can be filled
        let can_fill = match order.order_type {
            qlib_portfolio::OrderType::Market => true,
            qlib_portfolio::OrderType::Limit => {
                if let Some(limit) = order.limit_price {
                    match order.side {
                        Side::Buy => bar_data.low <= limit,
                        Side::Sell => bar_data.high >= limit,
                    }
                } else {
                    false
                }
            }
            _ => true, // Simplified
        };

        if !can_fill {
            return Err(Error::Backtest("Order cannot be filled".to_string()));
        }

        // Calculate execution price with slippage
        let exec_price = match order.order_type {
            qlib_portfolio::OrderType::Limit => order.limit_price.unwrap_or(base_price),
            _ => self.config.slippage.apply(
                base_price,
                order.side,
                order.quantity,
                Some(bar_data.volume),
            ),
        };

        // Determine fill quantity
        let fill_qty = if self.config.allow_partial_fills {
            // Could implement volume-based partial fills
            order.quantity
        } else {
            order.quantity
        };

        // Calculate commission
        let commission = self.commission_model.calculate(order, exec_price);

        Ok((exec_price, fill_qty, commission))
    }

    /// Get the commission model name.
    pub fn commission_model_name(&self) -> &str {
        self.commission_model.name()
    }

    /// Update market prices in portfolio.
    pub fn update_portfolio_prices(
        &self,
        portfolio: &mut Portfolio,
        market_data: &HashMap<Instrument, BarData>,
        date: TradingDate,
    ) {
        let prices: HashMap<Instrument, Price> = market_data
            .iter()
            .map(|(inst, bar)| (inst.clone(), bar.close))
            .collect();

        portfolio.update_prices(&prices, date);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qlib_core::Exchange;
    use rust_decimal_macros::dec;

    fn create_test_bar() -> BarData {
        BarData {
            open: Price::new(dec!(100)),
            high: Price::new(dec!(105)),
            low: Price::new(dec!(98)),
            close: Price::new(dec!(103)),
            volume: 1000000,
        }
    }

    #[test]
    fn test_slippage_none() {
        let model = SlippageModel::None;
        let price = Price::new(dec!(100));
        let slipped = model.apply(price, Side::Buy, Quantity::new(100), None);
        assert_eq!(slipped.as_decimal(), dec!(100));
    }

    #[test]
    fn test_slippage_fixed() {
        let model = SlippageModel::Fixed(0.001);
        let price = Price::new(dec!(100));

        let buy_slipped = model.apply(price, Side::Buy, Quantity::new(100), None);
        assert!(buy_slipped.as_decimal() > dec!(100));

        let sell_slipped = model.apply(price, Side::Sell, Quantity::new(100), None);
        assert!(sell_slipped.as_decimal() < dec!(100));
    }

    #[test]
    fn test_execute_market_order() {
        let exchange = SimulatedExchange::default_config();
        let bar = create_test_bar();

        let order = Order::buy_market(Instrument::new("AAPL", Exchange::NASDAQ), 100);

        let (price, qty, commission) = exchange.execute_order(&order, &bar).unwrap();

        // Price should be close to close price with slippage
        assert!(price.as_decimal() >= dec!(103));
        assert_eq!(qty.as_i64(), 100);
        assert!(commission.as_decimal() > dec!(0));
    }

    #[test]
    fn test_execute_limit_order() {
        let exchange = SimulatedExchange::default_config();
        let bar = create_test_bar();

        // Limit buy at 99 should fill (low = 98)
        let order = Order::limit(
            Instrument::new("AAPL", Exchange::NASDAQ),
            Side::Buy,
            Quantity::new(100),
            Price::new(dec!(99)),
        );

        let result = exchange.execute_order(&order, &bar);
        assert!(result.is_ok());

        // Limit buy at 95 should not fill (low = 98)
        let order = Order::limit(
            Instrument::new("AAPL", Exchange::NASDAQ),
            Side::Buy,
            Quantity::new(100),
            Price::new(dec!(95)),
        );

        let result = exchange.execute_order(&order, &bar);
        assert!(result.is_err());
    }
}
