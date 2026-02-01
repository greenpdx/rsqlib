//! Commission models for backtesting.

use qlib_core::Price;
use qlib_portfolio::Order;
use rust_decimal::Decimal;
use rust_decimal_macros::dec;
use serde::{Deserialize, Serialize};

/// Trait for commission models.
pub trait CommissionModel: Send + Sync {
    /// Calculate commission for an order.
    fn calculate(&self, order: &Order, fill_price: Price) -> Price;

    /// Get the model name.
    fn name(&self) -> &str;
}

/// Fixed commission per trade.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FixedCommission {
    /// Commission per trade.
    pub amount: Decimal,
}

impl FixedCommission {
    /// Create a new fixed commission model.
    pub fn new(amount: f64) -> Self {
        FixedCommission {
            amount: Decimal::try_from(amount).unwrap_or(dec!(0)),
        }
    }
}

impl CommissionModel for FixedCommission {
    fn calculate(&self, _order: &Order, _fill_price: Price) -> Price {
        Price::new(self.amount)
    }

    fn name(&self) -> &str {
        "FixedCommission"
    }
}

/// Percentage-based commission.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PercentCommission {
    /// Commission rate (e.g., 0.001 = 0.1%).
    pub rate: Decimal,
    /// Minimum commission per trade.
    pub minimum: Decimal,
}

impl PercentCommission {
    /// Create a new percentage commission model.
    pub fn new(rate: f64, minimum: f64) -> Self {
        PercentCommission {
            rate: Decimal::try_from(rate).unwrap_or(dec!(0.001)),
            minimum: Decimal::try_from(minimum).unwrap_or(dec!(0)),
        }
    }

    /// Create with default settings (0.1% rate, $1 minimum).
    pub fn default_rate() -> Self {
        Self::new(0.001, 1.0)
    }
}

impl CommissionModel for PercentCommission {
    fn calculate(&self, order: &Order, fill_price: Price) -> Price {
        let qty = Decimal::from(order.quantity.as_i64().abs());
        let trade_value = fill_price.as_decimal() * qty;
        let commission = trade_value * self.rate;
        Price::new(commission.max(self.minimum))
    }

    fn name(&self) -> &str {
        "PercentCommission"
    }
}

/// Tiered commission based on trade value.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TieredCommission {
    /// Tiers: (threshold, rate) pairs.
    /// Rate applies to trades up to the threshold.
    pub tiers: Vec<(Decimal, Decimal)>,
    /// Minimum commission.
    pub minimum: Decimal,
}

impl TieredCommission {
    /// Create a new tiered commission model.
    pub fn new(tiers: Vec<(f64, f64)>, minimum: f64) -> Self {
        TieredCommission {
            tiers: tiers
                .into_iter()
                .map(|(t, r)| {
                    (
                        Decimal::try_from(t).unwrap_or(dec!(0)),
                        Decimal::try_from(r).unwrap_or(dec!(0)),
                    )
                })
                .collect(),
            minimum: Decimal::try_from(minimum).unwrap_or(dec!(0)),
        }
    }

    /// Create a typical broker tiered structure.
    pub fn typical() -> Self {
        Self::new(
            vec![
                (10000.0, 0.002),  // 0.2% for trades up to $10k
                (50000.0, 0.0015), // 0.15% for trades $10k-$50k
                (f64::MAX, 0.001), // 0.1% for trades over $50k
            ],
            5.0, // $5 minimum
        )
    }
}

impl CommissionModel for TieredCommission {
    fn calculate(&self, order: &Order, fill_price: Price) -> Price {
        let qty = Decimal::from(order.quantity.as_i64().abs());
        let trade_value = fill_price.as_decimal() * qty;

        // Find applicable rate
        let rate = self
            .tiers
            .iter()
            .find(|(threshold, _)| trade_value <= *threshold)
            .map(|(_, rate)| *rate)
            .unwrap_or(dec!(0.001));

        let commission = trade_value * rate;
        Price::new(commission.max(self.minimum))
    }

    fn name(&self) -> &str {
        "TieredCommission"
    }
}

/// Zero commission (for testing or commission-free brokers).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ZeroCommission;

impl CommissionModel for ZeroCommission {
    fn calculate(&self, _order: &Order, _fill_price: Price) -> Price {
        Price::zero()
    }

    fn name(&self) -> &str {
        "ZeroCommission"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qlib_core::{Exchange, Instrument, Quantity, Side};
    use rust_decimal_macros::dec;

    fn create_test_order(qty: i64) -> Order {
        Order::market(
            Instrument::new("AAPL", Exchange::NASDAQ),
            Side::Buy,
            Quantity::new(qty),
        )
    }

    #[test]
    fn test_fixed_commission() {
        let model = FixedCommission::new(10.0);
        let order = create_test_order(100);
        let comm = model.calculate(&order, Price::new(dec!(150)));
        assert_eq!(comm.as_decimal(), dec!(10));
    }

    #[test]
    fn test_percent_commission() {
        let model = PercentCommission::new(0.001, 5.0);
        let order = create_test_order(100);
        let fill_price = Price::new(dec!(150));
        let comm = model.calculate(&order, fill_price);

        // Trade value: 100 * 150 = 15000
        // Commission: 15000 * 0.001 = 15
        assert_eq!(comm.as_decimal(), dec!(15));
    }

    #[test]
    fn test_percent_commission_minimum() {
        let model = PercentCommission::new(0.001, 5.0);
        let order = create_test_order(10);
        let fill_price = Price::new(dec!(10));
        let comm = model.calculate(&order, fill_price);

        // Trade value: 10 * 10 = 100
        // Commission: 100 * 0.001 = 0.1, but minimum is 5
        assert_eq!(comm.as_decimal(), dec!(5));
    }

    #[test]
    fn test_tiered_commission() {
        let model = TieredCommission::typical();

        // Small trade
        let small_order = create_test_order(10);
        let small_comm = model.calculate(&small_order, Price::new(dec!(100)));
        // Trade value: 1000, rate: 0.2%, commission: 2, min: 5
        assert_eq!(small_comm.as_decimal(), dec!(5));

        // Large trade
        let large_order = create_test_order(1000);
        let large_comm = model.calculate(&large_order, Price::new(dec!(100)));
        // Trade value: 100000, rate: 0.1%, commission: 100
        assert_eq!(large_comm.as_decimal(), dec!(100));
    }

    #[test]
    fn test_zero_commission() {
        let model = ZeroCommission;
        let order = create_test_order(100);
        let comm = model.calculate(&order, Price::new(dec!(150)));
        assert_eq!(comm.as_decimal(), dec!(0));
    }
}
