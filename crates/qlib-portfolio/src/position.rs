//! Position tracking.

use qlib_core::{Instrument, Price, Quantity, TradingDate};
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};

/// Position side (long or short).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PositionSide {
    /// Long position (own the asset).
    Long,
    /// Short position (borrowed and sold).
    Short,
}

impl PositionSide {
    /// Get the sign for this position side.
    pub fn sign(&self) -> i64 {
        match self {
            PositionSide::Long => 1,
            PositionSide::Short => -1,
        }
    }
}

/// A position in a single instrument.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Position {
    /// The instrument.
    pub instrument: Instrument,
    /// Current quantity (positive for long, negative for short).
    pub quantity: Quantity,
    /// Average entry price.
    pub avg_price: Price,
    /// Current market price.
    pub market_price: Price,
    /// Date when position was opened.
    pub open_date: TradingDate,
    /// Date of last update.
    pub last_update: TradingDate,
    /// Realized profit/loss from partial closes.
    pub realized_pnl: Price,
}

impl Position {
    /// Create a new position.
    pub fn new(
        instrument: Instrument,
        quantity: Quantity,
        price: Price,
        date: TradingDate,
    ) -> Self {
        Position {
            instrument,
            quantity,
            avg_price: price,
            market_price: price,
            open_date: date,
            last_update: date,
            realized_pnl: Price::zero(),
        }
    }

    /// Create a long position.
    pub fn long(instrument: Instrument, quantity: i64, price: Price, date: TradingDate) -> Self {
        Self::new(instrument, Quantity::new(quantity.abs()), price, date)
    }

    /// Create a short position.
    pub fn short(instrument: Instrument, quantity: i64, price: Price, date: TradingDate) -> Self {
        Self::new(instrument, Quantity::new(-quantity.abs()), price, date)
    }

    /// Get the position side.
    pub fn side(&self) -> PositionSide {
        if self.quantity.as_i64() >= 0 {
            PositionSide::Long
        } else {
            PositionSide::Short
        }
    }

    /// Check if this is a long position.
    pub fn is_long(&self) -> bool {
        self.quantity.as_i64() >= 0
    }

    /// Check if this is a short position.
    pub fn is_short(&self) -> bool {
        self.quantity.as_i64() < 0
    }

    /// Check if position is closed (zero quantity).
    pub fn is_closed(&self) -> bool {
        self.quantity.is_zero()
    }

    /// Get absolute quantity.
    pub fn abs_quantity(&self) -> Quantity {
        self.quantity.abs()
    }

    /// Get the position value at market price.
    pub fn market_value(&self) -> Price {
        Price::new(self.market_price.as_decimal() * Decimal::from(self.quantity.as_i64().abs()))
    }

    /// Get the position cost basis.
    pub fn cost_basis(&self) -> Price {
        Price::new(self.avg_price.as_decimal() * Decimal::from(self.quantity.as_i64().abs()))
    }

    /// Get unrealized profit/loss.
    pub fn unrealized_pnl(&self) -> Price {
        let qty = self.quantity.as_i64();
        if qty == 0 {
            return Price::zero();
        }

        let diff = self.market_price.as_decimal() - self.avg_price.as_decimal();
        Price::new(diff * Decimal::from(qty))
    }

    /// Get total profit/loss (realized + unrealized).
    pub fn total_pnl(&self) -> Price {
        self.realized_pnl + self.unrealized_pnl()
    }

    /// Get return percentage.
    pub fn return_pct(&self) -> f64 {
        let cost = self.cost_basis();
        if cost.is_zero() {
            return 0.0;
        }
        self.unrealized_pnl().to_f64() / cost.to_f64()
    }

    /// Update market price.
    pub fn update_price(&mut self, price: Price, date: TradingDate) {
        self.market_price = price;
        self.last_update = date;
    }

    /// Add to position (same side).
    pub fn add(&mut self, quantity: Quantity, price: Price, date: TradingDate) {
        let old_qty = self.quantity.as_i64();
        let add_qty = quantity.as_i64();
        let new_qty = old_qty + add_qty;

        if new_qty == 0 {
            // Position fully closed
            self.realize_pnl(quantity, price);
            self.quantity = Quantity::zero();
        } else if (old_qty > 0 && add_qty > 0) || (old_qty < 0 && add_qty < 0) {
            // Adding to position - update average price
            let old_cost = self.avg_price.as_decimal() * Decimal::from(old_qty.abs());
            let new_cost = price.as_decimal() * Decimal::from(add_qty.abs());
            let total_cost = old_cost + new_cost;
            let total_qty = Decimal::from(new_qty.abs());

            self.avg_price = Price::new(total_cost / total_qty);
            self.quantity = Quantity::new(new_qty);
        } else {
            // Reducing position - realize P&L
            self.realize_pnl(quantity, price);
            self.quantity = Quantity::new(new_qty);
        }

        self.market_price = price;
        self.last_update = date;
    }

    /// Realize P&L for closing trades.
    fn realize_pnl(&mut self, close_qty: Quantity, close_price: Price) {
        let closed = close_qty.as_i64().abs().min(self.quantity.as_i64().abs());
        let pnl_per_share = if self.is_long() {
            close_price.as_decimal() - self.avg_price.as_decimal()
        } else {
            self.avg_price.as_decimal() - close_price.as_decimal()
        };

        let pnl = Price::new(pnl_per_share * Decimal::from(closed));
        self.realized_pnl = self.realized_pnl + pnl;
    }

    /// Get holding period in days.
    pub fn holding_days(&self, current_date: TradingDate) -> i64 {
        self.open_date.days_between(&current_date)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qlib_core::Exchange;
    use rust_decimal_macros::dec;

    #[test]
    fn test_position_creation() {
        let inst = Instrument::new("AAPL", Exchange::NASDAQ);
        let date = TradingDate::new(2024, 1, 15).unwrap();
        let pos = Position::long(inst, 100, Price::new(dec!(150.0)), date);

        assert!(pos.is_long());
        assert_eq!(pos.quantity.as_i64(), 100);
        assert_eq!(pos.market_value().as_decimal(), dec!(15000.0));
    }

    #[test]
    fn test_position_pnl() {
        let inst = Instrument::new("AAPL", Exchange::NASDAQ);
        let date = TradingDate::new(2024, 1, 15).unwrap();
        let mut pos = Position::long(inst, 100, Price::new(dec!(100.0)), date);

        // Price goes up to 110
        pos.update_price(
            Price::new(dec!(110.0)),
            TradingDate::new(2024, 1, 16).unwrap(),
        );

        let pnl = pos.unrealized_pnl();
        assert_eq!(pnl.as_decimal(), dec!(1000.0)); // 100 shares * $10 gain

        assert!((pos.return_pct() - 0.1).abs() < 0.001); // 10% return
    }

    #[test]
    fn test_position_add() {
        let inst = Instrument::new("AAPL", Exchange::NASDAQ);
        let date = TradingDate::new(2024, 1, 15).unwrap();
        let mut pos = Position::long(inst, 100, Price::new(dec!(100.0)), date);

        // Add more at different price
        pos.add(Quantity::new(100), Price::new(dec!(120.0)), date);

        assert_eq!(pos.quantity.as_i64(), 200);
        // Average price should be (100*100 + 100*120) / 200 = 110
        assert_eq!(pos.avg_price.as_decimal(), dec!(110.0));
    }

    #[test]
    fn test_position_reduce() {
        let inst = Instrument::new("AAPL", Exchange::NASDAQ);
        let date = TradingDate::new(2024, 1, 15).unwrap();
        let mut pos = Position::long(inst, 100, Price::new(dec!(100.0)), date);

        // Sell half at profit
        pos.add(Quantity::new(-50), Price::new(dec!(120.0)), date);

        assert_eq!(pos.quantity.as_i64(), 50);
        // Realized P&L should be 50 * (120 - 100) = 1000
        assert_eq!(pos.realized_pnl.as_decimal(), dec!(1000.0));
    }

    #[test]
    fn test_short_position() {
        let inst = Instrument::new("AAPL", Exchange::NASDAQ);
        let date = TradingDate::new(2024, 1, 15).unwrap();
        let mut pos = Position::short(inst, 100, Price::new(dec!(100.0)), date);

        assert!(pos.is_short());
        assert_eq!(pos.quantity.as_i64(), -100);

        // Price goes down (profit for short)
        pos.update_price(Price::new(dec!(90.0)), date);

        let pnl = pos.unrealized_pnl();
        assert_eq!(pnl.as_decimal(), dec!(1000.0)); // Profit from price drop
    }
}
