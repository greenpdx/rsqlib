//! Order types and execution.

use qlib_core::{Instrument, Price, Quantity, Side, TradingDateTime};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicU64, Ordering};

static ORDER_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Unique order identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct OrderId(u64);

impl OrderId {
    /// Create a new unique order ID.
    pub fn new() -> Self {
        OrderId(ORDER_COUNTER.fetch_add(1, Ordering::SeqCst))
    }

    /// Get the underlying value.
    pub fn as_u64(&self) -> u64 {
        self.0
    }
}

impl Default for OrderId {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Display for OrderId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ORD-{:08}", self.0)
    }
}

/// Order type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OrderType {
    /// Market order - execute at best available price.
    Market,
    /// Limit order - execute at specified price or better.
    Limit,
    /// Stop order - become market order when price reaches stop.
    Stop,
    /// Stop-limit order.
    StopLimit,
}

impl std::fmt::Display for OrderType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OrderType::Market => write!(f, "Market"),
            OrderType::Limit => write!(f, "Limit"),
            OrderType::Stop => write!(f, "Stop"),
            OrderType::StopLimit => write!(f, "StopLimit"),
        }
    }
}

/// Order status.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OrderStatus {
    /// Order is pending submission.
    Pending,
    /// Order has been submitted.
    Submitted,
    /// Order is partially filled.
    PartiallyFilled,
    /// Order is completely filled.
    Filled,
    /// Order was cancelled.
    Cancelled,
    /// Order was rejected.
    Rejected,
    /// Order has expired.
    Expired,
}

impl OrderStatus {
    /// Check if order is still active.
    pub fn is_active(&self) -> bool {
        matches!(
            self,
            OrderStatus::Pending | OrderStatus::Submitted | OrderStatus::PartiallyFilled
        )
    }

    /// Check if order is complete (filled, cancelled, or rejected).
    pub fn is_complete(&self) -> bool {
        matches!(
            self,
            OrderStatus::Filled
                | OrderStatus::Cancelled
                | OrderStatus::Rejected
                | OrderStatus::Expired
        )
    }
}

impl std::fmt::Display for OrderStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OrderStatus::Pending => write!(f, "Pending"),
            OrderStatus::Submitted => write!(f, "Submitted"),
            OrderStatus::PartiallyFilled => write!(f, "PartiallyFilled"),
            OrderStatus::Filled => write!(f, "Filled"),
            OrderStatus::Cancelled => write!(f, "Cancelled"),
            OrderStatus::Rejected => write!(f, "Rejected"),
            OrderStatus::Expired => write!(f, "Expired"),
        }
    }
}

/// An order to buy or sell an instrument.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Order {
    /// Unique order ID.
    pub id: OrderId,
    /// Target instrument.
    pub instrument: Instrument,
    /// Order side (buy/sell).
    pub side: Side,
    /// Order type.
    pub order_type: OrderType,
    /// Requested quantity.
    pub quantity: Quantity,
    /// Limit price (for limit/stop-limit orders).
    pub limit_price: Option<Price>,
    /// Stop price (for stop/stop-limit orders).
    pub stop_price: Option<Price>,
    /// Current status.
    pub status: OrderStatus,
    /// Filled quantity.
    pub filled_quantity: Quantity,
    /// Average fill price.
    pub avg_fill_price: Option<Price>,
    /// Creation timestamp.
    pub created_at: TradingDateTime,
    /// Last update timestamp.
    pub updated_at: TradingDateTime,
}

impl Order {
    /// Create a new market order.
    pub fn market(instrument: Instrument, side: Side, quantity: Quantity) -> Self {
        let now = TradingDateTime::now();
        Order {
            id: OrderId::new(),
            instrument,
            side,
            order_type: OrderType::Market,
            quantity,
            limit_price: None,
            stop_price: None,
            status: OrderStatus::Pending,
            filled_quantity: Quantity::zero(),
            avg_fill_price: None,
            created_at: now,
            updated_at: now,
        }
    }

    /// Create a new limit order.
    pub fn limit(instrument: Instrument, side: Side, quantity: Quantity, price: Price) -> Self {
        let now = TradingDateTime::now();
        Order {
            id: OrderId::new(),
            instrument,
            side,
            order_type: OrderType::Limit,
            quantity,
            limit_price: Some(price),
            stop_price: None,
            status: OrderStatus::Pending,
            filled_quantity: Quantity::zero(),
            avg_fill_price: None,
            created_at: now,
            updated_at: now,
        }
    }

    /// Create a buy market order.
    pub fn buy_market(instrument: Instrument, quantity: i64) -> Self {
        Self::market(instrument, Side::Buy, Quantity::new(quantity))
    }

    /// Create a sell market order.
    pub fn sell_market(instrument: Instrument, quantity: i64) -> Self {
        Self::market(instrument, Side::Sell, Quantity::new(quantity))
    }

    /// Get remaining quantity to fill.
    pub fn remaining_quantity(&self) -> Quantity {
        self.quantity - self.filled_quantity
    }

    /// Check if order is fully filled.
    pub fn is_filled(&self) -> bool {
        self.status == OrderStatus::Filled
    }

    /// Check if order is still active.
    pub fn is_active(&self) -> bool {
        self.status.is_active()
    }

    /// Fill the order (partially or fully).
    pub fn fill(&mut self, quantity: Quantity, price: Price) {
        let new_filled = self.filled_quantity + quantity;

        // Update average fill price
        if let Some(avg) = self.avg_fill_price {
            let old_value =
                avg.as_decimal() * rust_decimal::Decimal::from(self.filled_quantity.as_i64());
            let new_value = price.as_decimal() * rust_decimal::Decimal::from(quantity.as_i64());
            let total_qty = rust_decimal::Decimal::from(new_filled.as_i64());
            self.avg_fill_price = Some(Price::new((old_value + new_value) / total_qty));
        } else {
            self.avg_fill_price = Some(price);
        }

        self.filled_quantity = new_filled;
        self.updated_at = TradingDateTime::now();

        if self.filled_quantity >= self.quantity {
            self.status = OrderStatus::Filled;
        } else {
            self.status = OrderStatus::PartiallyFilled;
        }
    }

    /// Cancel the order.
    pub fn cancel(&mut self) {
        if self.status.is_active() {
            self.status = OrderStatus::Cancelled;
            self.updated_at = TradingDateTime::now();
        }
    }

    /// Reject the order.
    pub fn reject(&mut self) {
        self.status = OrderStatus::Rejected;
        self.updated_at = TradingDateTime::now();
    }

    /// Submit the order.
    pub fn submit(&mut self) {
        if self.status == OrderStatus::Pending {
            self.status = OrderStatus::Submitted;
            self.updated_at = TradingDateTime::now();
        }
    }
}

/// An executed order with fill details.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecutedOrder {
    /// The original order.
    pub order: Order,
    /// Execution timestamp.
    pub executed_at: TradingDateTime,
    /// Commission paid.
    pub commission: Price,
    /// Slippage (difference from expected price).
    pub slippage: Price,
}

impl ExecutedOrder {
    /// Create from a filled order.
    pub fn from_order(order: Order, commission: Price, slippage: Price) -> Self {
        ExecutedOrder {
            executed_at: TradingDateTime::now(),
            order,
            commission,
            slippage,
        }
    }

    /// Get the total cost including commission.
    pub fn total_cost(&self) -> Price {
        let fill_price = self.order.avg_fill_price.unwrap_or(Price::zero());
        let qty = self.order.filled_quantity.as_i64().abs();
        let base_cost = Price::new(fill_price.as_decimal() * rust_decimal::Decimal::from(qty));
        base_cost + self.commission
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qlib_core::Exchange;
    use rust_decimal_macros::dec;

    #[test]
    fn test_order_creation() {
        let inst = Instrument::new("AAPL", Exchange::NASDAQ);
        let order = Order::buy_market(inst, 100);

        assert_eq!(order.side, Side::Buy);
        assert_eq!(order.quantity.as_i64(), 100);
        assert_eq!(order.order_type, OrderType::Market);
        assert_eq!(order.status, OrderStatus::Pending);
    }

    #[test]
    fn test_order_fill() {
        let inst = Instrument::new("AAPL", Exchange::NASDAQ);
        let mut order = Order::buy_market(inst, 100);

        order.submit();
        assert_eq!(order.status, OrderStatus::Submitted);

        order.fill(Quantity::new(50), Price::new(dec!(150.0)));
        assert_eq!(order.status, OrderStatus::PartiallyFilled);
        assert_eq!(order.filled_quantity.as_i64(), 50);

        order.fill(Quantity::new(50), Price::new(dec!(151.0)));
        assert_eq!(order.status, OrderStatus::Filled);
        assert_eq!(order.filled_quantity.as_i64(), 100);

        // Average price should be (50*150 + 50*151) / 100 = 150.5
        let avg = order.avg_fill_price.unwrap();
        assert_eq!(avg.as_decimal(), dec!(150.5));
    }

    #[test]
    fn test_order_cancel() {
        let inst = Instrument::new("AAPL", Exchange::NASDAQ);
        let mut order = Order::buy_market(inst, 100);

        order.submit();
        order.cancel();

        assert_eq!(order.status, OrderStatus::Cancelled);
        assert!(!order.is_active());
    }

    #[test]
    fn test_order_id_uniqueness() {
        let id1 = OrderId::new();
        let id2 = OrderId::new();
        assert_ne!(id1, id2);
    }
}
