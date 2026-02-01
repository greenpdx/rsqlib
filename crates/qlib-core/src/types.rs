//! Common financial types.

use ordered_float::OrderedFloat;
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::ops::{Add, Div, Mul, Sub};

/// Price type using Decimal for exact financial calculations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Price(pub Decimal);

impl Price {
    /// Create a new price from a decimal value.
    pub fn new(value: Decimal) -> Self {
        Price(value)
    }

    /// Create a price from an f64 value.
    pub fn from_f64(value: f64) -> Self {
        Price(Decimal::try_from(value).unwrap_or_default())
    }

    /// Create a zero price.
    pub fn zero() -> Self {
        Price(Decimal::ZERO)
    }

    /// Check if this price is zero.
    pub fn is_zero(&self) -> bool {
        self.0.is_zero()
    }

    /// Get the underlying decimal value.
    pub fn as_decimal(&self) -> Decimal {
        self.0
    }

    /// Convert to f64 (may lose precision).
    pub fn to_f64(&self) -> f64 {
        use rust_decimal::prelude::ToPrimitive;
        self.0.to_f64().unwrap_or(0.0)
    }

    /// Round to a specific number of decimal places.
    pub fn round(&self, dp: u32) -> Self {
        Price(self.0.round_dp(dp))
    }
}

impl fmt::Display for Price {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:.4}", self.0)
    }
}

impl Default for Price {
    fn default() -> Self {
        Price::zero()
    }
}

impl From<f64> for Price {
    fn from(value: f64) -> Self {
        Price::from_f64(value)
    }
}

impl From<Decimal> for Price {
    fn from(value: Decimal) -> Self {
        Price(value)
    }
}

impl Add for Price {
    type Output = Self;
    fn add(self, rhs: Self) -> Self::Output {
        Price(self.0 + rhs.0)
    }
}

impl Sub for Price {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self::Output {
        Price(self.0 - rhs.0)
    }
}

impl Mul<Decimal> for Price {
    type Output = Self;
    fn mul(self, rhs: Decimal) -> Self::Output {
        Price(self.0 * rhs)
    }
}

impl Div<Decimal> for Price {
    type Output = Self;
    fn div(self, rhs: Decimal) -> Self::Output {
        Price(self.0 / rhs)
    }
}

/// Quantity type for shares/contracts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Quantity(pub i64);

impl Quantity {
    /// Create a new quantity.
    pub fn new(value: i64) -> Self {
        Quantity(value)
    }

    /// Create a zero quantity.
    pub fn zero() -> Self {
        Quantity(0)
    }

    /// Check if this quantity is zero.
    pub fn is_zero(&self) -> bool {
        self.0 == 0
    }

    /// Check if this quantity is positive.
    pub fn is_positive(&self) -> bool {
        self.0 > 0
    }

    /// Check if this quantity is negative.
    pub fn is_negative(&self) -> bool {
        self.0 < 0
    }

    /// Get the absolute value.
    pub fn abs(&self) -> Self {
        Quantity(self.0.abs())
    }

    /// Get the underlying value.
    pub fn as_i64(&self) -> i64 {
        self.0
    }

    /// Convert to f64.
    pub fn to_f64(&self) -> f64 {
        self.0 as f64
    }
}

impl fmt::Display for Quantity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl Default for Quantity {
    fn default() -> Self {
        Quantity::zero()
    }
}

impl From<i64> for Quantity {
    fn from(value: i64) -> Self {
        Quantity(value)
    }
}

impl From<i32> for Quantity {
    fn from(value: i32) -> Self {
        Quantity(value as i64)
    }
}

impl Add for Quantity {
    type Output = Self;
    fn add(self, rhs: Self) -> Self::Output {
        Quantity(self.0 + rhs.0)
    }
}

impl Sub for Quantity {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self::Output {
        Quantity(self.0 - rhs.0)
    }
}

impl Mul<i64> for Quantity {
    type Output = Self;
    fn mul(self, rhs: i64) -> Self::Output {
        Quantity(self.0 * rhs)
    }
}

/// Volume type (always non-negative).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Volume(pub u64);

impl Volume {
    /// Create a new volume.
    pub fn new(value: u64) -> Self {
        Volume(value)
    }

    /// Create a zero volume.
    pub fn zero() -> Self {
        Volume(0)
    }

    /// Check if this volume is zero.
    pub fn is_zero(&self) -> bool {
        self.0 == 0
    }

    /// Get the underlying value.
    pub fn as_u64(&self) -> u64 {
        self.0
    }

    /// Convert to f64.
    pub fn to_f64(&self) -> f64 {
        self.0 as f64
    }
}

impl fmt::Display for Volume {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl Default for Volume {
    fn default() -> Self {
        Volume::zero()
    }
}

impl From<u64> for Volume {
    fn from(value: u64) -> Self {
        Volume(value)
    }
}

impl Add for Volume {
    type Output = Self;
    fn add(self, rhs: Self) -> Self::Output {
        Volume(self.0 + rhs.0)
    }
}

/// Order side (buy or sell).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Side {
    /// Buy order
    Buy,
    /// Sell order
    Sell,
}

impl Side {
    /// Get the opposite side.
    pub fn opposite(&self) -> Self {
        match self {
            Side::Buy => Side::Sell,
            Side::Sell => Side::Buy,
        }
    }

    /// Get the sign for this side (+1 for buy, -1 for sell).
    pub fn sign(&self) -> i64 {
        match self {
            Side::Buy => 1,
            Side::Sell => -1,
        }
    }
}

impl fmt::Display for Side {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Side::Buy => write!(f, "buy"),
            Side::Sell => write!(f, "sell"),
        }
    }
}

/// A floating-point value that can be used as a map key.
pub type Float = OrderedFloat<f64>;

/// Create an OrderedFloat from f64.
pub fn float(value: f64) -> Float {
    OrderedFloat(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rust_decimal_macros::dec;

    #[test]
    fn test_price_operations() {
        let p1 = Price::new(dec!(100.50));
        let p2 = Price::new(dec!(50.25));

        assert_eq!((p1 + p2).0, dec!(150.75));
        assert_eq!((p1 - p2).0, dec!(50.25));
    }

    #[test]
    fn test_price_from_f64() {
        let p = Price::from_f64(100.50);
        assert!((p.to_f64() - 100.50).abs() < 0.0001);
    }

    #[test]
    fn test_quantity_operations() {
        let q1 = Quantity::new(100);
        let q2 = Quantity::new(50);

        assert_eq!((q1 + q2).0, 150);
        assert_eq!((q1 - q2).0, 50);
        assert!(q1.is_positive());
        assert!(!q1.is_negative());
    }

    #[test]
    fn test_side() {
        assert_eq!(Side::Buy.opposite(), Side::Sell);
        assert_eq!(Side::Sell.opposite(), Side::Buy);
        assert_eq!(Side::Buy.sign(), 1);
        assert_eq!(Side::Sell.sign(), -1);
    }

    #[test]
    fn test_volume() {
        let v1 = Volume::new(1000);
        let v2 = Volume::new(500);
        assert_eq!((v1 + v2).0, 1500);
    }
}
