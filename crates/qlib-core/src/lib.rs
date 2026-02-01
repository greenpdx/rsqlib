//! Core types, traits, and error definitions for qlib.
//!
//! This crate provides the fundamental building blocks used across all qlib components:
//! - `Instrument`: Stock/asset identifiers with exchange information
//! - `Frequency`: Data frequency (daily, minute, etc.)
//! - `DateTime`: Trading date/time handling
//! - Error types and Result aliases

mod datetime;
mod error;
mod frequency;
mod instrument;
mod types;

pub use datetime::{TradingDate, TradingDateTime, TradingTime};
pub use error::{Error, Result};
pub use frequency::Frequency;
pub use instrument::{Exchange, Instrument, InstrumentType};
pub use types::{float, Float, Price, Quantity, Side, Volume};
