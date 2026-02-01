//! Data layer for qlib.
//!
//! This crate provides:
//! - Storage backends (CSV, Parquet, Qlib binary format)
//! - Trading calendars with market hours
//! - Instrument providers with filtering
//! - Feature providers for accessing market data
//! - Caching layer for performance

mod cache;
mod calendar;
mod feature;
mod instrument_provider;
mod storage;

pub use cache::{CacheConfig, DataCache};
pub use calendar::{
    generate_minute_timestamps, Calendar, CalendarProvider, MarketHours, SimpleCalendarProvider,
};
pub use feature::{DataField, FeatureConfig, FeatureProvider, FeatureProviderBuilder};
pub use instrument_provider::{InstrumentFilter, InstrumentProvider, SimpleInstrumentProvider};
pub use storage::{
    CsvStorage, ParquetStorage, QlibBinaryStorage, Storage, StorageBackend, StorageConfig,
};
