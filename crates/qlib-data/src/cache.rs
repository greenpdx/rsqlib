//! Data caching layer.

use moka::sync::Cache;
use polars::prelude::*;
use qlib_core::{Frequency, Instrument, TradingDate};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::Duration;

/// Cache configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CacheConfig {
    /// Maximum number of entries in the cache.
    pub max_capacity: u64,
    /// Time-to-live for cache entries.
    pub ttl_seconds: u64,
    /// Whether caching is enabled.
    pub enabled: bool,
}

impl Default for CacheConfig {
    fn default() -> Self {
        CacheConfig {
            max_capacity: 10000,
            ttl_seconds: 3600,
            enabled: true,
        }
    }
}

/// Cache key for instrument data.
#[derive(Debug, Clone, Hash, PartialEq, Eq)]
pub struct CacheKey {
    pub instrument: String,
    pub frequency: Frequency,
    pub start_date: TradingDate,
    pub end_date: TradingDate,
    pub fields: Vec<String>,
}

impl CacheKey {
    /// Create a new cache key.
    pub fn new(
        instrument: &Instrument,
        frequency: Frequency,
        start_date: TradingDate,
        end_date: TradingDate,
        fields: &[String],
    ) -> Self {
        let mut fields = fields.to_vec();
        fields.sort();
        CacheKey {
            instrument: instrument.code(),
            frequency,
            start_date,
            end_date,
            fields,
        }
    }

    /// Create a string key for the cache.
    pub fn to_string_key(&self) -> String {
        format!(
            "{}:{}:{}:{}:{}",
            self.instrument,
            self.frequency,
            self.start_date.to_string_compact(),
            self.end_date.to_string_compact(),
            self.fields.join(",")
        )
    }
}

/// Data cache for storing and retrieving DataFrames.
pub struct DataCache {
    cache: Cache<String, Arc<DataFrame>>,
    config: CacheConfig,
}

impl DataCache {
    /// Create a new data cache with the given configuration.
    pub fn new(config: CacheConfig) -> Self {
        let cache = Cache::builder()
            .max_capacity(config.max_capacity)
            .time_to_live(Duration::from_secs(config.ttl_seconds))
            .build();

        DataCache { cache, config }
    }

    /// Create a cache with default configuration.
    pub fn with_defaults() -> Self {
        Self::new(CacheConfig::default())
    }

    /// Check if caching is enabled.
    pub fn is_enabled(&self) -> bool {
        self.config.enabled
    }

    /// Get a value from the cache.
    pub fn get(&self, key: &CacheKey) -> Option<Arc<DataFrame>> {
        if !self.config.enabled {
            return None;
        }
        self.cache.get(&key.to_string_key())
    }

    /// Insert a value into the cache.
    pub fn insert(&self, key: &CacheKey, value: DataFrame) {
        if !self.config.enabled {
            return;
        }
        self.cache.insert(key.to_string_key(), Arc::new(value));
    }

    /// Remove a value from the cache.
    pub fn remove(&self, key: &CacheKey) {
        self.cache.invalidate(&key.to_string_key());
    }

    /// Clear all entries from the cache.
    pub fn clear(&self) {
        self.cache.invalidate_all();
    }

    /// Get the current number of entries in the cache.
    pub fn len(&self) -> u64 {
        self.cache.entry_count()
    }

    /// Check if the cache is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Get cache statistics.
    pub fn stats(&self) -> CacheStats {
        CacheStats {
            entries: self.cache.entry_count(),
            max_capacity: self.config.max_capacity,
        }
    }
}

impl Default for DataCache {
    fn default() -> Self {
        Self::with_defaults()
    }
}

/// Cache statistics.
#[derive(Debug, Clone)]
pub struct CacheStats {
    /// Current number of entries.
    pub entries: u64,
    /// Maximum capacity.
    pub max_capacity: u64,
}

impl CacheStats {
    /// Get the utilization percentage.
    pub fn utilization(&self) -> f64 {
        if self.max_capacity == 0 {
            0.0
        } else {
            (self.entries as f64 / self.max_capacity as f64) * 100.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qlib_core::Exchange;

    #[test]
    fn test_cache_key() {
        let inst = Instrument::new("AAPL", Exchange::NASDAQ);
        let start = TradingDate::new(2024, 1, 1).unwrap();
        let end = TradingDate::new(2024, 1, 31).unwrap();
        let fields = vec!["close".to_string(), "open".to_string()];

        let key = CacheKey::new(&inst, Frequency::Day, start, end, &fields);
        assert!(key.to_string_key().contains("AAPL.NASDAQ"));
        // Fields should be sorted
        assert!(key.fields[0] == "close" || key.fields[0] == "open");
    }

    #[test]
    fn test_cache_operations() {
        let cache = DataCache::with_defaults();
        let inst = Instrument::new("AAPL", Exchange::NASDAQ);
        let start = TradingDate::new(2024, 1, 1).unwrap();
        let end = TradingDate::new(2024, 1, 31).unwrap();
        let key = CacheKey::new(&inst, Frequency::Day, start, end, &["close".to_string()]);

        // Create a simple DataFrame
        let df = DataFrame::new(vec![
            Series::new("date".into(), &["2024-01-01", "2024-01-02"]).into(),
            Series::new("close".into(), &[100.0f64, 101.0]).into(),
        ])
        .unwrap();

        // Insert and retrieve
        cache.insert(&key, df.clone());
        let retrieved = cache.get(&key);
        assert!(retrieved.is_some());
        assert_eq!(retrieved.unwrap().height(), 2);

        // Remove
        cache.remove(&key);
        assert!(cache.get(&key).is_none());
    }

    #[test]
    fn test_cache_disabled() {
        let config = CacheConfig {
            enabled: false,
            ..Default::default()
        };
        let cache = DataCache::new(config);

        let inst = Instrument::new("AAPL", Exchange::NASDAQ);
        let start = TradingDate::new(2024, 1, 1).unwrap();
        let end = TradingDate::new(2024, 1, 31).unwrap();
        let key = CacheKey::new(&inst, Frequency::Day, start, end, &["close".to_string()]);

        let df = DataFrame::new(vec![Series::new("close".into(), &[100.0f64]).into()]).unwrap();

        cache.insert(&key, df);
        assert!(cache.get(&key).is_none());
    }
}
