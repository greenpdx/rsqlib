//! Feature provider for accessing market data.

use polars::prelude::*;
use qlib_core::{Error, Frequency, Instrument, Result, TradingDate};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

use crate::cache::{CacheConfig, CacheKey, DataCache};
use crate::storage::{Storage, StorageFormat};

/// Standard OHLCV data fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DataField {
    /// Opening price
    Open,
    /// Highest price
    High,
    /// Lowest price
    Low,
    /// Closing price
    Close,
    /// Trading volume
    Volume,
    /// Volume-weighted average price
    Vwap,
    /// Adjusted close (for splits/dividends)
    AdjClose,
    /// Turnover (value traded)
    Turnover,
    /// Factor for adjustment
    Factor,
}

impl DataField {
    /// Get the field name as a string.
    pub fn as_str(&self) -> &'static str {
        match self {
            DataField::Open => "open",
            DataField::High => "high",
            DataField::Low => "low",
            DataField::Close => "close",
            DataField::Volume => "volume",
            DataField::Vwap => "vwap",
            DataField::AdjClose => "adj_close",
            DataField::Turnover => "turnover",
            DataField::Factor => "factor",
        }
    }

    /// Get all standard OHLCV fields.
    pub fn ohlcv() -> Vec<DataField> {
        vec![
            DataField::Open,
            DataField::High,
            DataField::Low,
            DataField::Close,
            DataField::Volume,
        ]
    }
}

impl std::fmt::Display for DataField {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.as_str())
    }
}

impl std::str::FromStr for DataField {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.to_lowercase().as_str() {
            "open" | "$open" => Ok(DataField::Open),
            "high" | "$high" => Ok(DataField::High),
            "low" | "$low" => Ok(DataField::Low),
            "close" | "$close" => Ok(DataField::Close),
            "volume" | "$volume" | "vol" => Ok(DataField::Volume),
            "vwap" | "$vwap" => Ok(DataField::Vwap),
            "adj_close" | "adjclose" => Ok(DataField::AdjClose),
            "turnover" | "$turnover" => Ok(DataField::Turnover),
            "factor" | "$factor" => Ok(DataField::Factor),
            _ => Err(Error::InvalidParameter(format!("Unknown field: {s}"))),
        }
    }
}

/// Feature provider configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeatureConfig {
    /// Storage format to use.
    pub storage_format: StorageFormat,
    /// Cache configuration.
    pub cache: CacheConfig,
    /// Default data fields to load.
    pub default_fields: Vec<String>,
}

impl Default for FeatureConfig {
    fn default() -> Self {
        FeatureConfig {
            storage_format: StorageFormat::Csv,
            cache: CacheConfig::default(),
            default_fields: vec![
                "open".to_string(),
                "high".to_string(),
                "low".to_string(),
                "close".to_string(),
                "volume".to_string(),
            ],
        }
    }
}

/// Feature provider for accessing market data.
///
/// The feature provider is the main interface for accessing market data.
/// It handles caching, storage backend selection, and data normalization.
pub struct FeatureProvider {
    storage: Arc<Storage>,
    cache: DataCache,
    config: FeatureConfig,
}

impl FeatureProvider {
    /// Create a new feature provider.
    pub fn new(storage: Storage, config: FeatureConfig) -> Self {
        let cache = DataCache::new(config.cache.clone());
        FeatureProvider {
            storage: Arc::new(storage),
            cache,
            config,
        }
    }

    /// Create a feature provider with default configuration.
    pub fn with_storage(storage: Storage) -> Self {
        Self::new(storage, FeatureConfig::default())
    }

    /// Get data for a single instrument.
    pub fn get_data(
        &self,
        instrument: &Instrument,
        frequency: Frequency,
        start_date: TradingDate,
        end_date: TradingDate,
        fields: Option<&[String]>,
    ) -> Result<DataFrame> {
        let fields = fields.unwrap_or(&self.config.default_fields);
        let fields_vec: Vec<String> = fields.to_vec();

        // Check cache first
        let cache_key = CacheKey::new(instrument, frequency, start_date, end_date, &fields_vec);
        if let Some(cached) = self.cache.get(&cache_key) {
            return Ok((*cached).clone());
        }

        // Load from storage
        let df = self.storage.read(
            instrument,
            frequency,
            start_date,
            end_date,
            &fields_vec,
            Some(self.config.storage_format),
        )?;

        // Cache the result
        self.cache.insert(&cache_key, df.clone());

        Ok(df)
    }

    /// Get data for multiple instruments.
    pub fn get_data_multi(
        &self,
        instruments: &[Instrument],
        frequency: Frequency,
        start_date: TradingDate,
        end_date: TradingDate,
        fields: Option<&[String]>,
    ) -> Result<Vec<(Instrument, DataFrame)>> {
        let mut results = Vec::with_capacity(instruments.len());

        for instrument in instruments {
            match self.get_data(instrument, frequency, start_date, end_date, fields) {
                Ok(df) => results.push((instrument.clone(), df)),
                Err(Error::DataNotFound(_)) => continue,
                Err(e) => return Err(e),
            }
        }

        Ok(results)
    }

    /// Get a single field as a Series for an instrument.
    pub fn get_field(
        &self,
        instrument: &Instrument,
        frequency: Frequency,
        start_date: TradingDate,
        end_date: TradingDate,
        field: &str,
    ) -> Result<Series> {
        let df = self.get_data(
            instrument,
            frequency,
            start_date,
            end_date,
            Some(&[field.to_string()]),
        )?;

        df.column(field)
            .map_err(|e| Error::DataNotFound(format!("Field {field} not found: {e}")))
            .and_then(|c| {
                c.as_series()
                    .cloned()
                    .ok_or_else(|| Error::DataNotFound(format!("Field {field} is not a Series")))
            })
    }

    /// Get closing prices for an instrument.
    pub fn get_close(
        &self,
        instrument: &Instrument,
        frequency: Frequency,
        start_date: TradingDate,
        end_date: TradingDate,
    ) -> Result<Series> {
        self.get_field(instrument, frequency, start_date, end_date, "close")
    }

    /// Get returns (percentage change) for an instrument.
    pub fn get_returns(
        &self,
        instrument: &Instrument,
        frequency: Frequency,
        start_date: TradingDate,
        end_date: TradingDate,
    ) -> Result<Series> {
        let close = self.get_close(instrument, frequency, start_date, end_date)?;

        let close_f64 = close
            .f64()
            .map_err(|e| Error::DataProvider(format!("Close not f64: {e}")))?;

        // Calculate returns: (close[t] - close[t-1]) / close[t-1]
        let shifted = close_f64.shift(1);
        let returns: Float64Chunked = close_f64
            .into_iter()
            .zip(&shifted)
            .map(|(curr, prev)| match (curr, prev) {
                (Some(c), Some(p)) if p != 0.0 => Some((c - p) / p),
                _ => None,
            })
            .collect();

        Ok(returns.into_series())
    }

    /// Clear the cache.
    pub fn clear_cache(&self) {
        self.cache.clear();
    }

    /// Get cache statistics.
    pub fn cache_stats(&self) -> crate::cache::CacheStats {
        self.cache.stats()
    }
}

/// Builder for creating feature providers.
pub struct FeatureProviderBuilder {
    storage: Option<Storage>,
    config: FeatureConfig,
}

impl FeatureProviderBuilder {
    /// Create a new builder.
    pub fn new() -> Self {
        FeatureProviderBuilder {
            storage: None,
            config: FeatureConfig::default(),
        }
    }

    /// Set the storage backend.
    pub fn storage(mut self, storage: Storage) -> Self {
        self.storage = Some(storage);
        self
    }

    /// Set the storage format.
    pub fn storage_format(mut self, format: StorageFormat) -> Self {
        self.config.storage_format = format;
        self
    }

    /// Set the cache configuration.
    pub fn cache_config(mut self, config: CacheConfig) -> Self {
        self.config.cache = config;
        self
    }

    /// Disable caching.
    pub fn no_cache(mut self) -> Self {
        self.config.cache.enabled = false;
        self
    }

    /// Set default fields.
    pub fn default_fields(mut self, fields: Vec<String>) -> Self {
        self.config.default_fields = fields;
        self
    }

    /// Build the feature provider.
    pub fn build(self) -> Result<FeatureProvider> {
        let storage = self
            .storage
            .ok_or_else(|| Error::Config("Storage not configured".to_string()))?;

        Ok(FeatureProvider::new(storage, self.config))
    }
}

impl Default for FeatureProviderBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::{CsvStorage, StorageBackend};
    use qlib_core::Exchange;
    use tempfile::TempDir;

    fn create_test_provider() -> (FeatureProvider, TempDir, Instrument) {
        let tmp_dir = TempDir::new().unwrap();
        let storage = Storage::csv_only(tmp_dir.path());

        // Create test data
        let csv_storage = CsvStorage::new(tmp_dir.path());
        let inst = Instrument::new("AAPL", Exchange::NASDAQ);

        let df = DataFrame::new(vec![
            Series::new("date".into(), &["2024-01-02", "2024-01-03", "2024-01-04"]).into(),
            Series::new("open".into(), &[100.0f64, 101.0, 102.0]).into(),
            Series::new("close".into(), &[104.0f64, 105.0, 106.0]).into(),
            Series::new("volume".into(), &[1000000u64, 1100000, 1200000]).into(),
        ])
        .unwrap();

        csv_storage.write(&inst, Frequency::Day, &df).unwrap();

        let provider = FeatureProvider::with_storage(storage);
        (provider, tmp_dir, inst)
    }

    #[test]
    fn test_get_data() {
        let (provider, _tmp_dir, inst) = create_test_provider();

        let start = TradingDate::new(2024, 1, 1).unwrap();
        let end = TradingDate::new(2024, 1, 31).unwrap();

        let df = provider
            .get_data(&inst, Frequency::Day, start, end, None)
            .unwrap();

        assert_eq!(df.height(), 3);
    }

    #[test]
    fn test_get_field() {
        let (provider, _tmp_dir, inst) = create_test_provider();

        let start = TradingDate::new(2024, 1, 1).unwrap();
        let end = TradingDate::new(2024, 1, 31).unwrap();

        let close = provider
            .get_close(&inst, Frequency::Day, start, end)
            .unwrap();

        assert_eq!(close.len(), 3);
    }

    #[test]
    fn test_cache() {
        let (provider, _tmp_dir, inst) = create_test_provider();

        let start = TradingDate::new(2024, 1, 1).unwrap();
        let end = TradingDate::new(2024, 1, 31).unwrap();

        // First call loads from storage
        let df1 = provider
            .get_data(&inst, Frequency::Day, start, end, None)
            .unwrap();

        // Second call should use cache and return same data
        let df2 = provider
            .get_data(&inst, Frequency::Day, start, end, None)
            .unwrap();

        // Verify both calls return the same data
        assert_eq!(df1.height(), df2.height());
        assert_eq!(df1.width(), df2.width());
    }

    #[test]
    fn test_data_field_parsing() {
        assert_eq!("close".parse::<DataField>().unwrap(), DataField::Close);
        assert_eq!("$close".parse::<DataField>().unwrap(), DataField::Close);
        assert_eq!("volume".parse::<DataField>().unwrap(), DataField::Volume);
        assert!("invalid".parse::<DataField>().is_err());
    }
}
