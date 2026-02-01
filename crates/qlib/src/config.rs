//! Configuration handling for qlib.

use qlib_core::{Error, Result, TradingDate};
use qlib_data::StorageConfig;
use qlib_model::{DatasetConfig, SplitConfig};
use qlib_strategy::StrategyConfig;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Root configuration for qlib.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct QlibConfig {
    /// Storage configuration.
    #[serde(default)]
    pub storage: StorageConfig,
    /// Dataset configuration.
    #[serde(default)]
    pub dataset: Option<DatasetConfig>,
    /// Strategy configuration.
    #[serde(default)]
    pub strategy: Option<StrategyConfig>,
    /// Backtest time range.
    #[serde(default)]
    pub backtest: Option<BacktestTimeConfig>,
}

/// Backtest time configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BacktestTimeConfig {
    /// Training start date.
    pub train_start: String,
    /// Training end date.
    pub train_end: String,
    /// Validation start date.
    pub valid_start: String,
    /// Validation end date.
    pub valid_end: String,
    /// Test start date (optional).
    pub test_start: Option<String>,
    /// Test end date (optional).
    pub test_end: Option<String>,
}

impl BacktestTimeConfig {
    /// Convert to SplitConfig.
    pub fn to_split_config(&self) -> Result<SplitConfig> {
        let train_start: TradingDate = self.train_start.parse()?;
        let train_end: TradingDate = self.train_end.parse()?;
        let valid_start: TradingDate = self.valid_start.parse()?;
        let valid_end: TradingDate = self.valid_end.parse()?;

        let mut config = SplitConfig::new(train_start, train_end, valid_start, valid_end);

        if let (Some(start), Some(end)) = (&self.test_start, &self.test_end) {
            let test_start: TradingDate = start.parse()?;
            let test_end: TradingDate = end.parse()?;
            config = config.with_test(test_start, test_end);
        }

        Ok(config)
    }
}

impl QlibConfig {
    /// Load configuration from a YAML file.
    pub fn from_yaml<P: AsRef<Path>>(path: P) -> Result<Self> {
        let content = std::fs::read_to_string(path.as_ref())?;
        serde_yaml::from_str(&content)
            .map_err(|e| Error::Config(format!("Failed to parse YAML: {e}")))
    }

    /// Load configuration from a TOML file.
    pub fn from_toml<P: AsRef<Path>>(path: P) -> Result<Self> {
        let content = std::fs::read_to_string(path.as_ref())?;
        toml::from_str(&content).map_err(|e| Error::Config(format!("Failed to parse TOML: {e}")))
    }

    /// Load configuration from a file (auto-detect format).
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref();
        let ext = path.extension().and_then(|s| s.to_str());

        match ext {
            Some("yaml") | Some("yml") => Self::from_yaml(path),
            Some("toml") => Self::from_toml(path),
            _ => Err(Error::Config(format!("Unknown config format: {:?}", path))),
        }
    }

    /// Save configuration to a YAML file.
    pub fn save_yaml<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        let content = serde_yaml::to_string(self)
            .map_err(|e| Error::Config(format!("Failed to serialize YAML: {e}")))?;
        std::fs::write(path, content)?;
        Ok(())
    }

    /// Save configuration to a TOML file.
    pub fn save_toml<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        let content = toml::to_string_pretty(self)
            .map_err(|e| Error::Config(format!("Failed to serialize TOML: {e}")))?;
        std::fs::write(path, content)?;
        Ok(())
    }
}

/// Create a sample configuration file.
pub fn create_sample_config() -> QlibConfig {
    QlibConfig {
        storage: StorageConfig::default(),
        dataset: Some(DatasetConfig {
            features: vec![
                "close".to_string(),
                "open".to_string(),
                "high".to_string(),
                "low".to_string(),
                "volume".to_string(),
            ],
            label: "return_5d".to_string(),
            date_col: "date".to_string(),
            instrument_col: "instrument".to_string(),
        }),
        strategy: Some(StrategyConfig {
            name: "topk_50".to_string(),
            max_holdings: 50,
            min_holding_period: 1,
            max_position_size: 0.1,
            transaction_cost: 0.001,
            allow_short: false,
        }),
        backtest: Some(BacktestTimeConfig {
            train_start: "2020-01-01".to_string(),
            train_end: "2022-12-31".to_string(),
            valid_start: "2023-01-01".to_string(),
            valid_end: "2023-06-30".to_string(),
            test_start: Some("2023-07-01".to_string()),
            test_end: Some("2023-12-31".to_string()),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn test_config_yaml_roundtrip() {
        let tmp_dir = TempDir::new().unwrap();
        let path = tmp_dir.path().join("config.yaml");

        let config = create_sample_config();
        config.save_yaml(&path).unwrap();

        let loaded = QlibConfig::from_yaml(&path).unwrap();
        assert_eq!(loaded.strategy.unwrap().name, "topk_50");
    }

    #[test]
    fn test_config_toml_roundtrip() {
        let tmp_dir = TempDir::new().unwrap();
        let path = tmp_dir.path().join("config.toml");

        let config = create_sample_config();
        config.save_toml(&path).unwrap();

        let loaded = QlibConfig::from_toml(&path).unwrap();
        assert!(loaded.dataset.is_some());
    }

    #[test]
    fn test_backtest_time_config() {
        let config = BacktestTimeConfig {
            train_start: "2020-01-01".to_string(),
            train_end: "2022-12-31".to_string(),
            valid_start: "2023-01-01".to_string(),
            valid_end: "2023-06-30".to_string(),
            test_start: Some("2023-07-01".to_string()),
            test_end: Some("2023-12-31".to_string()),
        };

        let split = config.to_split_config().unwrap();
        assert_eq!(split.train_start.year(), 2020);
        assert!(split.test_start.is_some());
    }
}
