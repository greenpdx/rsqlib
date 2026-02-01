//! Dataset abstraction for ML training and inference.

use ndarray::{Array1, Array2};
use polars::prelude::*;
use qlib_core::{Error, Frequency, Instrument, Result, TradingDate};
use qlib_data::FeatureProvider;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Dataset configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatasetConfig {
    /// Feature columns.
    pub features: Vec<String>,
    /// Label column (target variable).
    pub label: String,
    /// Date column name.
    #[serde(default = "default_date_col")]
    pub date_col: String,
    /// Instrument column name.
    #[serde(default = "default_instrument_col")]
    pub instrument_col: String,
}

fn default_date_col() -> String {
    "date".to_string()
}

fn default_instrument_col() -> String {
    "instrument".to_string()
}

impl Default for DatasetConfig {
    fn default() -> Self {
        DatasetConfig {
            features: vec!["close".to_string()],
            label: "return".to_string(),
            date_col: default_date_col(),
            instrument_col: default_instrument_col(),
        }
    }
}

/// Train/validation/test split configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SplitConfig {
    /// Training start date.
    pub train_start: TradingDate,
    /// Training end date.
    pub train_end: TradingDate,
    /// Validation start date.
    pub valid_start: TradingDate,
    /// Validation end date.
    pub valid_end: TradingDate,
    /// Test start date (optional).
    pub test_start: Option<TradingDate>,
    /// Test end date (optional).
    pub test_end: Option<TradingDate>,
}

impl SplitConfig {
    /// Create a split configuration.
    pub fn new(
        train_start: TradingDate,
        train_end: TradingDate,
        valid_start: TradingDate,
        valid_end: TradingDate,
    ) -> Self {
        SplitConfig {
            train_start,
            train_end,
            valid_start,
            valid_end,
            test_start: None,
            test_end: None,
        }
    }

    /// Add test period.
    pub fn with_test(mut self, test_start: TradingDate, test_end: TradingDate) -> Self {
        self.test_start = Some(test_start);
        self.test_end = Some(test_end);
        self
    }
}

/// A dataset for ML training and inference.
#[derive(Debug, Clone)]
pub struct Dataset {
    /// Feature matrix (N x F).
    pub features: Array2<f64>,
    /// Labels (N x 1).
    pub labels: Array1<f64>,
    /// Dates for each sample.
    pub dates: Vec<TradingDate>,
    /// Instruments for each sample.
    pub instruments: Vec<Instrument>,
    /// Feature names.
    pub feature_names: Vec<String>,
    /// Label name.
    pub label_name: String,
}

impl Dataset {
    /// Create an empty dataset.
    pub fn empty(feature_names: Vec<String>, label_name: String) -> Self {
        let n_features = feature_names.len();
        Dataset {
            features: Array2::zeros((0, n_features)),
            labels: Array1::zeros(0),
            dates: Vec::new(),
            instruments: Vec::new(),
            feature_names,
            label_name,
        }
    }

    /// Get the number of samples.
    pub fn len(&self) -> usize {
        self.features.nrows()
    }

    /// Check if the dataset is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Get the number of features.
    pub fn n_features(&self) -> usize {
        self.features.ncols()
    }

    /// Get features as a view.
    pub fn x(&self) -> ndarray::ArrayView2<'_, f64> {
        self.features.view()
    }

    /// Get labels as a view.
    pub fn y(&self) -> ndarray::ArrayView1<'_, f64> {
        self.labels.view()
    }

    /// Filter dataset by date range.
    pub fn filter_dates(&self, start: TradingDate, end: TradingDate) -> Self {
        let mask: Vec<bool> = self.dates.iter().map(|&d| d >= start && d <= end).collect();

        self.filter_mask(&mask)
    }

    /// Filter dataset by a boolean mask.
    pub fn filter_mask(&self, mask: &[bool]) -> Self {
        let indices: Vec<usize> = mask
            .iter()
            .enumerate()
            .filter(|&(_, m)| *m)
            .map(|(i, _)| i)
            .collect();

        let n = indices.len();
        let n_features = self.n_features();

        let mut new_features = Array2::zeros((n, n_features));
        let mut new_labels = Array1::zeros(n);
        let mut new_dates = Vec::with_capacity(n);
        let mut new_instruments = Vec::with_capacity(n);

        for (new_idx, &old_idx) in indices.iter().enumerate() {
            new_features
                .row_mut(new_idx)
                .assign(&self.features.row(old_idx));
            new_labels[new_idx] = self.labels[old_idx];
            new_dates.push(self.dates[old_idx]);
            new_instruments.push(self.instruments[old_idx].clone());
        }

        Dataset {
            features: new_features,
            labels: new_labels,
            dates: new_dates,
            instruments: new_instruments,
            feature_names: self.feature_names.clone(),
            label_name: self.label_name.clone(),
        }
    }

    /// Drop rows with NaN values.
    pub fn dropna(&self) -> Self {
        let mask: Vec<bool> = (0..self.len())
            .map(|i| !self.labels[i].is_nan() && self.features.row(i).iter().all(|&v| !v.is_nan()))
            .collect();

        self.filter_mask(&mask)
    }

    /// Get unique dates.
    pub fn unique_dates(&self) -> Vec<TradingDate> {
        let mut dates: Vec<TradingDate> = self.dates.clone();
        dates.sort();
        dates.dedup();
        dates
    }

    /// Get unique instruments.
    pub fn unique_instruments(&self) -> Vec<Instrument> {
        let mut instruments: Vec<Instrument> = self.instruments.clone();
        instruments.sort();
        instruments.dedup();
        instruments
    }

    /// Convert to Polars DataFrame.
    pub fn to_dataframe(&self) -> Result<DataFrame> {
        let mut columns: Vec<Column> = Vec::new();

        // Add date column
        let date_strs: Vec<String> = self.dates.iter().map(|d| d.to_string()).collect();
        columns.push(Series::new("date".into(), &date_strs).into());

        // Add instrument column
        let inst_strs: Vec<String> = self.instruments.iter().map(|i| i.code()).collect();
        columns.push(Series::new("instrument".into(), &inst_strs).into());

        // Add feature columns
        for (i, name) in self.feature_names.iter().enumerate() {
            let values: Vec<f64> = self.features.column(i).iter().copied().collect();
            columns.push(Series::new(name.as_str().into(), &values).into());
        }

        // Add label column
        let label_values: Vec<f64> = self.labels.iter().copied().collect();
        columns.push(Series::new(self.label_name.as_str().into(), &label_values).into());

        DataFrame::new(columns)
            .map_err(|e| Error::Model(format!("Failed to create DataFrame: {e}")))
    }

    /// Create from Polars DataFrame.
    pub fn from_dataframe(
        df: &DataFrame,
        feature_names: &[String],
        label_name: &str,
        date_col: &str,
        instrument_col: &str,
    ) -> Result<Self> {
        let n = df.height();
        let n_features = feature_names.len();

        // Extract dates
        let dates: Vec<TradingDate> = df
            .column(date_col)
            .map_err(|e| Error::Model(format!("Date column error: {e}")))?
            .str()
            .map_err(|e| Error::Model(format!("Date not string: {e}")))?
            .into_iter()
            .map(|opt| {
                opt.ok_or_else(|| Error::Model("Null date".to_string()))
                    .and_then(|s| s.parse())
            })
            .collect::<Result<Vec<_>>>()?;

        // Extract instruments
        let instruments: Vec<Instrument> = df
            .column(instrument_col)
            .map_err(|e| Error::Model(format!("Instrument column error: {e}")))?
            .str()
            .map_err(|e| Error::Model(format!("Instrument not string: {e}")))?
            .into_iter()
            .map(|opt| {
                opt.ok_or_else(|| Error::Model("Null instrument".to_string()))
                    .and_then(|s| s.parse())
            })
            .collect::<Result<Vec<_>>>()?;

        // Extract features
        let mut features = Array2::zeros((n, n_features));
        for (i, name) in feature_names.iter().enumerate() {
            let col_series = df
                .column(name)
                .map_err(|e| Error::Model(format!("Feature column {name} error: {e}")))?
                .cast(&DataType::Float64)
                .map_err(|e| Error::Model(format!("Feature cast error: {e}")))?;
            let col = col_series
                .f64()
                .map_err(|e| Error::Model(format!("Feature not f64: {e}")))?;

            for (j, opt) in col.into_iter().enumerate() {
                features[[j, i]] = opt.unwrap_or(f64::NAN);
            }
        }

        // Extract labels
        let label_series = df
            .column(label_name)
            .map_err(|e| Error::Model(format!("Label column error: {e}")))?
            .cast(&DataType::Float64)
            .map_err(|e| Error::Model(format!("Label cast error: {e}")))?;
        let label_col = label_series
            .f64()
            .map_err(|e| Error::Model(format!("Label not f64: {e}")))?;

        let labels: Array1<f64> = label_col
            .into_iter()
            .map(|opt| opt.unwrap_or(f64::NAN))
            .collect();

        Ok(Dataset {
            features,
            labels,
            dates,
            instruments,
            feature_names: feature_names.to_vec(),
            label_name: label_name.to_string(),
        })
    }

    /// Split the dataset according to configuration.
    pub fn split(&self, config: &SplitConfig) -> (Dataset, Dataset, Option<Dataset>) {
        let train = self.filter_dates(config.train_start, config.train_end);
        let valid = self.filter_dates(config.valid_start, config.valid_end);

        let test = config
            .test_start
            .and_then(|start| config.test_end.map(|end| self.filter_dates(start, end)));

        (train, valid, test)
    }
}

/// Builder for creating datasets.
pub struct DatasetBuilder {
    config: DatasetConfig,
    feature_provider: Option<Arc<FeatureProvider>>,
    instruments: Vec<Instrument>,
    frequency: Frequency,
    start_date: Option<TradingDate>,
    end_date: Option<TradingDate>,
}

impl DatasetBuilder {
    /// Create a new dataset builder.
    pub fn new() -> Self {
        DatasetBuilder {
            config: DatasetConfig::default(),
            feature_provider: None,
            instruments: Vec::new(),
            frequency: Frequency::Day,
            start_date: None,
            end_date: None,
        }
    }

    /// Set the configuration.
    pub fn config(mut self, config: DatasetConfig) -> Self {
        self.config = config;
        self
    }

    /// Set feature names.
    pub fn features(mut self, features: Vec<String>) -> Self {
        self.config.features = features;
        self
    }

    /// Set the label name.
    pub fn label(mut self, label: impl Into<String>) -> Self {
        self.config.label = label.into();
        self
    }

    /// Set the feature provider.
    pub fn feature_provider(mut self, provider: Arc<FeatureProvider>) -> Self {
        self.feature_provider = Some(provider);
        self
    }

    /// Set the instruments.
    pub fn instruments(mut self, instruments: Vec<Instrument>) -> Self {
        self.instruments = instruments;
        self
    }

    /// Set the frequency.
    pub fn frequency(mut self, frequency: Frequency) -> Self {
        self.frequency = frequency;
        self
    }

    /// Set the date range.
    pub fn date_range(mut self, start: TradingDate, end: TradingDate) -> Self {
        self.start_date = Some(start);
        self.end_date = Some(end);
        self
    }

    /// Build the dataset by loading data from the feature provider.
    pub fn build(self) -> Result<Dataset> {
        let _provider = self
            .feature_provider
            .ok_or_else(|| Error::Model("Feature provider not set".to_string()))?;

        let _start = self
            .start_date
            .ok_or_else(|| Error::Model("Start date not set".to_string()))?;

        let _end = self
            .end_date
            .ok_or_else(|| Error::Model("End date not set".to_string()))?;

        if self.instruments.is_empty() {
            return Err(Error::Model("No instruments specified".to_string()));
        }

        // Create empty dataset - actual loading would happen here
        // For now, return empty dataset as placeholder
        Ok(Dataset::empty(self.config.features, self.config.label))
    }

    /// Build dataset from an existing DataFrame.
    pub fn build_from_dataframe(self, df: &DataFrame) -> Result<Dataset> {
        Dataset::from_dataframe(
            df,
            &self.config.features,
            &self.config.label,
            &self.config.date_col,
            &self.config.instrument_col,
        )
    }
}

impl Default for DatasetBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qlib_core::Exchange;

    fn create_test_dataset() -> Dataset {
        let features = Array2::from_shape_vec(
            (5, 2),
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
        )
        .unwrap();

        let labels = Array1::from_vec(vec![0.1, 0.2, 0.3, 0.4, 0.5]);

        let dates = vec![
            TradingDate::new(2024, 1, 2).unwrap(),
            TradingDate::new(2024, 1, 3).unwrap(),
            TradingDate::new(2024, 1, 4).unwrap(),
            TradingDate::new(2024, 1, 5).unwrap(),
            TradingDate::new(2024, 1, 8).unwrap(),
        ];

        let instruments = vec![
            Instrument::new("AAPL", Exchange::NASDAQ),
            Instrument::new("AAPL", Exchange::NASDAQ),
            Instrument::new("AAPL", Exchange::NASDAQ),
            Instrument::new("AAPL", Exchange::NASDAQ),
            Instrument::new("AAPL", Exchange::NASDAQ),
        ];

        Dataset {
            features,
            labels,
            dates,
            instruments,
            feature_names: vec!["feature1".to_string(), "feature2".to_string()],
            label_name: "return".to_string(),
        }
    }

    #[test]
    fn test_dataset_properties() {
        let ds = create_test_dataset();
        assert_eq!(ds.len(), 5);
        assert_eq!(ds.n_features(), 2);
        assert!(!ds.is_empty());
    }

    #[test]
    fn test_filter_dates() {
        let ds = create_test_dataset();
        let filtered = ds.filter_dates(
            TradingDate::new(2024, 1, 3).unwrap(),
            TradingDate::new(2024, 1, 5).unwrap(),
        );
        assert_eq!(filtered.len(), 3);
    }

    #[test]
    fn test_dropna() {
        let mut ds = create_test_dataset();
        ds.labels[2] = f64::NAN;
        ds.features[[3, 0]] = f64::NAN;

        let clean = ds.dropna();
        assert_eq!(clean.len(), 3); // 2 rows with NaN removed
    }

    #[test]
    fn test_to_dataframe() {
        let ds = create_test_dataset();
        let df = ds.to_dataframe().unwrap();

        assert_eq!(df.height(), 5);
        let col_names: Vec<&str> = df.get_column_names().iter().map(|s| s.as_str()).collect();
        assert!(col_names.contains(&"date"));
        assert!(col_names.contains(&"instrument"));
        assert!(col_names.contains(&"feature1"));
        assert!(col_names.contains(&"return"));
    }

    #[test]
    fn test_split() {
        let ds = create_test_dataset();
        let config = SplitConfig::new(
            TradingDate::new(2024, 1, 2).unwrap(),
            TradingDate::new(2024, 1, 3).unwrap(),
            TradingDate::new(2024, 1, 4).unwrap(),
            TradingDate::new(2024, 1, 5).unwrap(),
        )
        .with_test(
            TradingDate::new(2024, 1, 8).unwrap(),
            TradingDate::new(2024, 1, 8).unwrap(),
        );

        let (train, valid, test) = ds.split(&config);
        assert_eq!(train.len(), 2);
        assert_eq!(valid.len(), 2);
        assert_eq!(test.unwrap().len(), 1);
    }
}
