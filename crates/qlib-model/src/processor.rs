//! Data processors for normalization and feature engineering.

use ndarray::{Array1, Array2};
use qlib_core::{Error, Result};
use serde::{Deserialize, Serialize};

use crate::Dataset;

/// Trait for data processors.
pub trait Processor: Send + Sync {
    /// Fit the processor on training data.
    fn fit(&mut self, data: &Array2<f64>) -> Result<()>;

    /// Transform data using the fitted processor.
    fn transform(&self, data: &Array2<f64>) -> Result<Array2<f64>>;

    /// Fit and transform in one step.
    fn fit_transform(&mut self, data: &Array2<f64>) -> Result<Array2<f64>> {
        self.fit(data)?;
        self.transform(data)
    }

    /// Get the processor name.
    fn name(&self) -> &str;

    /// Check if the processor is fitted.
    fn is_fitted(&self) -> bool;
}

/// Drop rows with NaN values.
#[derive(Debug, Clone, Default)]
pub struct DropnaProcessor {
    fitted: bool,
}

impl DropnaProcessor {
    /// Create a new DropNA processor.
    pub fn new() -> Self {
        DropnaProcessor { fitted: false }
    }
}

impl Processor for DropnaProcessor {
    fn fit(&mut self, _data: &Array2<f64>) -> Result<()> {
        self.fitted = true;
        Ok(())
    }

    fn transform(&self, data: &Array2<f64>) -> Result<Array2<f64>> {
        // Filter rows that have no NaN values
        let mask: Vec<bool> = data
            .rows()
            .into_iter()
            .map(|row| row.iter().all(|&v| !v.is_nan()))
            .collect();

        let valid_rows: Vec<usize> = mask
            .iter()
            .enumerate()
            .filter(|&(_, m)| *m)
            .map(|(i, _)| i)
            .collect();

        if valid_rows.is_empty() {
            return Err(Error::Model("All rows contain NaN".to_string()));
        }

        let n_cols = data.ncols();
        let mut result = Array2::zeros((valid_rows.len(), n_cols));

        for (new_idx, &old_idx) in valid_rows.iter().enumerate() {
            result.row_mut(new_idx).assign(&data.row(old_idx));
        }

        Ok(result)
    }

    fn name(&self) -> &str {
        "DropNA"
    }

    fn is_fitted(&self) -> bool {
        self.fitted
    }
}

/// Fill NaN values with a constant or computed value.
#[derive(Debug, Clone)]
pub struct FillnaProcessor {
    method: FillMethod,
    fitted: bool,
    fill_values: Option<Array1<f64>>,
}

/// Method for filling NaN values.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum FillMethod {
    /// Fill with a constant value.
    Constant(f64),
    /// Fill with column mean.
    Mean,
    /// Fill with column median.
    Median,
    /// Forward fill (use previous value).
    Forward,
    /// Backward fill (use next value).
    Backward,
}

impl FillnaProcessor {
    /// Create a new FillNA processor.
    pub fn new(method: FillMethod) -> Self {
        FillnaProcessor {
            method,
            fitted: false,
            fill_values: None,
        }
    }

    /// Create a processor that fills with zeros.
    pub fn zeros() -> Self {
        Self::new(FillMethod::Constant(0.0))
    }

    /// Create a processor that fills with column means.
    pub fn mean() -> Self {
        Self::new(FillMethod::Mean)
    }
}

impl Processor for FillnaProcessor {
    fn fit(&mut self, data: &Array2<f64>) -> Result<()> {
        match self.method {
            FillMethod::Constant(_) => {}
            FillMethod::Mean => {
                let n_cols = data.ncols();
                let mut means = Array1::zeros(n_cols);

                for i in 0..n_cols {
                    let col = data.column(i);
                    let valid: Vec<f64> = col.iter().filter(|&&v| !v.is_nan()).copied().collect();
                    if !valid.is_empty() {
                        means[i] = valid.iter().sum::<f64>() / valid.len() as f64;
                    }
                }

                self.fill_values = Some(means);
            }
            FillMethod::Median => {
                let n_cols = data.ncols();
                let mut medians = Array1::zeros(n_cols);

                for i in 0..n_cols {
                    let col = data.column(i);
                    let mut valid: Vec<f64> =
                        col.iter().filter(|&&v| !v.is_nan()).copied().collect();
                    if !valid.is_empty() {
                        valid.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                        let mid = valid.len() / 2;
                        medians[i] = if valid.len().is_multiple_of(2) {
                            (valid[mid - 1] + valid[mid]) / 2.0
                        } else {
                            valid[mid]
                        };
                    }
                }

                self.fill_values = Some(medians);
            }
            FillMethod::Forward | FillMethod::Backward => {}
        }

        self.fitted = true;
        Ok(())
    }

    fn transform(&self, data: &Array2<f64>) -> Result<Array2<f64>> {
        let mut result = data.clone();

        match self.method {
            FillMethod::Constant(val) => {
                result.mapv_inplace(|v| if v.is_nan() { val } else { v });
            }
            FillMethod::Mean | FillMethod::Median => {
                let fill_values = self
                    .fill_values
                    .as_ref()
                    .ok_or_else(|| Error::Model("Processor not fitted".to_string()))?;

                for i in 0..result.nrows() {
                    for j in 0..result.ncols() {
                        if result[[i, j]].is_nan() {
                            result[[i, j]] = fill_values[j];
                        }
                    }
                }
            }
            FillMethod::Forward => {
                for j in 0..result.ncols() {
                    let mut last_valid = f64::NAN;
                    for i in 0..result.nrows() {
                        if result[[i, j]].is_nan() {
                            result[[i, j]] = last_valid;
                        } else {
                            last_valid = result[[i, j]];
                        }
                    }
                }
            }
            FillMethod::Backward => {
                for j in 0..result.ncols() {
                    let mut next_valid = f64::NAN;
                    for i in (0..result.nrows()).rev() {
                        if result[[i, j]].is_nan() {
                            result[[i, j]] = next_valid;
                        } else {
                            next_valid = result[[i, j]];
                        }
                    }
                }
            }
        }

        Ok(result)
    }

    fn name(&self) -> &str {
        "FillNA"
    }

    fn is_fitted(&self) -> bool {
        self.fitted
    }
}

/// Normalization processor.
#[derive(Debug, Clone)]
pub struct NormalizationProcessor {
    method: NormMethod,
    fitted: bool,
    params: Option<NormParams>,
}

/// Normalization parameters.
#[derive(Debug, Clone)]
struct NormParams {
    mean: Array1<f64>,
    std: Array1<f64>,
    min: Array1<f64>,
    max: Array1<f64>,
}

/// Normalization method.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum NormMethod {
    /// Standard normalization (z-score): (x - mean) / std
    ZScore,
    /// Min-max normalization: (x - min) / (max - min)
    MinMax,
    /// Robust normalization using median and IQR
    Robust,
}

impl NormalizationProcessor {
    /// Create a new normalization processor.
    pub fn new(method: NormMethod) -> Self {
        NormalizationProcessor {
            method,
            fitted: false,
            params: None,
        }
    }

    /// Create a z-score normalizer.
    pub fn zscore() -> Self {
        Self::new(NormMethod::ZScore)
    }

    /// Create a min-max normalizer.
    pub fn minmax() -> Self {
        Self::new(NormMethod::MinMax)
    }
}

impl Processor for NormalizationProcessor {
    fn fit(&mut self, data: &Array2<f64>) -> Result<()> {
        let n_cols = data.ncols();
        let mut mean = Array1::zeros(n_cols);
        let mut std = Array1::zeros(n_cols);
        let mut min = Array1::from_elem(n_cols, f64::INFINITY);
        let mut max = Array1::from_elem(n_cols, f64::NEG_INFINITY);

        for j in 0..n_cols {
            let col = data.column(j);
            let valid: Vec<f64> = col.iter().filter(|&&v| !v.is_nan()).copied().collect();

            if valid.is_empty() {
                continue;
            }

            let n = valid.len() as f64;
            let col_mean = valid.iter().sum::<f64>() / n;
            let col_std = (valid.iter().map(|v| (v - col_mean).powi(2)).sum::<f64>() / n).sqrt();

            mean[j] = col_mean;
            std[j] = if col_std == 0.0 { 1.0 } else { col_std };
            min[j] = valid.iter().fold(f64::INFINITY, |a, &b| a.min(b));
            max[j] = valid.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
        }

        self.params = Some(NormParams {
            mean,
            std,
            min,
            max,
        });
        self.fitted = true;
        Ok(())
    }

    fn transform(&self, data: &Array2<f64>) -> Result<Array2<f64>> {
        let params = self
            .params
            .as_ref()
            .ok_or_else(|| Error::Model("Processor not fitted".to_string()))?;

        let mut result = data.clone();

        match self.method {
            NormMethod::ZScore => {
                for j in 0..result.ncols() {
                    for i in 0..result.nrows() {
                        if !result[[i, j]].is_nan() {
                            result[[i, j]] = (result[[i, j]] - params.mean[j]) / params.std[j];
                        }
                    }
                }
            }
            NormMethod::MinMax => {
                for j in 0..result.ncols() {
                    let range = params.max[j] - params.min[j];
                    let range = if range == 0.0 { 1.0 } else { range };
                    for i in 0..result.nrows() {
                        if !result[[i, j]].is_nan() {
                            result[[i, j]] = (result[[i, j]] - params.min[j]) / range;
                        }
                    }
                }
            }
            NormMethod::Robust => {
                // For robust, use median and IQR (simplified to z-score for now)
                for j in 0..result.ncols() {
                    for i in 0..result.nrows() {
                        if !result[[i, j]].is_nan() {
                            result[[i, j]] = (result[[i, j]] - params.mean[j]) / params.std[j];
                        }
                    }
                }
            }
        }

        Ok(result)
    }

    fn name(&self) -> &str {
        "Normalization"
    }

    fn is_fitted(&self) -> bool {
        self.fitted
    }
}

/// Clip values to a range.
#[derive(Debug, Clone)]
pub struct ClipProcessor {
    lower: f64,
    upper: f64,
    fitted: bool,
}

impl ClipProcessor {
    /// Create a new clip processor.
    pub fn new(lower: f64, upper: f64) -> Self {
        ClipProcessor {
            lower,
            upper,
            fitted: false,
        }
    }

    /// Create a clip processor for +/- 3 standard deviations.
    pub fn clip_3std() -> Self {
        Self::new(-3.0, 3.0)
    }
}

impl Processor for ClipProcessor {
    fn fit(&mut self, _data: &Array2<f64>) -> Result<()> {
        self.fitted = true;
        Ok(())
    }

    fn transform(&self, data: &Array2<f64>) -> Result<Array2<f64>> {
        let result = data.mapv(|v| {
            if v.is_nan() {
                v
            } else {
                v.clamp(self.lower, self.upper)
            }
        });
        Ok(result)
    }

    fn name(&self) -> &str {
        "Clip"
    }

    fn is_fitted(&self) -> bool {
        self.fitted
    }
}

/// Cross-sectional rank processor.
#[derive(Debug, Clone, Default)]
pub struct CSRankProcessor {
    fitted: bool,
}

impl CSRankProcessor {
    /// Create a new cross-sectional rank processor.
    pub fn new() -> Self {
        CSRankProcessor { fitted: false }
    }
}

impl Processor for CSRankProcessor {
    fn fit(&mut self, _data: &Array2<f64>) -> Result<()> {
        self.fitted = true;
        Ok(())
    }

    fn transform(&self, data: &Array2<f64>) -> Result<Array2<f64>> {
        // Cross-sectional rank: rank each column independently
        let mut result = data.clone();

        for j in 0..result.ncols() {
            let col = result.column(j).to_owned();
            let mut indexed: Vec<(usize, f64)> = col
                .iter()
                .enumerate()
                .filter(|&(_, v)| !v.is_nan())
                .map(|(i, &v)| (i, v))
                .collect();

            indexed.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

            let n = indexed.len() as f64;
            for (rank, (idx, _)) in indexed.into_iter().enumerate() {
                result[[idx, j]] = rank as f64 / (n - 1.0).max(1.0);
            }
        }

        Ok(result)
    }

    fn name(&self) -> &str {
        "CSRank"
    }

    fn is_fitted(&self) -> bool {
        self.fitted
    }
}

/// A chain of processors applied sequentially.
pub struct ProcessorChain {
    processors: Vec<Box<dyn Processor>>,
}

impl ProcessorChain {
    /// Create a new empty processor chain.
    pub fn new() -> Self {
        ProcessorChain {
            processors: Vec::new(),
        }
    }

    /// Add a processor to the chain.
    #[allow(clippy::should_implement_trait)]
    pub fn add<P: Processor + 'static>(mut self, processor: P) -> Self {
        self.processors.push(Box::new(processor));
        self
    }

    /// Fit all processors on the data.
    pub fn fit(&mut self, data: &Array2<f64>) -> Result<()> {
        let mut current = data.clone();
        for processor in &mut self.processors {
            processor.fit(&current)?;
            current = processor.transform(&current)?;
        }
        Ok(())
    }

    /// Transform data through all processors.
    pub fn transform(&self, data: &Array2<f64>) -> Result<Array2<f64>> {
        let mut current = data.clone();
        for processor in &self.processors {
            current = processor.transform(&current)?;
        }
        Ok(current)
    }

    /// Fit and transform in one step.
    pub fn fit_transform(&mut self, data: &Array2<f64>) -> Result<Array2<f64>> {
        self.fit(data)?;
        // Re-run transform to get consistent results
        self.transform(data)
    }

    /// Process a dataset.
    pub fn process_dataset(&mut self, dataset: &Dataset) -> Result<Dataset> {
        let transformed = self.fit_transform(&dataset.features)?;

        Ok(Dataset {
            features: transformed,
            labels: dataset.labels.clone(),
            dates: dataset.dates.clone(),
            instruments: dataset.instruments.clone(),
            feature_names: dataset.feature_names.clone(),
            label_name: dataset.label_name.clone(),
        })
    }
}

impl Default for ProcessorChain {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_fillna_constant() {
        let data =
            Array2::from_shape_vec((3, 2), vec![1.0, f64::NAN, f64::NAN, 3.0, 4.0, 5.0]).unwrap();

        let mut processor = FillnaProcessor::new(FillMethod::Constant(0.0));
        let result = processor.fit_transform(&data).unwrap();

        assert_relative_eq!(result[[0, 1]], 0.0, epsilon = 1e-10);
        assert_relative_eq!(result[[1, 0]], 0.0, epsilon = 1e-10);
    }

    #[test]
    fn test_fillna_mean() {
        let data = Array2::from_shape_vec((3, 2), vec![1.0, 2.0, f64::NAN, 4.0, 3.0, 6.0]).unwrap();

        let mut processor = FillnaProcessor::new(FillMethod::Mean);
        let result = processor.fit_transform(&data).unwrap();

        // Mean of column 0 is (1+3)/2 = 2
        assert_relative_eq!(result[[1, 0]], 2.0, epsilon = 1e-10);
    }

    #[test]
    fn test_normalization_zscore() {
        let data = Array2::from_shape_vec((4, 1), vec![1.0, 2.0, 3.0, 4.0]).unwrap();

        let mut processor = NormalizationProcessor::zscore();
        let result = processor.fit_transform(&data).unwrap();

        // Mean should be ~0
        let mean = result.sum() / result.len() as f64;
        assert_relative_eq!(mean, 0.0, epsilon = 1e-10);
    }

    #[test]
    fn test_normalization_minmax() {
        let data = Array2::from_shape_vec((4, 1), vec![1.0, 2.0, 3.0, 4.0]).unwrap();

        let mut processor = NormalizationProcessor::minmax();
        let result = processor.fit_transform(&data).unwrap();

        assert_relative_eq!(result[[0, 0]], 0.0, epsilon = 1e-10);
        assert_relative_eq!(result[[3, 0]], 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_clip() {
        let data = Array2::from_shape_vec((3, 1), vec![-5.0, 0.0, 5.0]).unwrap();

        let mut processor = ClipProcessor::new(-1.0, 1.0);
        let result = processor.fit_transform(&data).unwrap();

        assert_relative_eq!(result[[0, 0]], -1.0, epsilon = 1e-10);
        assert_relative_eq!(result[[1, 0]], 0.0, epsilon = 1e-10);
        assert_relative_eq!(result[[2, 0]], 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_processor_chain() {
        let data =
            Array2::from_shape_vec((4, 2), vec![1.0, f64::NAN, 2.0, 3.0, 3.0, 4.0, 4.0, 5.0])
                .unwrap();

        let mut chain = ProcessorChain::new()
            .add(FillnaProcessor::mean())
            .add(NormalizationProcessor::zscore());

        let result = chain.fit_transform(&data).unwrap();

        // Should have no NaN values and be normalized
        assert!(result.iter().all(|&v| !v.is_nan()));
    }
}
