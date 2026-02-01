//! ML model traits and implementations.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use qlib_core::{Error, Instrument, Result, TradingDate};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use crate::Dataset;

/// Model configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    /// Model name/identifier.
    pub name: String,
    /// Model type.
    pub model_type: String,
    /// Hyperparameters.
    #[serde(default)]
    pub params: HashMap<String, serde_json::Value>,
}

impl Default for ModelConfig {
    fn default() -> Self {
        ModelConfig {
            name: "default".to_string(),
            model_type: "linear".to_string(),
            params: HashMap::new(),
        }
    }
}

/// Model output containing predictions and metadata.
#[derive(Debug, Clone)]
pub struct ModelOutput {
    /// Predicted values.
    pub predictions: Array1<f64>,
    /// Associated dates.
    pub dates: Vec<TradingDate>,
    /// Associated instruments.
    pub instruments: Vec<Instrument>,
}

impl ModelOutput {
    /// Create a new model output.
    pub fn new(
        predictions: Array1<f64>,
        dates: Vec<TradingDate>,
        instruments: Vec<Instrument>,
    ) -> Self {
        ModelOutput {
            predictions,
            dates,
            instruments,
        }
    }

    /// Get predictions as a slice.
    pub fn as_slice(&self) -> &[f64] {
        self.predictions.as_slice().unwrap_or(&[])
    }

    /// Get the number of predictions.
    pub fn len(&self) -> usize {
        self.predictions.len()
    }

    /// Check if empty.
    pub fn is_empty(&self) -> bool {
        self.predictions.is_empty()
    }

    /// Convert to a HashMap grouped by date.
    pub fn by_date(&self) -> HashMap<TradingDate, Vec<(Instrument, f64)>> {
        let mut result: HashMap<TradingDate, Vec<(Instrument, f64)>> = HashMap::new();

        for i in 0..self.len() {
            result
                .entry(self.dates[i])
                .or_default()
                .push((self.instruments[i].clone(), self.predictions[i]));
        }

        result
    }

    /// Get predictions for a specific date.
    pub fn for_date(&self, date: TradingDate) -> Vec<(Instrument, f64)> {
        self.dates
            .iter()
            .zip(self.instruments.iter())
            .zip(self.predictions.iter())
            .filter(|((d, _), _)| **d == date)
            .map(|((_, inst), &pred)| (inst.clone(), pred))
            .collect()
    }
}

/// Prediction result with evaluation metrics.
#[derive(Debug, Clone)]
pub struct PredictionResult {
    /// Model output.
    pub output: ModelOutput,
    /// Actual labels (if available).
    pub actual: Option<Array1<f64>>,
    /// Evaluation metrics.
    pub metrics: HashMap<String, f64>,
}

impl PredictionResult {
    /// Create a new prediction result.
    pub fn new(output: ModelOutput, actual: Option<Array1<f64>>) -> Self {
        let mut result = PredictionResult {
            output,
            actual,
            metrics: HashMap::new(),
        };
        result.compute_metrics();
        result
    }

    fn compute_metrics(&mut self) {
        let actual = match &self.actual {
            Some(a) => a,
            None => return,
        };

        let predictions = &self.output.predictions;

        // Mean Squared Error
        let mse = predictions
            .iter()
            .zip(actual.iter())
            .map(|(&p, &a)| (p - a).powi(2))
            .sum::<f64>()
            / predictions.len() as f64;
        self.metrics.insert("mse".to_string(), mse);

        // Root Mean Squared Error
        self.metrics.insert("rmse".to_string(), mse.sqrt());

        // Mean Absolute Error
        let mae = predictions
            .iter()
            .zip(actual.iter())
            .map(|(&p, &a)| (p - a).abs())
            .sum::<f64>()
            / predictions.len() as f64;
        self.metrics.insert("mae".to_string(), mae);

        // Information Coefficient (rank correlation)
        let ic = self.rank_correlation(predictions.view(), actual.view());
        self.metrics.insert("ic".to_string(), ic);

        // ICIR (IC Information Ratio) - would need multiple periods
        // For single period, just use IC
        self.metrics.insert("icir".to_string(), ic);
    }

    fn rank_correlation(&self, x: ArrayView1<f64>, y: ArrayView1<f64>) -> f64 {
        let n = x.len();
        if n < 2 {
            return 0.0;
        }

        // Compute ranks
        let x_ranks = compute_ranks(x);
        let y_ranks = compute_ranks(y);

        // Spearman correlation
        let x_mean = x_ranks.iter().sum::<f64>() / n as f64;
        let y_mean = y_ranks.iter().sum::<f64>() / n as f64;

        let mut cov = 0.0;
        let mut x_var = 0.0;
        let mut y_var = 0.0;

        for i in 0..n {
            let x_diff = x_ranks[i] - x_mean;
            let y_diff = y_ranks[i] - y_mean;
            cov += x_diff * y_diff;
            x_var += x_diff * x_diff;
            y_var += y_diff * y_diff;
        }

        let denom = (x_var * y_var).sqrt();
        if denom == 0.0 {
            0.0
        } else {
            cov / denom
        }
    }
}

fn compute_ranks(values: ArrayView1<f64>) -> Vec<f64> {
    let n = values.len();
    let mut indexed: Vec<(usize, f64)> = values.iter().enumerate().map(|(i, &v)| (i, v)).collect();

    indexed.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

    let mut ranks = vec![0.0; n];
    for (rank, (idx, _)) in indexed.into_iter().enumerate() {
        ranks[idx] = rank as f64;
    }

    ranks
}

/// Base model trait for inference.
pub trait BaseModel: Send + Sync {
    /// Get the model name.
    fn name(&self) -> &str;

    /// Predict on features.
    fn predict(&self, features: ArrayView2<f64>) -> Result<Array1<f64>>;

    /// Predict on a dataset.
    fn predict_dataset(&self, dataset: &Dataset) -> Result<ModelOutput> {
        let predictions = self.predict(dataset.x())?;
        Ok(ModelOutput::new(
            predictions,
            dataset.dates.clone(),
            dataset.instruments.clone(),
        ))
    }

    /// Get feature importance (if available).
    fn feature_importance(&self) -> Option<HashMap<String, f64>> {
        None
    }
}

/// Trainable model trait.
pub trait TrainableModel: BaseModel {
    /// Fit the model on training data.
    fn fit(&mut self, x: ArrayView2<f64>, y: ArrayView1<f64>) -> Result<()>;

    /// Fit on a dataset.
    fn fit_dataset(&mut self, dataset: &Dataset) -> Result<()> {
        self.fit(dataset.x(), dataset.y())
    }

    /// Get training metrics.
    fn training_metrics(&self) -> HashMap<String, f64> {
        HashMap::new()
    }
}

/// Generic model wrapper.
pub struct Model {
    inner: Box<dyn BaseModel>,
}

impl Model {
    /// Create a new model wrapper.
    pub fn new<M: BaseModel + 'static>(model: M) -> Self {
        Model {
            inner: Box::new(model),
        }
    }

    /// Get the model name.
    pub fn name(&self) -> &str {
        self.inner.name()
    }

    /// Predict on features.
    pub fn predict(&self, features: ArrayView2<f64>) -> Result<Array1<f64>> {
        self.inner.predict(features)
    }

    /// Predict on a dataset.
    pub fn predict_dataset(&self, dataset: &Dataset) -> Result<ModelOutput> {
        self.inner.predict_dataset(dataset)
    }
}

/// Simple linear regression model.
#[derive(Debug, Clone)]
pub struct LinearModel {
    /// Model name.
    name: String,
    /// Coefficients (weights).
    coefficients: Option<Array1<f64>>,
    /// Intercept (bias).
    intercept: f64,
    /// Whether the model is fitted.
    fitted: bool,
}

impl LinearModel {
    /// Create a new linear model.
    pub fn new(name: impl Into<String>) -> Self {
        LinearModel {
            name: name.into(),
            coefficients: None,
            intercept: 0.0,
            fitted: false,
        }
    }

    /// Get coefficients.
    pub fn coefficients(&self) -> Option<&Array1<f64>> {
        self.coefficients.as_ref()
    }

    /// Get intercept.
    pub fn intercept(&self) -> f64 {
        self.intercept
    }
}

impl BaseModel for LinearModel {
    fn name(&self) -> &str {
        &self.name
    }

    fn predict(&self, features: ArrayView2<f64>) -> Result<Array1<f64>> {
        let coeffs = self
            .coefficients
            .as_ref()
            .ok_or_else(|| Error::Model("Model not fitted".to_string()))?;

        let n = features.nrows();
        let mut predictions = Array1::zeros(n);

        for i in 0..n {
            let row = features.row(i);
            let mut pred = self.intercept;
            for j in 0..row.len() {
                pred += row[j] * coeffs[j];
            }
            predictions[i] = pred;
        }

        Ok(predictions)
    }

    fn feature_importance(&self) -> Option<HashMap<String, f64>> {
        self.coefficients.as_ref().map(|coeffs| {
            coeffs
                .iter()
                .enumerate()
                .map(|(i, &v)| (format!("feature_{i}"), v.abs()))
                .collect()
        })
    }
}

impl TrainableModel for LinearModel {
    fn fit(&mut self, x: ArrayView2<f64>, y: ArrayView1<f64>) -> Result<()> {
        let n = x.nrows();
        let m = x.ncols();

        if n == 0 {
            return Err(Error::Model("Empty training data".to_string()));
        }

        // Simple OLS using normal equations: (X'X)^-1 X'y
        // For simplicity, use a basic implementation
        // A production implementation would use proper linear algebra

        // Compute means
        let y_mean = y.sum() / n as f64;
        let mut x_means = Array1::zeros(m);
        for j in 0..m {
            x_means[j] = x.column(j).sum() / n as f64;
        }

        // Center the data
        let mut x_centered = Array2::zeros((n, m));
        let mut y_centered = Array1::zeros(n);

        for i in 0..n {
            y_centered[i] = y[i] - y_mean;
            for j in 0..m {
                x_centered[[i, j]] = x[[i, j]] - x_means[j];
            }
        }

        // Compute coefficients using simplified approach
        // This is a basic implementation - real code would use proper matrix inversion
        let mut coeffs = Array1::zeros(m);

        for j in 0..m {
            let mut num = 0.0;
            let mut denom = 0.0;
            for i in 0..n {
                num += x_centered[[i, j]] * y_centered[i];
                denom += x_centered[[i, j]] * x_centered[[i, j]];
            }
            if denom != 0.0 {
                coeffs[j] = num / denom;
            }
        }

        // Compute intercept
        let mut intercept = y_mean;
        for j in 0..m {
            intercept -= coeffs[j] * x_means[j];
        }

        self.coefficients = Some(coeffs);
        self.intercept = intercept;
        self.fitted = true;

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_linear_model_fit_predict() {
        let x = Array2::from_shape_vec((5, 1), vec![1.0, 2.0, 3.0, 4.0, 5.0]).unwrap();
        let y = Array1::from_vec(vec![2.0, 4.0, 6.0, 8.0, 10.0]); // y = 2x

        let mut model = LinearModel::new("test");
        model.fit(x.view(), y.view()).unwrap();

        let predictions = model.predict(x.view()).unwrap();

        // Predictions should be close to actual values
        for i in 0..5 {
            assert_relative_eq!(predictions[i], y[i], epsilon = 0.1);
        }
    }

    #[test]
    fn test_model_output() {
        let predictions = Array1::from_vec(vec![1.0, 2.0, 3.0]);
        let dates = vec![
            TradingDate::new(2024, 1, 2).unwrap(),
            TradingDate::new(2024, 1, 2).unwrap(),
            TradingDate::new(2024, 1, 3).unwrap(),
        ];
        let instruments = vec![
            Instrument::new("AAPL", qlib_core::Exchange::NASDAQ),
            Instrument::new("MSFT", qlib_core::Exchange::NASDAQ),
            Instrument::new("AAPL", qlib_core::Exchange::NASDAQ),
        ];

        let output = ModelOutput::new(predictions, dates, instruments);

        assert_eq!(output.len(), 3);
        let by_date = output.by_date();
        assert_eq!(by_date.len(), 2);
    }

    #[test]
    fn test_prediction_result_metrics() {
        let predictions = Array1::from_vec(vec![1.0, 2.0, 3.0, 4.0]);
        let actual = Array1::from_vec(vec![1.1, 1.9, 3.1, 3.9]);
        let dates = vec![TradingDate::new(2024, 1, 2).unwrap(); 4];
        let instruments = vec![Instrument::new("AAPL", qlib_core::Exchange::NASDAQ); 4];

        let output = ModelOutput::new(predictions, dates, instruments);
        let result = PredictionResult::new(output, Some(actual));

        assert!(result.metrics.contains_key("mse"));
        assert!(result.metrics.contains_key("rmse"));
        assert!(result.metrics.contains_key("mae"));
        assert!(result.metrics.contains_key("ic"));
    }
}
