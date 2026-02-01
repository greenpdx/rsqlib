//! Operators for alpha expressions.
//!
//! This module provides:
//! - Rolling operators (Mean, Sum, Std, EMA, Corr, Cov, Slope, etc.)
//! - Time operators (Ref, Delta, PctChange)
//! - Cross-sectional operators (Rank, ZScore)
//!
//! Matches Microsoft qlib operator semantics.

use ndarray::{Array1, ArrayView1};
use qlib_core::{Error, Result};

/// Trait for operators that can be applied to a series.
pub trait Operator {
    /// Apply the operator to a series.
    fn apply(&self, data: ArrayView1<f64>) -> Result<Array1<f64>>;

    /// Get the minimum lookback required by this operator.
    fn lookback(&self) -> usize;
}

/// Trait for pair-wise operators (correlation, covariance).
pub trait PairOperator {
    /// Apply the operator to two series.
    fn apply_pair(&self, left: ArrayView1<f64>, right: ArrayView1<f64>) -> Result<Array1<f64>>;

    /// Get the minimum lookback required by this operator.
    fn lookback(&self) -> usize;
}

/// Rolling window operators.
#[derive(Debug, Clone)]
pub enum RollingOperator {
    /// Rolling mean
    Mean(usize),
    /// Rolling sum
    Sum(usize),
    /// Rolling standard deviation
    Std(usize),
    /// Rolling variance
    Var(usize),
    /// Rolling minimum
    Min(usize),
    /// Rolling maximum
    Max(usize),
    /// Exponential moving average
    EMA(usize),
    /// Weighted moving average
    WMA(usize),
    /// Rolling rank (percentile)
    Rank(usize),
    /// Rolling skewness
    Skew(usize),
    /// Rolling kurtosis (excess)
    Kurt(usize),
    /// Rolling median
    Med(usize),
    /// Mean absolute deviation
    Mad(usize),
    /// Count of non-NaN values
    Count(usize),
    /// Index of maximum in window (0 = oldest, window-1 = newest)
    IdxMax(usize),
    /// Index of minimum in window
    IdxMin(usize),
    /// Linear regression slope
    Slope(usize),
    /// R-squared (coefficient of determination)
    Rsquare(usize),
    /// Regression residual (actual - predicted)
    Resi(usize),
    /// Rolling quantile (window, quantile 0-1)
    Quantile(usize, f64),
    /// Rolling product
    Prod(usize),
}

impl RollingOperator {
    /// Get the window size.
    pub fn window(&self) -> usize {
        match self {
            RollingOperator::Mean(w) => *w,
            RollingOperator::Sum(w) => *w,
            RollingOperator::Std(w) => *w,
            RollingOperator::Var(w) => *w,
            RollingOperator::Min(w) => *w,
            RollingOperator::Max(w) => *w,
            RollingOperator::EMA(w) => *w,
            RollingOperator::WMA(w) => *w,
            RollingOperator::Rank(w) => *w,
            RollingOperator::Skew(w) => *w,
            RollingOperator::Kurt(w) => *w,
            RollingOperator::Med(w) => *w,
            RollingOperator::Mad(w) => *w,
            RollingOperator::Count(w) => *w,
            RollingOperator::IdxMax(w) => *w,
            RollingOperator::IdxMin(w) => *w,
            RollingOperator::Slope(w) => *w,
            RollingOperator::Rsquare(w) => *w,
            RollingOperator::Resi(w) => *w,
            RollingOperator::Quantile(w, _) => *w,
            RollingOperator::Prod(w) => *w,
        }
    }
}

impl Operator for RollingOperator {
    fn apply(&self, data: ArrayView1<f64>) -> Result<Array1<f64>> {
        let n = data.len();
        let window = self.window();

        if window == 0 {
            return Err(Error::InvalidParameter(
                "Window size must be > 0".to_string(),
            ));
        }

        let mut result = Array1::from_elem(n, f64::NAN);

        match self {
            RollingOperator::Mean(_) => {
                for i in (window - 1)..n {
                    let slice = data.slice(ndarray::s![i + 1 - window..=i]);
                    result[i] = mean_slice(slice);
                }
            }
            RollingOperator::Sum(_) => {
                for i in (window - 1)..n {
                    let slice = data.slice(ndarray::s![i + 1 - window..=i]);
                    result[i] = sum_slice(slice);
                }
            }
            RollingOperator::Std(_) => {
                for i in (window - 1)..n {
                    let slice = data.slice(ndarray::s![i + 1 - window..=i]);
                    result[i] = std_slice(slice);
                }
            }
            RollingOperator::Var(_) => {
                for i in (window - 1)..n {
                    let slice = data.slice(ndarray::s![i + 1 - window..=i]);
                    result[i] = var_slice(slice);
                }
            }
            RollingOperator::Min(_) => {
                for i in (window - 1)..n {
                    let slice = data.slice(ndarray::s![i + 1 - window..=i]);
                    result[i] = min_slice(slice);
                }
            }
            RollingOperator::Max(_) => {
                for i in (window - 1)..n {
                    let slice = data.slice(ndarray::s![i + 1 - window..=i]);
                    result[i] = max_slice(slice);
                }
            }
            RollingOperator::EMA(_) => {
                let alpha = 2.0 / (window as f64 + 1.0);
                let mut ema_val = f64::NAN;

                for i in 0..n {
                    if data[i].is_nan() {
                        result[i] = f64::NAN;
                    } else if ema_val.is_nan() {
                        ema_val = data[i];
                        result[i] = ema_val;
                    } else {
                        ema_val = alpha * data[i] + (1.0 - alpha) * ema_val;
                        result[i] = ema_val;
                    }
                }
            }
            RollingOperator::WMA(_) => {
                let weights: Vec<f64> = (1..=window).map(|w| w as f64).collect();
                let _weight_sum: f64 = weights.iter().sum();

                for i in (window - 1)..n {
                    let slice = data.slice(ndarray::s![i + 1 - window..=i]);
                    let mut wsum = 0.0;
                    let mut valid_weight = 0.0;
                    for (j, &val) in slice.iter().enumerate() {
                        if !val.is_nan() {
                            wsum += val * weights[j];
                            valid_weight += weights[j];
                        }
                    }
                    if valid_weight > 0.0 {
                        result[i] = wsum / valid_weight;
                    }
                }
            }
            RollingOperator::Rank(_) => {
                for i in (window - 1)..n {
                    let slice = data.slice(ndarray::s![i + 1 - window..=i]);
                    result[i] = rank_in_window(data[i], slice);
                }
            }
            RollingOperator::Skew(_) => {
                for i in (window - 1)..n {
                    let slice = data.slice(ndarray::s![i + 1 - window..=i]);
                    result[i] = skew_slice(slice);
                }
            }
            RollingOperator::Kurt(_) => {
                for i in (window - 1)..n {
                    let slice = data.slice(ndarray::s![i + 1 - window..=i]);
                    result[i] = kurt_slice(slice);
                }
            }
            RollingOperator::Med(_) => {
                for i in (window - 1)..n {
                    let slice = data.slice(ndarray::s![i + 1 - window..=i]);
                    result[i] = median_slice(slice);
                }
            }
            RollingOperator::Mad(_) => {
                for i in (window - 1)..n {
                    let slice = data.slice(ndarray::s![i + 1 - window..=i]);
                    result[i] = mad_slice(slice);
                }
            }
            RollingOperator::Count(_) => {
                for i in (window - 1)..n {
                    let slice = data.slice(ndarray::s![i + 1 - window..=i]);
                    result[i] = count_slice(slice);
                }
            }
            RollingOperator::IdxMax(_) => {
                for i in (window - 1)..n {
                    let slice = data.slice(ndarray::s![i + 1 - window..=i]);
                    result[i] = idxmax_slice(slice);
                }
            }
            RollingOperator::IdxMin(_) => {
                for i in (window - 1)..n {
                    let slice = data.slice(ndarray::s![i + 1 - window..=i]);
                    result[i] = idxmin_slice(slice);
                }
            }
            RollingOperator::Slope(_) => {
                for i in (window - 1)..n {
                    let slice = data.slice(ndarray::s![i + 1 - window..=i]);
                    result[i] = slope_slice(slice);
                }
            }
            RollingOperator::Rsquare(_) => {
                for i in (window - 1)..n {
                    let slice = data.slice(ndarray::s![i + 1 - window..=i]);
                    result[i] = rsquare_slice(slice);
                }
            }
            RollingOperator::Resi(_) => {
                for i in (window - 1)..n {
                    let slice = data.slice(ndarray::s![i + 1 - window..=i]);
                    result[i] = resi_slice(slice, data[i]);
                }
            }
            RollingOperator::Quantile(_, q) => {
                for i in (window - 1)..n {
                    let slice = data.slice(ndarray::s![i + 1 - window..=i]);
                    result[i] = quantile_slice(slice, *q);
                }
            }
            RollingOperator::Prod(_) => {
                for i in (window - 1)..n {
                    let slice = data.slice(ndarray::s![i + 1 - window..=i]);
                    result[i] = prod_slice(slice);
                }
            }
        }

        Ok(result)
    }

    fn lookback(&self) -> usize {
        self.window()
    }
}

/// Pair-wise rolling operators (correlation, covariance).
#[derive(Debug, Clone)]
pub enum PairRollingOperator {
    /// Rolling correlation
    Corr(usize),
    /// Rolling covariance
    Cov(usize),
}

impl PairRollingOperator {
    /// Get the window size.
    pub fn window(&self) -> usize {
        match self {
            PairRollingOperator::Corr(w) => *w,
            PairRollingOperator::Cov(w) => *w,
        }
    }
}

impl PairOperator for PairRollingOperator {
    fn apply_pair(&self, left: ArrayView1<f64>, right: ArrayView1<f64>) -> Result<Array1<f64>> {
        if left.len() != right.len() {
            return Err(Error::InvalidParameter(
                "Left and right arrays must have same length".to_string(),
            ));
        }

        let n = left.len();
        let window = self.window();

        if window == 0 {
            return Err(Error::InvalidParameter(
                "Window size must be > 0".to_string(),
            ));
        }

        let mut result = Array1::from_elem(n, f64::NAN);

        match self {
            PairRollingOperator::Corr(_) => {
                for i in (window - 1)..n {
                    let left_slice = left.slice(ndarray::s![i + 1 - window..=i]);
                    let right_slice = right.slice(ndarray::s![i + 1 - window..=i]);
                    result[i] = corr_slices(left_slice, right_slice);
                }
            }
            PairRollingOperator::Cov(_) => {
                for i in (window - 1)..n {
                    let left_slice = left.slice(ndarray::s![i + 1 - window..=i]);
                    let right_slice = right.slice(ndarray::s![i + 1 - window..=i]);
                    result[i] = cov_slices(left_slice, right_slice);
                }
            }
        }

        Ok(result)
    }

    fn lookback(&self) -> usize {
        self.window()
    }
}

/// Time-based operators.
#[derive(Debug, Clone)]
pub enum TimeOperator {
    /// Reference to a past value (Ref($close, -5) = close 5 days ago)
    Ref(i32),
    /// Change from N periods ago (Delta($close, 5) = close - close[5 days ago])
    Delta(i32),
    /// Percentage change
    PctChange(i32),
}

impl Operator for TimeOperator {
    fn apply(&self, data: ArrayView1<f64>) -> Result<Array1<f64>> {
        let n = data.len();
        let mut result = Array1::from_elem(n, f64::NAN);

        match self {
            TimeOperator::Ref(offset) => {
                let offset = offset.unsigned_abs() as usize;
                for i in offset..n {
                    result[i] = data[i - offset];
                }
            }
            TimeOperator::Delta(offset) => {
                let offset = offset.unsigned_abs() as usize;
                for i in offset..n {
                    if !data[i].is_nan() && !data[i - offset].is_nan() {
                        result[i] = data[i] - data[i - offset];
                    }
                }
            }
            TimeOperator::PctChange(offset) => {
                let offset = offset.unsigned_abs() as usize;
                for i in offset..n {
                    let prev = data[i - offset];
                    if !data[i].is_nan() && !prev.is_nan() && prev != 0.0 {
                        result[i] = (data[i] - prev) / prev;
                    }
                }
            }
        }

        Ok(result)
    }

    fn lookback(&self) -> usize {
        match self {
            TimeOperator::Ref(offset)
            | TimeOperator::Delta(offset)
            | TimeOperator::PctChange(offset) => offset.unsigned_abs() as usize,
        }
    }
}

/// Cross-sectional operators (applied across instruments at each time point).
#[derive(Debug, Clone)]
pub enum CrossSectionalOperator {
    /// Rank values (0-1 scale)
    Rank,
    /// Z-score standardization
    ZScore,
    /// Normalize to 0-1 range
    Normalize,
}

impl CrossSectionalOperator {
    /// Apply to a slice of values across instruments.
    pub fn apply_cross_section(&self, values: &[f64]) -> Vec<f64> {
        match self {
            CrossSectionalOperator::Rank => rank_cross_section(values),
            CrossSectionalOperator::ZScore => zscore_cross_section(values),
            CrossSectionalOperator::Normalize => normalize_cross_section(values),
        }
    }
}

// ============================================================================
// Helper functions for rolling calculations
// ============================================================================

fn mean_slice(slice: ArrayView1<f64>) -> f64 {
    let valid: Vec<f64> = slice.iter().filter(|x| !x.is_nan()).copied().collect();
    if valid.is_empty() {
        f64::NAN
    } else {
        valid.iter().sum::<f64>() / valid.len() as f64
    }
}

fn sum_slice(slice: ArrayView1<f64>) -> f64 {
    let valid: Vec<f64> = slice.iter().filter(|x| !x.is_nan()).copied().collect();
    if valid.is_empty() {
        f64::NAN
    } else {
        valid.iter().sum()
    }
}

fn var_slice(slice: ArrayView1<f64>) -> f64 {
    let valid: Vec<f64> = slice.iter().filter(|x| !x.is_nan()).copied().collect();
    if valid.len() < 2 {
        return f64::NAN;
    }
    let mean = valid.iter().sum::<f64>() / valid.len() as f64;
    valid.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (valid.len() - 1) as f64
}

fn std_slice(slice: ArrayView1<f64>) -> f64 {
    var_slice(slice).sqrt()
}

fn min_slice(slice: ArrayView1<f64>) -> f64 {
    slice
        .iter()
        .filter(|x| !x.is_nan())
        .copied()
        .fold(f64::INFINITY, f64::min)
}

fn max_slice(slice: ArrayView1<f64>) -> f64 {
    slice
        .iter()
        .filter(|x| !x.is_nan())
        .copied()
        .fold(f64::NEG_INFINITY, f64::max)
}

fn rank_in_window(value: f64, slice: ArrayView1<f64>) -> f64 {
    if value.is_nan() {
        return f64::NAN;
    }

    let valid: Vec<f64> = slice.iter().filter(|x| !x.is_nan()).copied().collect();
    if valid.is_empty() {
        return f64::NAN;
    }

    let rank = valid.iter().filter(|&&x| x < value).count();
    rank as f64 / valid.len() as f64
}

fn skew_slice(slice: ArrayView1<f64>) -> f64 {
    let valid: Vec<f64> = slice.iter().filter(|x| !x.is_nan()).copied().collect();
    if valid.len() < 3 {
        return f64::NAN;
    }

    let n = valid.len() as f64;
    let mean = valid.iter().sum::<f64>() / n;
    let std = (valid.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();

    if std == 0.0 {
        return f64::NAN;
    }

    let m3 = valid
        .iter()
        .map(|x| ((x - mean) / std).powi(3))
        .sum::<f64>()
        / n;
    m3 * (n * (n - 1.0)).sqrt() / (n - 2.0)
}

fn kurt_slice(slice: ArrayView1<f64>) -> f64 {
    let valid: Vec<f64> = slice.iter().filter(|x| !x.is_nan()).copied().collect();
    if valid.len() < 4 {
        return f64::NAN;
    }

    let n = valid.len() as f64;
    let mean = valid.iter().sum::<f64>() / n;
    let std = (valid.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();

    if std == 0.0 {
        return f64::NAN;
    }

    let m4 = valid
        .iter()
        .map(|x| ((x - mean) / std).powi(4))
        .sum::<f64>()
        / n;
    m4 - 3.0 // Excess kurtosis
}

fn median_slice(slice: ArrayView1<f64>) -> f64 {
    let mut valid: Vec<f64> = slice.iter().filter(|x| !x.is_nan()).copied().collect();
    if valid.is_empty() {
        return f64::NAN;
    }

    valid.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = valid.len() / 2;

    if valid.len().is_multiple_of(2) {
        (valid[mid - 1] + valid[mid]) / 2.0
    } else {
        valid[mid]
    }
}

fn mad_slice(slice: ArrayView1<f64>) -> f64 {
    let valid: Vec<f64> = slice.iter().filter(|x| !x.is_nan()).copied().collect();
    if valid.is_empty() {
        return f64::NAN;
    }

    let mean = valid.iter().sum::<f64>() / valid.len() as f64;
    valid.iter().map(|x| (x - mean).abs()).sum::<f64>() / valid.len() as f64
}

fn count_slice(slice: ArrayView1<f64>) -> f64 {
    slice.iter().filter(|x| !x.is_nan()).count() as f64
}

fn idxmax_slice(slice: ArrayView1<f64>) -> f64 {
    let mut max_val = f64::NEG_INFINITY;
    let mut max_idx = f64::NAN;

    for (i, &val) in slice.iter().enumerate() {
        if !val.is_nan() && val > max_val {
            max_val = val;
            max_idx = i as f64;
        }
    }

    max_idx
}

fn idxmin_slice(slice: ArrayView1<f64>) -> f64 {
    let mut min_val = f64::INFINITY;
    let mut min_idx = f64::NAN;

    for (i, &val) in slice.iter().enumerate() {
        if !val.is_nan() && val < min_val {
            min_val = val;
            min_idx = i as f64;
        }
    }

    min_idx
}

/// Linear regression helper: returns (slope, intercept, r_squared)
fn linear_regression(slice: ArrayView1<f64>) -> (f64, f64, f64) {
    let valid: Vec<(f64, f64)> = slice
        .iter()
        .enumerate()
        .filter(|(_, y)| !y.is_nan())
        .map(|(i, &y)| (i as f64, y))
        .collect();

    if valid.len() < 2 {
        return (f64::NAN, f64::NAN, f64::NAN);
    }

    let n = valid.len() as f64;
    let sum_x: f64 = valid.iter().map(|(x, _)| x).sum();
    let sum_y: f64 = valid.iter().map(|(_, y)| y).sum();
    let sum_xx: f64 = valid.iter().map(|(x, _)| x * x).sum();
    let sum_xy: f64 = valid.iter().map(|(x, y)| x * y).sum();
    let sum_yy: f64 = valid.iter().map(|(_, y)| y * y).sum();

    let mean_x = sum_x / n;
    let mean_y = sum_y / n;

    let ss_xx = sum_xx - n * mean_x * mean_x;
    let ss_xy = sum_xy - n * mean_x * mean_y;
    let ss_yy = sum_yy - n * mean_y * mean_y;

    if ss_xx == 0.0 {
        return (f64::NAN, f64::NAN, f64::NAN);
    }

    let slope = ss_xy / ss_xx;
    let intercept = mean_y - slope * mean_x;

    let r_squared = if ss_yy == 0.0 {
        1.0 // Perfect fit if all y values are the same
    } else {
        (ss_xy * ss_xy) / (ss_xx * ss_yy)
    };

    (slope, intercept, r_squared)
}

fn slope_slice(slice: ArrayView1<f64>) -> f64 {
    let (slope, _, _) = linear_regression(slice);
    slope
}

fn rsquare_slice(slice: ArrayView1<f64>) -> f64 {
    let (_, _, r_squared) = linear_regression(slice);
    r_squared
}

fn resi_slice(slice: ArrayView1<f64>, current_value: f64) -> f64 {
    if current_value.is_nan() {
        return f64::NAN;
    }

    let (slope, intercept, _) = linear_regression(slice);
    if slope.is_nan() {
        return f64::NAN;
    }

    // Residual at the last point (x = window - 1)
    let x = (slice.len() - 1) as f64;
    let predicted = slope * x + intercept;
    current_value - predicted
}

fn quantile_slice(slice: ArrayView1<f64>, q: f64) -> f64 {
    if !(0.0..=1.0).contains(&q) {
        return f64::NAN;
    }

    let mut valid: Vec<f64> = slice.iter().filter(|x| !x.is_nan()).copied().collect();
    if valid.is_empty() {
        return f64::NAN;
    }

    valid.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    let n = valid.len();
    if n == 1 {
        return valid[0];
    }

    let pos = q * (n - 1) as f64;
    let lower = pos.floor() as usize;
    let upper = pos.ceil() as usize;
    let frac = pos - lower as f64;

    if lower == upper {
        valid[lower]
    } else {
        valid[lower] * (1.0 - frac) + valid[upper] * frac
    }
}

fn prod_slice(slice: ArrayView1<f64>) -> f64 {
    let valid: Vec<f64> = slice.iter().filter(|x| !x.is_nan()).copied().collect();
    if valid.is_empty() {
        f64::NAN
    } else {
        valid.iter().product()
    }
}

// ============================================================================
// Pair-wise helper functions
// ============================================================================

fn cov_slices(left: ArrayView1<f64>, right: ArrayView1<f64>) -> f64 {
    let valid: Vec<(f64, f64)> = left
        .iter()
        .zip(right.iter())
        .filter(|(l, r)| !l.is_nan() && !r.is_nan())
        .map(|(&l, &r)| (l, r))
        .collect();

    if valid.len() < 2 {
        return f64::NAN;
    }

    let n = valid.len() as f64;
    let mean_x = valid.iter().map(|(x, _)| x).sum::<f64>() / n;
    let mean_y = valid.iter().map(|(_, y)| y).sum::<f64>() / n;

    valid
        .iter()
        .map(|(x, y)| (x - mean_x) * (y - mean_y))
        .sum::<f64>()
        / (n - 1.0)
}

fn corr_slices(left: ArrayView1<f64>, right: ArrayView1<f64>) -> f64 {
    let valid: Vec<(f64, f64)> = left
        .iter()
        .zip(right.iter())
        .filter(|(l, r)| !l.is_nan() && !r.is_nan())
        .map(|(&l, &r)| (l, r))
        .collect();

    if valid.len() < 2 {
        return f64::NAN;
    }

    let n = valid.len() as f64;
    let mean_x = valid.iter().map(|(x, _)| x).sum::<f64>() / n;
    let mean_y = valid.iter().map(|(_, y)| y).sum::<f64>() / n;

    let cov: f64 = valid
        .iter()
        .map(|(x, y)| (x - mean_x) * (y - mean_y))
        .sum::<f64>();

    let var_x: f64 = valid.iter().map(|(x, _)| (x - mean_x).powi(2)).sum();
    let var_y: f64 = valid.iter().map(|(_, y)| (y - mean_y).powi(2)).sum();

    let denom = (var_x * var_y).sqrt();
    if denom == 0.0 {
        f64::NAN
    } else {
        cov / denom
    }
}

// ============================================================================
// Cross-sectional helper functions
// ============================================================================

fn rank_cross_section(values: &[f64]) -> Vec<f64> {
    let mut indexed: Vec<(usize, f64)> = values
        .iter()
        .enumerate()
        .filter(|(_, v)| !v.is_nan())
        .map(|(i, &v)| (i, v))
        .collect();

    indexed.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

    let n = indexed.len() as f64;
    let mut result = vec![f64::NAN; values.len()];

    for (rank, (idx, _)) in indexed.into_iter().enumerate() {
        result[idx] = rank as f64 / (n - 1.0).max(1.0);
    }

    result
}

fn zscore_cross_section(values: &[f64]) -> Vec<f64> {
    let valid: Vec<f64> = values.iter().filter(|x| !x.is_nan()).copied().collect();
    if valid.len() < 2 {
        return vec![f64::NAN; values.len()];
    }

    let mean = valid.iter().sum::<f64>() / valid.len() as f64;
    let std =
        (valid.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (valid.len() - 1) as f64).sqrt();

    if std == 0.0 {
        return vec![f64::NAN; values.len()];
    }

    values.iter().map(|&v| (v - mean) / std).collect()
}

fn normalize_cross_section(values: &[f64]) -> Vec<f64> {
    let valid: Vec<f64> = values.iter().filter(|x| !x.is_nan()).copied().collect();
    if valid.is_empty() {
        return vec![f64::NAN; values.len()];
    }

    let min = valid.iter().fold(f64::INFINITY, |a, &b| a.min(b));
    let max = valid.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
    let range = max - min;

    if range == 0.0 {
        return vec![0.5; values.len()];
    }

    values.iter().map(|&v| (v - min) / range).collect()
}

// ============================================================================
// Convenience functions
// ============================================================================

/// Calculate rolling mean.
pub fn mean(data: ArrayView1<f64>, window: usize) -> Result<Array1<f64>> {
    RollingOperator::Mean(window).apply(data)
}

/// Calculate rolling sum.
pub fn sum(data: ArrayView1<f64>, window: usize) -> Result<Array1<f64>> {
    RollingOperator::Sum(window).apply(data)
}

/// Calculate rolling standard deviation.
pub fn std_dev(data: ArrayView1<f64>, window: usize) -> Result<Array1<f64>> {
    RollingOperator::Std(window).apply(data)
}

/// Calculate rolling variance.
pub fn var(data: ArrayView1<f64>, window: usize) -> Result<Array1<f64>> {
    RollingOperator::Var(window).apply(data)
}

/// Calculate exponential moving average.
pub fn ema(data: ArrayView1<f64>, window: usize) -> Result<Array1<f64>> {
    RollingOperator::EMA(window).apply(data)
}

/// Calculate weighted moving average.
pub fn wma(data: ArrayView1<f64>, window: usize) -> Result<Array1<f64>> {
    RollingOperator::WMA(window).apply(data)
}

/// Calculate rolling maximum.
pub fn max(data: ArrayView1<f64>, window: usize) -> Result<Array1<f64>> {
    RollingOperator::Max(window).apply(data)
}

/// Calculate rolling minimum.
pub fn min(data: ArrayView1<f64>, window: usize) -> Result<Array1<f64>> {
    RollingOperator::Min(window).apply(data)
}

/// Calculate rolling median.
pub fn median(data: ArrayView1<f64>, window: usize) -> Result<Array1<f64>> {
    RollingOperator::Med(window).apply(data)
}

/// Calculate rolling mean absolute deviation.
pub fn mad(data: ArrayView1<f64>, window: usize) -> Result<Array1<f64>> {
    RollingOperator::Mad(window).apply(data)
}

/// Calculate rolling count of non-NaN values.
pub fn count(data: ArrayView1<f64>, window: usize) -> Result<Array1<f64>> {
    RollingOperator::Count(window).apply(data)
}

/// Calculate rolling index of maximum.
pub fn idxmax(data: ArrayView1<f64>, window: usize) -> Result<Array1<f64>> {
    RollingOperator::IdxMax(window).apply(data)
}

/// Calculate rolling index of minimum.
pub fn idxmin(data: ArrayView1<f64>, window: usize) -> Result<Array1<f64>> {
    RollingOperator::IdxMin(window).apply(data)
}

/// Calculate rolling linear regression slope.
pub fn slope(data: ArrayView1<f64>, window: usize) -> Result<Array1<f64>> {
    RollingOperator::Slope(window).apply(data)
}

/// Calculate rolling R-squared.
pub fn rsquare(data: ArrayView1<f64>, window: usize) -> Result<Array1<f64>> {
    RollingOperator::Rsquare(window).apply(data)
}

/// Calculate rolling regression residual.
pub fn resi(data: ArrayView1<f64>, window: usize) -> Result<Array1<f64>> {
    RollingOperator::Resi(window).apply(data)
}

/// Calculate rolling quantile.
pub fn quantile(data: ArrayView1<f64>, window: usize, q: f64) -> Result<Array1<f64>> {
    RollingOperator::Quantile(window, q).apply(data)
}

/// Calculate rolling product.
pub fn prod(data: ArrayView1<f64>, window: usize) -> Result<Array1<f64>> {
    RollingOperator::Prod(window).apply(data)
}

/// Calculate rolling correlation between two series.
pub fn corr(left: ArrayView1<f64>, right: ArrayView1<f64>, window: usize) -> Result<Array1<f64>> {
    PairRollingOperator::Corr(window).apply_pair(left, right)
}

/// Calculate rolling covariance between two series.
pub fn cov(left: ArrayView1<f64>, right: ArrayView1<f64>, window: usize) -> Result<Array1<f64>> {
    PairRollingOperator::Cov(window).apply_pair(left, right)
}

/// Calculate cross-sectional rank.
pub fn rank(values: &[f64]) -> Vec<f64> {
    CrossSectionalOperator::Rank.apply_cross_section(values)
}

/// Calculate cross-sectional z-score.
pub fn zscore(values: &[f64]) -> Vec<f64> {
    CrossSectionalOperator::ZScore.apply_cross_section(values)
}

/// Calculate cross-sectional normalization.
pub fn normalize(values: &[f64]) -> Vec<f64> {
    CrossSectionalOperator::Normalize.apply_cross_section(values)
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use ndarray::arr1;

    #[test]
    fn test_rolling_mean() {
        let data = arr1(&[1.0, 2.0, 3.0, 4.0, 5.0]);
        let result = mean(data.view(), 3).unwrap();

        assert!(result[0].is_nan());
        assert!(result[1].is_nan());
        assert_relative_eq!(result[2], 2.0, epsilon = 1e-10);
        assert_relative_eq!(result[3], 3.0, epsilon = 1e-10);
        assert_relative_eq!(result[4], 4.0, epsilon = 1e-10);
    }

    #[test]
    fn test_rolling_std() {
        let data = arr1(&[1.0, 2.0, 3.0, 4.0, 5.0]);
        let result = std_dev(data.view(), 3).unwrap();

        assert!(result[0].is_nan());
        assert!(result[1].is_nan());
        assert_relative_eq!(result[2], 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_ema() {
        let data = arr1(&[1.0, 2.0, 3.0, 4.0, 5.0]);
        let result = ema(data.view(), 3).unwrap();

        assert_relative_eq!(result[0], 1.0, epsilon = 1e-10);
        // EMA should be between current value and previous EMA
        assert!(result[4] > result[3]);
    }

    #[test]
    fn test_median() {
        let data = arr1(&[1.0, 5.0, 2.0, 4.0, 3.0]);
        let result = median(data.view(), 3).unwrap();

        assert!(result[0].is_nan());
        assert!(result[1].is_nan());
        assert_relative_eq!(result[2], 2.0, epsilon = 1e-10); // median of [1, 5, 2] = 2
        assert_relative_eq!(result[3], 4.0, epsilon = 1e-10); // median of [5, 2, 4] = 4
        assert_relative_eq!(result[4], 3.0, epsilon = 1e-10); // median of [2, 4, 3] = 3
    }

    #[test]
    fn test_mad() {
        let data = arr1(&[1.0, 2.0, 3.0, 4.0, 5.0]);
        let result = mad(data.view(), 3).unwrap();

        assert!(result[0].is_nan());
        assert!(result[1].is_nan());
        // MAD of [1, 2, 3] with mean 2: |1-2| + |2-2| + |3-2| = 1 + 0 + 1 = 2/3
        assert_relative_eq!(result[2], 2.0 / 3.0, epsilon = 1e-10);
    }

    #[test]
    fn test_count() {
        let data = arr1(&[1.0, f64::NAN, 3.0, 4.0, 5.0]);
        let result = count(data.view(), 3).unwrap();

        assert!(result[0].is_nan());
        assert!(result[1].is_nan());
        assert_relative_eq!(result[2], 2.0, epsilon = 1e-10); // [1, NaN, 3] -> 2 valid
        assert_relative_eq!(result[3], 2.0, epsilon = 1e-10); // [NaN, 3, 4] -> 2 valid
        assert_relative_eq!(result[4], 3.0, epsilon = 1e-10); // [3, 4, 5] -> 3 valid
    }

    #[test]
    fn test_idxmax() {
        let data = arr1(&[1.0, 3.0, 2.0, 5.0, 4.0]);
        let result = idxmax(data.view(), 3).unwrap();

        assert!(result[0].is_nan());
        assert!(result[1].is_nan());
        assert_relative_eq!(result[2], 1.0, epsilon = 1e-10); // max of [1, 3, 2] is at index 1
        assert_relative_eq!(result[3], 2.0, epsilon = 1e-10); // max of [3, 2, 5] is at index 2
        assert_relative_eq!(result[4], 1.0, epsilon = 1e-10); // max of [2, 5, 4] is at index 1
    }

    #[test]
    fn test_idxmin() {
        let data = arr1(&[3.0, 1.0, 2.0, 0.0, 4.0]);
        let result = idxmin(data.view(), 3).unwrap();

        assert!(result[0].is_nan());
        assert!(result[1].is_nan());
        assert_relative_eq!(result[2], 1.0, epsilon = 1e-10); // min of [3, 1, 2] is at index 1
        assert_relative_eq!(result[3], 2.0, epsilon = 1e-10); // min of [1, 2, 0] is at index 2
        assert_relative_eq!(result[4], 1.0, epsilon = 1e-10); // min of [2, 0, 4] is at index 1
    }

    #[test]
    fn test_slope() {
        // Linear data: y = x
        let data = arr1(&[0.0, 1.0, 2.0, 3.0, 4.0]);
        let result = slope(data.view(), 3).unwrap();

        assert!(result[0].is_nan());
        assert!(result[1].is_nan());
        assert_relative_eq!(result[2], 1.0, epsilon = 1e-10);
        assert_relative_eq!(result[3], 1.0, epsilon = 1e-10);
        assert_relative_eq!(result[4], 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_rsquare() {
        // Perfect linear data
        let data = arr1(&[0.0, 1.0, 2.0, 3.0, 4.0]);
        let result = rsquare(data.view(), 3).unwrap();

        assert!(result[0].is_nan());
        assert!(result[1].is_nan());
        assert_relative_eq!(result[2], 1.0, epsilon = 1e-10);
        assert_relative_eq!(result[3], 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_quantile() {
        let data = arr1(&[1.0, 2.0, 3.0, 4.0, 5.0]);

        let q50 = quantile(data.view(), 5, 0.5).unwrap();
        assert_relative_eq!(q50[4], 3.0, epsilon = 1e-10); // median

        let q25 = quantile(data.view(), 5, 0.25).unwrap();
        assert_relative_eq!(q25[4], 2.0, epsilon = 1e-10);

        let q75 = quantile(data.view(), 5, 0.75).unwrap();
        assert_relative_eq!(q75[4], 4.0, epsilon = 1e-10);
    }

    #[test]
    fn test_prod() {
        let data = arr1(&[1.0, 2.0, 3.0, 4.0, 5.0]);
        let result = prod(data.view(), 3).unwrap();

        assert!(result[0].is_nan());
        assert!(result[1].is_nan());
        assert_relative_eq!(result[2], 6.0, epsilon = 1e-10); // 1 * 2 * 3
        assert_relative_eq!(result[3], 24.0, epsilon = 1e-10); // 2 * 3 * 4
        assert_relative_eq!(result[4], 60.0, epsilon = 1e-10); // 3 * 4 * 5
    }

    #[test]
    fn test_corr() {
        let x = arr1(&[1.0, 2.0, 3.0, 4.0, 5.0]);
        let y = arr1(&[2.0, 4.0, 6.0, 8.0, 10.0]); // Perfect correlation
        let result = corr(x.view(), y.view(), 3).unwrap();

        assert!(result[0].is_nan());
        assert!(result[1].is_nan());
        assert_relative_eq!(result[2], 1.0, epsilon = 1e-10);
        assert_relative_eq!(result[3], 1.0, epsilon = 1e-10);
        assert_relative_eq!(result[4], 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_corr_negative() {
        let x = arr1(&[1.0, 2.0, 3.0, 4.0, 5.0]);
        let y = arr1(&[5.0, 4.0, 3.0, 2.0, 1.0]); // Perfect negative correlation
        let result = corr(x.view(), y.view(), 3).unwrap();

        assert!(result[0].is_nan());
        assert!(result[1].is_nan());
        assert_relative_eq!(result[2], -1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_cov() {
        let x = arr1(&[1.0, 2.0, 3.0, 4.0, 5.0]);
        let y = arr1(&[2.0, 4.0, 6.0, 8.0, 10.0]);
        let result = cov(x.view(), y.view(), 3).unwrap();

        assert!(result[0].is_nan());
        assert!(result[1].is_nan());
        // Cov(x, 2x) = 2 * Var(x)
        assert_relative_eq!(result[2], 2.0, epsilon = 1e-10);
    }

    #[test]
    fn test_time_ref() {
        let data = arr1(&[1.0, 2.0, 3.0, 4.0, 5.0]);
        let result = TimeOperator::Ref(-2).apply(data.view()).unwrap();

        assert!(result[0].is_nan());
        assert!(result[1].is_nan());
        assert_relative_eq!(result[2], 1.0, epsilon = 1e-10);
        assert_relative_eq!(result[3], 2.0, epsilon = 1e-10);
        assert_relative_eq!(result[4], 3.0, epsilon = 1e-10);
    }

    #[test]
    fn test_time_delta() {
        let data = arr1(&[1.0, 2.0, 3.0, 4.0, 5.0]);
        let result = TimeOperator::Delta(-2).apply(data.view()).unwrap();

        assert!(result[0].is_nan());
        assert!(result[1].is_nan());
        assert_relative_eq!(result[2], 2.0, epsilon = 1e-10); // 3 - 1
        assert_relative_eq!(result[3], 2.0, epsilon = 1e-10); // 4 - 2
        assert_relative_eq!(result[4], 2.0, epsilon = 1e-10); // 5 - 3
    }

    #[test]
    fn test_pct_change() {
        let data = arr1(&[100.0, 110.0, 121.0, 133.1, 146.41]);
        let result = TimeOperator::PctChange(-1).apply(data.view()).unwrap();

        assert!(result[0].is_nan());
        assert_relative_eq!(result[1], 0.1, epsilon = 1e-10); // 10% increase
        assert_relative_eq!(result[2], 0.1, epsilon = 1e-10); // 10% increase
    }

    #[test]
    fn test_cross_section_rank() {
        let values = vec![10.0, 30.0, 20.0, 40.0];
        let result = rank(&values);

        assert_relative_eq!(result[0], 0.0, epsilon = 1e-10); // lowest
        assert_relative_eq!(result[3], 1.0, epsilon = 1e-10); // highest
    }

    #[test]
    fn test_cross_section_zscore() {
        let values = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let result = zscore(&values);

        // Mean should be ~0 for z-scores
        let mean_val: f64 = result.iter().sum::<f64>() / result.len() as f64;
        assert_relative_eq!(mean_val, 0.0, epsilon = 1e-10);
    }

    #[test]
    fn test_with_nan() {
        let data = arr1(&[1.0, f64::NAN, 3.0, 4.0, 5.0]);
        let result = mean(data.view(), 3).unwrap();

        // Should handle NaN gracefully
        assert!(result[0].is_nan());
        assert!(result[1].is_nan());
    }

    #[test]
    fn test_skew() {
        // Uniform data should have skew near 0
        let data = arr1(&[1.0, 2.0, 3.0, 4.0, 5.0]);
        let result = RollingOperator::Skew(5).apply(data.view()).unwrap();

        assert_relative_eq!(result[4], 0.0, epsilon = 0.1);
    }

    #[test]
    fn test_kurt() {
        // Uniform-ish data should have negative excess kurtosis
        let data = arr1(&[1.0, 2.0, 3.0, 4.0, 5.0]);
        let result = RollingOperator::Kurt(5).apply(data.view()).unwrap();

        // Excess kurtosis for uniform is about -1.2
        assert!(result[4] < 0.0);
    }
}
