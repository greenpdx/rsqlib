//! Signal generation from model predictions.

use qlib_core::{Instrument, Result, TradingDate};
use qlib_model::ModelOutput;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Signal type indicating trade direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SignalType {
    /// Strong buy signal.
    StrongBuy,
    /// Buy signal.
    Buy,
    /// Hold / neutral signal.
    Hold,
    /// Sell signal.
    Sell,
    /// Strong sell signal.
    StrongSell,
}

impl SignalType {
    /// Convert to a numeric score (-2 to +2).
    pub fn to_score(&self) -> i32 {
        match self {
            SignalType::StrongBuy => 2,
            SignalType::Buy => 1,
            SignalType::Hold => 0,
            SignalType::Sell => -1,
            SignalType::StrongSell => -2,
        }
    }

    /// Create from a numeric score.
    pub fn from_score(score: f64) -> Self {
        if score > 1.5 {
            SignalType::StrongBuy
        } else if score > 0.5 {
            SignalType::Buy
        } else if score > -0.5 {
            SignalType::Hold
        } else if score > -1.5 {
            SignalType::Sell
        } else {
            SignalType::StrongSell
        }
    }

    /// Check if this is a buy signal.
    pub fn is_buy(&self) -> bool {
        matches!(self, SignalType::StrongBuy | SignalType::Buy)
    }

    /// Check if this is a sell signal.
    pub fn is_sell(&self) -> bool {
        matches!(self, SignalType::StrongSell | SignalType::Sell)
    }
}

impl std::fmt::Display for SignalType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SignalType::StrongBuy => write!(f, "Strong Buy"),
            SignalType::Buy => write!(f, "Buy"),
            SignalType::Hold => write!(f, "Hold"),
            SignalType::Sell => write!(f, "Sell"),
            SignalType::StrongSell => write!(f, "Strong Sell"),
        }
    }
}

/// A trading signal for a specific instrument.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Signal {
    /// Date of the signal.
    pub date: TradingDate,
    /// Target instrument.
    pub instrument: Instrument,
    /// Signal type.
    pub signal_type: SignalType,
    /// Raw prediction score.
    pub score: f64,
    /// Target weight (for portfolio allocation).
    pub target_weight: f64,
    /// Confidence level (0-1).
    pub confidence: f64,
}

impl Signal {
    /// Create a new signal.
    pub fn new(
        date: TradingDate,
        instrument: Instrument,
        signal_type: SignalType,
        score: f64,
    ) -> Self {
        Signal {
            date,
            instrument,
            signal_type,
            score,
            target_weight: 0.0,
            confidence: 1.0,
        }
    }

    /// Set the target weight.
    pub fn with_weight(mut self, weight: f64) -> Self {
        self.target_weight = weight;
        self
    }

    /// Set the confidence level.
    pub fn with_confidence(mut self, confidence: f64) -> Self {
        self.confidence = confidence.clamp(0.0, 1.0);
        self
    }
}

/// Signal generator configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SignalGeneratorConfig {
    /// Upper threshold for buy signals.
    pub buy_threshold: f64,
    /// Lower threshold for sell signals.
    pub sell_threshold: f64,
    /// Whether to use ranks instead of raw scores.
    pub use_rank: bool,
    /// Whether to normalize scores.
    pub normalize: bool,
}

impl Default for SignalGeneratorConfig {
    fn default() -> Self {
        SignalGeneratorConfig {
            buy_threshold: 0.5,
            sell_threshold: -0.5,
            use_rank: true,
            normalize: true,
        }
    }
}

/// Generates trading signals from model predictions.
pub struct SignalGenerator {
    config: SignalGeneratorConfig,
}

impl SignalGenerator {
    /// Create a new signal generator.
    pub fn new(config: SignalGeneratorConfig) -> Self {
        SignalGenerator { config }
    }

    /// Create with default configuration.
    pub fn default_config() -> Self {
        Self::new(SignalGeneratorConfig::default())
    }

    /// Generate signals from model output.
    pub fn generate(&self, output: &ModelOutput) -> Result<Vec<Signal>> {
        let by_date = output.by_date();
        let mut signals = Vec::new();

        for (date, instrument_scores) in by_date {
            let date_signals = self.generate_for_date(date, &instrument_scores);
            signals.extend(date_signals);
        }

        Ok(signals)
    }

    /// Generate signals for a single date.
    fn generate_for_date(&self, date: TradingDate, scores: &[(Instrument, f64)]) -> Vec<Signal> {
        if scores.is_empty() {
            return Vec::new();
        }

        let processed_scores = if self.config.use_rank {
            self.rank_scores(scores)
        } else if self.config.normalize {
            self.normalize_scores(scores)
        } else {
            scores.to_vec()
        };

        processed_scores
            .into_iter()
            .map(|(instrument, score)| {
                let signal_type = if score > self.config.buy_threshold {
                    if score > self.config.buy_threshold * 1.5 {
                        SignalType::StrongBuy
                    } else {
                        SignalType::Buy
                    }
                } else if score < self.config.sell_threshold {
                    if score < self.config.sell_threshold * 1.5 {
                        SignalType::StrongSell
                    } else {
                        SignalType::Sell
                    }
                } else {
                    SignalType::Hold
                };

                Signal::new(date, instrument, signal_type, score)
            })
            .collect()
    }

    /// Convert raw scores to ranks (0-1 scale).
    fn rank_scores(&self, scores: &[(Instrument, f64)]) -> Vec<(Instrument, f64)> {
        let n = scores.len();
        if n == 0 {
            return Vec::new();
        }

        // Sort by score
        let mut indexed: Vec<(usize, &(Instrument, f64))> = scores.iter().enumerate().collect();
        indexed.sort_by(|a, b| {
            a.1 .1
                .partial_cmp(&b.1 .1)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        // Assign ranks
        let mut result: Vec<(Instrument, f64)> =
            vec![(Instrument::new("", qlib_core::Exchange::UNKNOWN), 0.0); n];
        for (rank, (orig_idx, (inst, _))) in indexed.into_iter().enumerate() {
            let rank_normalized = if n > 1 {
                rank as f64 / (n - 1) as f64
            } else {
                0.5
            };
            // Scale to -1 to 1 range
            result[orig_idx] = (inst.clone(), rank_normalized * 2.0 - 1.0);
        }

        result
    }

    /// Normalize scores using z-score.
    fn normalize_scores(&self, scores: &[(Instrument, f64)]) -> Vec<(Instrument, f64)> {
        if scores.is_empty() {
            return Vec::new();
        }

        let values: Vec<f64> = scores.iter().map(|(_, s)| *s).collect();
        let n = values.len() as f64;
        let mean = values.iter().sum::<f64>() / n;
        let std = (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n).sqrt();

        if std == 0.0 {
            return scores.iter().map(|(i, _)| (i.clone(), 0.0)).collect();
        }

        scores
            .iter()
            .map(|(inst, score)| (inst.clone(), (score - mean) / std))
            .collect()
    }

    /// Generate signals with target weights.
    pub fn generate_with_weights(
        &self,
        output: &ModelOutput,
        max_holdings: usize,
    ) -> Result<Vec<Signal>> {
        let by_date = output.by_date();
        let mut signals = Vec::new();

        for (date, instrument_scores) in by_date {
            let mut date_signals = self.generate_for_date(date, &instrument_scores);

            // Sort by score descending
            date_signals.sort_by(|a, b| {
                b.score
                    .partial_cmp(&a.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });

            // Assign weights to top K
            let n_buy = date_signals
                .iter()
                .filter(|s| s.signal_type.is_buy())
                .count()
                .min(max_holdings);

            let weight_per_stock = if n_buy > 0 { 1.0 / n_buy as f64 } else { 0.0 };

            for (i, signal) in date_signals.iter_mut().enumerate() {
                if signal.signal_type.is_buy() && i < max_holdings {
                    signal.target_weight = weight_per_stock;
                }
            }

            signals.extend(date_signals);
        }

        Ok(signals)
    }
}

/// Group signals by date.
pub fn group_signals_by_date(signals: &[Signal]) -> HashMap<TradingDate, Vec<Signal>> {
    let mut grouped: HashMap<TradingDate, Vec<Signal>> = HashMap::new();
    for signal in signals {
        grouped.entry(signal.date).or_default().push(signal.clone());
    }
    grouped
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array1;
    use qlib_core::Exchange;

    #[test]
    fn test_signal_type() {
        assert!(SignalType::Buy.is_buy());
        assert!(SignalType::StrongBuy.is_buy());
        assert!(!SignalType::Hold.is_buy());
        assert!(SignalType::Sell.is_sell());
    }

    #[test]
    fn test_signal_generation() {
        let predictions = Array1::from_vec(vec![0.8, 0.3, -0.5, 0.1]);
        let dates = vec![TradingDate::new(2024, 1, 2).unwrap(); 4];
        let instruments = vec![
            Instrument::new("AAPL", Exchange::NASDAQ),
            Instrument::new("MSFT", Exchange::NASDAQ),
            Instrument::new("GOOGL", Exchange::NASDAQ),
            Instrument::new("AMZN", Exchange::NASDAQ),
        ];

        let output = ModelOutput::new(predictions, dates, instruments);
        let generator = SignalGenerator::default_config();
        let signals = generator.generate(&output).unwrap();

        assert_eq!(signals.len(), 4);
    }

    #[test]
    fn test_rank_scores() {
        let generator = SignalGenerator::default_config();
        let scores = vec![
            (Instrument::new("A", Exchange::NASDAQ), 10.0),
            (Instrument::new("B", Exchange::NASDAQ), 5.0),
            (Instrument::new("C", Exchange::NASDAQ), 15.0),
        ];

        let ranked = generator.rank_scores(&scores);

        // C has highest score, should have rank 1 (normalized to 1.0)
        // B has lowest score, should have rank 0 (normalized to -1.0)
        assert!(ranked[2].1 > ranked[0].1); // C > A
        assert!(ranked[0].1 > ranked[1].1); // A > B
    }
}
