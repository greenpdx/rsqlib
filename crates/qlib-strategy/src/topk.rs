//! TopK strategy implementation.

use qlib_core::{Instrument, Result, TradingDate};
use qlib_model::ModelOutput;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use crate::signal::{Signal, SignalGenerator, SignalGeneratorConfig};
use crate::strategy::{compute_rebalance_trades, Strategy, StrategyConfig, StrategyOutput};

/// Configuration for TopK strategy.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TopKConfig {
    /// Number of top stocks to hold.
    pub k: usize,
    /// Whether to use equal weighting.
    pub equal_weight: bool,
    /// Rebalance threshold (minimum weight change to trigger trade).
    pub rebalance_threshold: f64,
    /// Holding period (days before considering rebalance).
    pub holding_period: usize,
    /// Whether to long only or also short bottom K.
    pub long_only: bool,
    /// Number of bottom stocks to short (if long_only is false).
    pub short_k: usize,
}

impl Default for TopKConfig {
    fn default() -> Self {
        TopKConfig {
            k: 50,
            equal_weight: true,
            rebalance_threshold: 0.01,
            holding_period: 1,
            long_only: true,
            short_k: 0,
        }
    }
}

impl TopKConfig {
    /// Create a TopK config with specified K.
    pub fn with_k(k: usize) -> Self {
        TopKConfig {
            k,
            ..Default::default()
        }
    }
}

/// TopK strategy: buy top K stocks by prediction score.
pub struct TopKStrategy {
    config: StrategyConfig,
    topk_config: TopKConfig,
    #[allow(dead_code)]
    signal_generator: SignalGenerator,
}

impl TopKStrategy {
    /// Create a new TopK strategy.
    pub fn new(config: StrategyConfig, topk_config: TopKConfig) -> Self {
        let signal_config = SignalGeneratorConfig {
            use_rank: true,
            normalize: true,
            buy_threshold: 0.5,
            sell_threshold: -0.5,
        };

        TopKStrategy {
            config,
            topk_config,
            signal_generator: SignalGenerator::new(signal_config),
        }
    }

    /// Create with default configuration.
    pub fn default_config(k: usize) -> Self {
        Self::new(
            StrategyConfig {
                name: format!("TopK_{k}"),
                max_holdings: k,
                ..Default::default()
            },
            TopKConfig::with_k(k),
        )
    }

    /// Compute target weights from scores for a single date.
    fn compute_target_weights(&self, scores: &[(Instrument, f64)]) -> HashMap<Instrument, f64> {
        let mut sorted_scores: Vec<_> = scores
            .iter()
            .filter(|(_, s)| !s.is_nan())
            .cloned()
            .collect();

        // Sort descending by score
        sorted_scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let mut weights = HashMap::new();
        let k = self.topk_config.k.min(sorted_scores.len());

        if k == 0 {
            return weights;
        }

        // Long positions (top K)
        let long_weight = if self.topk_config.equal_weight {
            1.0 / k as f64
        } else {
            // Score-weighted
            let total_score: f64 = sorted_scores[..k].iter().map(|(_, s)| s.max(0.0)).sum();
            if total_score > 0.0 {
                1.0 / total_score
            } else {
                1.0 / k as f64
            }
        };

        for (inst, score) in sorted_scores.iter().take(k) {
            let weight = if self.topk_config.equal_weight {
                long_weight
            } else {
                score.max(0.0) * long_weight
            };
            weights.insert(inst.clone(), weight);
        }

        // Short positions (bottom K) if not long-only
        if !self.topk_config.long_only && self.topk_config.short_k > 0 {
            let short_k = self
                .topk_config
                .short_k
                .min(sorted_scores.len().saturating_sub(k));
            let short_weight = 1.0 / short_k as f64;

            for (inst, _) in sorted_scores.iter().rev().take(short_k) {
                weights.insert(inst.clone(), -short_weight);
            }
        }

        weights
    }
}

impl Strategy for TopKStrategy {
    fn name(&self) -> &str {
        &self.config.name
    }

    fn generate_decisions(
        &self,
        predictions: &ModelOutput,
        current_holdings: &HashMap<Instrument, f64>,
    ) -> Result<StrategyOutput> {
        let mut output = StrategyOutput::new();
        let by_date = predictions.by_date();

        for (date, scores) in by_date {
            let target_weights = self.compute_target_weights(&scores);

            // Convert current holdings to weights
            let current_weights: HashMap<Instrument, f64> = current_holdings
                .iter()
                .map(|(inst, &qty)| (inst.clone(), qty))
                .collect();

            // Compute required trades
            let decisions = compute_rebalance_trades(
                date,
                &current_weights,
                &target_weights,
                self.topk_config.rebalance_threshold,
            );

            for decision in decisions {
                output.add_decision(decision);
            }

            output.set_target_weights(date, target_weights);
        }

        Ok(output)
    }

    fn generate_from_signals(
        &self,
        signals: &[Signal],
        current_holdings: &HashMap<Instrument, f64>,
    ) -> Result<StrategyOutput> {
        let mut output = StrategyOutput::new();

        // Group signals by date
        let mut by_date: HashMap<TradingDate, Vec<&Signal>> = HashMap::new();
        for signal in signals {
            by_date.entry(signal.date).or_default().push(signal);
        }

        for (date, signals) in by_date {
            // Convert signals to scores
            let scores: Vec<(Instrument, f64)> = signals
                .iter()
                .map(|s| (s.instrument.clone(), s.score))
                .collect();

            let target_weights = self.compute_target_weights(&scores);

            // Convert current holdings to weights
            let current_weights: HashMap<Instrument, f64> = current_holdings
                .iter()
                .map(|(inst, &qty)| (inst.clone(), qty))
                .collect();

            let decisions = compute_rebalance_trades(
                date,
                &current_weights,
                &target_weights,
                self.topk_config.rebalance_threshold,
            );

            for decision in decisions {
                output.add_decision(decision);
            }

            output.set_target_weights(date, target_weights);
        }

        Ok(output)
    }

    fn config(&self) -> &StrategyConfig {
        &self.config
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array1;
    use qlib_core::Exchange;

    #[test]
    fn test_topk_target_weights() {
        let strategy = TopKStrategy::default_config(2);

        let scores = vec![
            (Instrument::new("AAPL", Exchange::NASDAQ), 0.8),
            (Instrument::new("MSFT", Exchange::NASDAQ), 0.6),
            (Instrument::new("GOOGL", Exchange::NASDAQ), 0.4),
            (Instrument::new("AMZN", Exchange::NASDAQ), 0.2),
        ];

        let weights = strategy.compute_target_weights(&scores);

        // Top 2 should be AAPL and MSFT with equal weights
        assert_eq!(weights.len(), 2);
        assert!(weights.contains_key(&Instrument::new("AAPL", Exchange::NASDAQ)));
        assert!(weights.contains_key(&Instrument::new("MSFT", Exchange::NASDAQ)));

        // Equal weight = 0.5 each
        let aapl_weight = weights
            .get(&Instrument::new("AAPL", Exchange::NASDAQ))
            .unwrap();
        assert!((aapl_weight - 0.5).abs() < 0.01);
    }

    #[test]
    fn test_topk_generate_decisions() {
        let strategy = TopKStrategy::default_config(2);

        let predictions = Array1::from_vec(vec![0.8, 0.6, 0.4, 0.2]);
        let dates = vec![TradingDate::new(2024, 1, 15).unwrap(); 4];
        let instruments = vec![
            Instrument::new("AAPL", Exchange::NASDAQ),
            Instrument::new("MSFT", Exchange::NASDAQ),
            Instrument::new("GOOGL", Exchange::NASDAQ),
            Instrument::new("AMZN", Exchange::NASDAQ),
        ];

        let output = ModelOutput::new(predictions, dates, instruments);
        let current_holdings = HashMap::new();

        let result = strategy
            .generate_decisions(&output, &current_holdings)
            .unwrap();

        // Should have 2 buy decisions for AAPL and MSFT
        assert_eq!(result.total_decisions(), 2);
    }

    #[test]
    fn test_topk_rebalance() {
        let strategy = TopKStrategy::default_config(2);

        let predictions = Array1::from_vec(vec![0.8, 0.6, 0.9, 0.2]); // GOOGL now top
        let dates = vec![TradingDate::new(2024, 1, 16).unwrap(); 4];
        let instruments = vec![
            Instrument::new("AAPL", Exchange::NASDAQ),
            Instrument::new("MSFT", Exchange::NASDAQ),
            Instrument::new("GOOGL", Exchange::NASDAQ),
            Instrument::new("AMZN", Exchange::NASDAQ),
        ];

        let output = ModelOutput::new(predictions, dates, instruments);

        // Currently holding AAPL and MSFT
        let mut current_holdings = HashMap::new();
        current_holdings.insert(Instrument::new("AAPL", Exchange::NASDAQ), 0.5);
        current_holdings.insert(Instrument::new("MSFT", Exchange::NASDAQ), 0.5);

        let result = strategy
            .generate_decisions(&output, &current_holdings)
            .unwrap();

        // Should sell MSFT and buy GOOGL
        assert!(result.total_decisions() >= 2);
    }
}
