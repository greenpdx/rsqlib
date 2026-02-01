//! Strategy framework for qlib.
//!
//! This crate provides:
//! - Strategy traits for implementing trading strategies
//! - Signal generation from model predictions
//! - Common strategy implementations (TopK, WeightedScore)

mod signal;
mod strategy;
mod topk;

pub use signal::{group_signals_by_date, Signal, SignalGenerator, SignalType};
pub use strategy::{
    compute_rebalance_trades, Strategy, StrategyConfig, StrategyOutput, TradeDecision,
};
pub use topk::{TopKConfig, TopKStrategy};
