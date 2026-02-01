//! Backtesting engine for qlib.
//!
//! This crate provides:
//! - Simulated exchange for order execution
//! - Commission and slippage models
//! - Backtest engine orchestrating the simulation
//! - Performance metrics and reporting

mod commission;
mod engine;
mod exchange;
mod metrics;
mod report;

pub use commission::{
    CommissionModel, FixedCommission, PercentCommission, TieredCommission, ZeroCommission,
};
pub use engine::{BacktestConfig, BacktestEngine, BacktestResult};
pub use exchange::{ExchangeConfig, SimulatedExchange, SlippageModel};
pub use metrics::{
    calculate_alpha, calculate_beta, calculate_max_drawdown, calculate_sharpe, calculate_sortino,
    PerformanceMetrics,
};
pub use report::{BacktestReport, ReportConfig};
