//! Qlib - AI-oriented quantitative investment platform.
//!
//! Qlib provides end-to-end infrastructure for quantitative investment research:
//!
//! - **Data Management**: Efficient storage and retrieval of market data
//! - **Feature Engineering**: Expression DSL for alpha factor calculation
//! - **ML Models**: Framework for training and inference
//! - **Strategies**: Trading strategy implementations
//! - **Backtesting**: Simulation engine with realistic execution
//!
//! # Quick Start
//!
//! ```no_run
//! use qlib::prelude::*;
//!
//! // Create a backtest configuration
//! let config = BacktestConfig::new(
//!     1_000_000.0,  // Initial capital
//!     TradingDate::new(2023, 1, 1).unwrap(),
//!     TradingDate::new(2023, 12, 31).unwrap(),
//! );
//!
//! // Set up a TopK strategy
//! let strategy = TopKStrategy::default_config(50);
//!
//! // Run backtest (after loading data)
//! // let result = engine.run(&strategy)?;
//! ```
//!
//! # Crate Organization
//!
//! - `qlib_core`: Core types (Instrument, Frequency, DateTime, errors)
//! - `qlib_data`: Data layer (storage, calendars, feature providers)
//! - `qlib_expr`: Expression DSL for alpha factors
//! - `qlib_model`: ML model framework
//! - `qlib_strategy`: Trading strategies
//! - `qlib_portfolio`: Portfolio and account management
//! - `qlib_backtest`: Backtesting engine

pub mod config;

// Re-export sub-crates
pub use qlib_backtest as backtest;
pub use qlib_core as core;
pub use qlib_data as data;
pub use qlib_expr as expr;
pub use qlib_model as model;
pub use qlib_portfolio as portfolio;
pub use qlib_strategy as strategy;

/// Prelude module with commonly used types.
pub mod prelude {
    // Core types
    pub use qlib_core::{
        Error, Exchange, Frequency, Instrument, InstrumentType, Price, Quantity, Result, Side,
        TradingDate, TradingDateTime, TradingTime, Volume,
    };

    // Data layer
    pub use qlib_data::{
        CacheConfig, Calendar, CalendarProvider, CsvStorage, DataCache, DataField, FeatureConfig,
        FeatureProvider, InstrumentFilter, InstrumentProvider, MarketHours, ParquetStorage,
        QlibBinaryStorage, Storage, StorageBackend,
    };

    // Expression DSL
    pub use qlib_expr::{parse_expr, BinaryOp, EvalContext, Expr, ExprEvaluator, UnaryOp};

    // Model framework
    pub use qlib_model::{
        BaseModel, Dataset, DatasetBuilder, DatasetConfig, FillnaProcessor, LinearModel, Model,
        ModelConfig, ModelOutput, NormalizationProcessor, PredictionResult, Processor,
        ProcessorChain, SplitConfig, TrainableModel,
    };

    // Strategy
    pub use qlib_strategy::{
        Signal, SignalGenerator, SignalType, Strategy, StrategyConfig, StrategyOutput, TopKConfig,
        TopKStrategy, TradeDecision,
    };

    // Portfolio
    pub use qlib_portfolio::{
        Account, AccountConfig, AccountState, ExecutedOrder, Order, OrderId, OrderStatus,
        OrderType, Portfolio, PortfolioMetrics, PortfolioState, Position, PositionSide,
    };

    // Backtest
    pub use qlib_backtest::{
        BacktestConfig, BacktestEngine, BacktestReport, BacktestResult, CommissionModel,
        ExchangeConfig, FixedCommission, PercentCommission, PerformanceMetrics, SimulatedExchange,
        SlippageModel,
    };
}

/// Initialize the qlib library with logging.
pub fn init() {
    use tracing_subscriber::{fmt, prelude::*, EnvFilter};

    tracing_subscriber::registry()
        .with(fmt::layer())
        .with(EnvFilter::from_default_env().add_directive("qlib=info".parse().unwrap()))
        .init();
}

/// Get the library version.
pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}
