# RSQLib

An AI-oriented quantitative investment platform written in Rust, providing end-to-end infrastructure for algorithmic trading research and backtesting.

## Features

- **High Performance**: Built with Rust for speed and safety, leveraging Polars for data processing and Rayon for parallelism
- **Expression DSL**: Define alpha factors using a powerful expression language (e.g., `Mean($close, 5) / Std($close, 20)`)
- **Pluggable Storage**: Support for CSV, Parquet, and custom binary formats with trait-based extensibility
- **ML Integration**: Model training and inference framework with preprocessing pipelines
- **Realistic Backtesting**: Simulated exchange with slippage models, configurable commissions, and margin handling
- **Precise Calculations**: Uses decimal arithmetic for financial precision

## Architecture

RSQLib is organized as a Cargo workspace with 8 interconnected crates:

| Crate | Description |
|-------|-------------|
| `qlib-core` | Core types (Price, Quantity, Instrument, TradingDate, etc.) |
| `qlib-data` | Data management with storage backends, calendars, and caching |
| `qlib-expr` | Expression DSL parser and evaluator for alpha factors |
| `qlib-model` | ML framework with model traits and data processors |
| `qlib-strategy` | Trading strategy framework with TopK implementation |
| `qlib-portfolio` | Portfolio and position management with accounting |
| `qlib-backtest` | Backtesting engine with simulated exchange |
| `qlib` | Main facade, CLI, and unified API |

## Installation

Add RSQLib to your `Cargo.toml`:

```toml
[dependencies]
rsqlib = { git = "https://github.com/yourusername/rsqlib" }
```

Or clone and build from source:

```bash
git clone https://github.com/yourusername/rsqlib.git
cd rsqlib
cargo build --release
```

## Quick Start

```rust
use qlib::prelude::*;

// Define an alpha factor using the expression DSL
let expr = "Mean($close, 5) / Std($close, 20)";

// Create a TopK strategy
let strategy = TopKStrategy::new(TopKStrategyConfig {
    top_k: 10,
    rebalance_threshold: 0.1,
    ..Default::default()
});

// Run a backtest
let engine = BacktestEngine::new(config);
let report = engine.run(strategy, data)?;

println!("Sharpe Ratio: {:.2}", report.metrics.sharpe_ratio);
```

## CLI Usage

RSQLib includes a command-line interface:

```bash
# Initialize a new project
rsqlib init my-strategy

# Run a backtest
rsqlib backtest --config config.yaml

# Generate configuration templates
rsqlib gen-config

# Display system information
rsqlib info
```

## Expression DSL

The expression DSL supports a wide range of operators for factor calculation:

### Rolling Operators
- `Mean($close, 5)` - Rolling mean
- `Sum($volume, 10)` - Rolling sum
- `Std($returns, 20)` - Rolling standard deviation
- `EMA($close, 12)` - Exponential moving average
- `Min($low, 5)`, `Max($high, 5)` - Rolling min/max

### Statistical Operators
- `Corr($close, $volume, 20)` - Rolling correlation
- `Cov($x, $y, 20)` - Rolling covariance
- `Rank($close)` - Cross-sectional rank
- `Zscore($close, 20)` - Z-score normalization

### Time-Based Operators
- `Ref($close, 1)` - Reference past values
- `Delta($close, 5)` - Time difference

### Binary Operations
- Arithmetic: `+`, `-`, `*`, `/`, `%`
- Comparison: `>`, `<`, `>=`, `<=`, `==`, `!=`
- Logical: `&&`, `||`

## Data Processors

Built-in processors for feature engineering:

- `NormalizationProcessor` - Z-score or Min-Max normalization
- `FillnaProcessor` - Missing value handling
- `DropnaProcessor` - Remove rows with NaN
- `CSRankProcessor` - Cross-sectional ranking
- `ClipProcessor` - Value clipping
- `ProcessorChain` - Pipeline composition

## Commission Models

Configurable commission structures for realistic simulation:

- `ZeroCommission` - No transaction costs
- `FixedCommission` - Fixed fee per trade
- `PercentCommission` - Percentage-based fees
- `TieredCommission` - Volume-based tiers

## Dependencies

Key dependencies include:

- [Polars](https://pola.rs/) - Fast DataFrame operations
- [ndarray](https://docs.rs/ndarray) - N-dimensional arrays
- [rust_decimal](https://docs.rs/rust_decimal) - Precise decimal arithmetic
- [Pest](https://pest.rs/) - PEG parser for expression DSL
- [Tokio](https://tokio.rs/) - Async runtime
- [Moka](https://docs.rs/moka) - Concurrent caching

## License

MIT License

## Contributing

Contributions are welcome! Please feel free to submit issues and pull requests.
