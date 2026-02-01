//! Error types for qlib.

use thiserror::Error;

/// Main error type for qlib operations.
#[derive(Error, Debug)]
pub enum Error {
    #[error("Invalid instrument: {0}")]
    InvalidInstrument(String),

    #[error("Invalid frequency: {0}")]
    InvalidFrequency(String),

    #[error("Invalid date/time: {0}")]
    InvalidDateTime(String),

    #[error("Data not found: {0}")]
    DataNotFound(String),

    #[error("Data provider error: {0}")]
    DataProvider(String),

    #[error("Parse error: {0}")]
    Parse(String),

    #[error("Expression evaluation error: {0}")]
    Expression(String),

    #[error("Model error: {0}")]
    Model(String),

    #[error("Strategy error: {0}")]
    Strategy(String),

    #[error("Portfolio error: {0}")]
    Portfolio(String),

    #[error("Backtest error: {0}")]
    Backtest(String),

    #[error("Configuration error: {0}")]
    Config(String),

    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    #[error("Serialization error: {0}")]
    Serialization(String),

    #[error("Calendar error: {0}")]
    Calendar(String),

    #[error("Insufficient data: {0}")]
    InsufficientData(String),

    #[error("Invalid parameter: {0}")]
    InvalidParameter(String),

    #[error("Not implemented: {0}")]
    NotImplemented(String),
}

/// Result type alias using qlib's Error.
pub type Result<T> = std::result::Result<T, Error>;
