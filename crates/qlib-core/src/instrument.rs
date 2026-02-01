//! Instrument (stock/asset) definitions.

use serde::{Deserialize, Serialize};
use std::fmt;
use std::str::FromStr;

use crate::error::{Error, Result};

/// Stock exchange identifiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
#[derive(Default)]
pub enum Exchange {
    /// New York Stock Exchange
    NYSE,
    /// NASDAQ
    NASDAQ,
    /// Shanghai Stock Exchange
    SSE,
    /// Shenzhen Stock Exchange
    SZSE,
    /// Hong Kong Stock Exchange
    HKEX,
    /// Tokyo Stock Exchange
    TSE,
    /// London Stock Exchange
    LSE,
    /// Generic/Unknown exchange
    #[default]
    UNKNOWN,
}

impl Exchange {
    /// Get the exchange suffix used in instrument codes.
    pub fn suffix(&self) -> &'static str {
        match self {
            Exchange::NYSE => "NYSE",
            Exchange::NASDAQ => "NASDAQ",
            Exchange::SSE => "SH",
            Exchange::SZSE => "SZ",
            Exchange::HKEX => "HK",
            Exchange::TSE => "T",
            Exchange::LSE => "L",
            Exchange::UNKNOWN => "",
        }
    }

    /// Get the country/region for this exchange.
    pub fn region(&self) -> &'static str {
        match self {
            Exchange::NYSE | Exchange::NASDAQ => "US",
            Exchange::SSE | Exchange::SZSE => "CN",
            Exchange::HKEX => "HK",
            Exchange::TSE => "JP",
            Exchange::LSE => "UK",
            Exchange::UNKNOWN => "UNKNOWN",
        }
    }

    /// Get the currency for this exchange.
    pub fn currency(&self) -> &'static str {
        match self {
            Exchange::NYSE | Exchange::NASDAQ => "USD",
            Exchange::SSE | Exchange::SZSE => "CNY",
            Exchange::HKEX => "HKD",
            Exchange::TSE => "JPY",
            Exchange::LSE => "GBP",
            Exchange::UNKNOWN => "USD",
        }
    }
}

impl fmt::Display for Exchange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.suffix())
    }
}

impl FromStr for Exchange {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.to_uppercase().as_str() {
            "NYSE" => Ok(Exchange::NYSE),
            "NASDAQ" | "NSDQ" => Ok(Exchange::NASDAQ),
            "SSE" | "SH" | "SHA" => Ok(Exchange::SSE),
            "SZSE" | "SZ" | "SZA" => Ok(Exchange::SZSE),
            "HKEX" | "HK" => Ok(Exchange::HKEX),
            "TSE" | "T" | "TYO" => Ok(Exchange::TSE),
            "LSE" | "L" | "LON" => Ok(Exchange::LSE),
            "" | "UNKNOWN" => Ok(Exchange::UNKNOWN),
            _ => Err(Error::InvalidInstrument(format!("Unknown exchange: {s}"))),
        }
    }
}

/// Type of financial instrument.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum InstrumentType {
    /// Common stock
    #[default]
    Stock,
    /// Exchange-traded fund
    ETF,
    /// Index
    Index,
    /// Futures contract
    Futures,
    /// Options contract
    Options,
    /// Bond
    Bond,
    /// Cryptocurrency
    Crypto,
    /// Foreign exchange
    Forex,
}

impl fmt::Display for InstrumentType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            InstrumentType::Stock => write!(f, "stock"),
            InstrumentType::ETF => write!(f, "etf"),
            InstrumentType::Index => write!(f, "index"),
            InstrumentType::Futures => write!(f, "futures"),
            InstrumentType::Options => write!(f, "options"),
            InstrumentType::Bond => write!(f, "bond"),
            InstrumentType::Crypto => write!(f, "crypto"),
            InstrumentType::Forex => write!(f, "forex"),
        }
    }
}

/// A financial instrument (stock, ETF, etc.).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Instrument {
    /// The ticker symbol (e.g., "AAPL", "600519").
    pub symbol: String,
    /// The exchange where this instrument trades.
    pub exchange: Exchange,
    /// The type of instrument.
    #[serde(default)]
    pub instrument_type: InstrumentType,
    /// Human-readable name (optional).
    #[serde(default)]
    pub name: Option<String>,
}

impl Instrument {
    /// Create a new instrument with just symbol and exchange.
    pub fn new(symbol: impl Into<String>, exchange: Exchange) -> Self {
        Instrument {
            symbol: symbol.into(),
            exchange,
            instrument_type: InstrumentType::Stock,
            name: None,
        }
    }

    /// Create a new instrument with full details.
    pub fn with_details(
        symbol: impl Into<String>,
        exchange: Exchange,
        instrument_type: InstrumentType,
        name: Option<String>,
    ) -> Self {
        Instrument {
            symbol: symbol.into(),
            exchange,
            instrument_type,
            name,
        }
    }

    /// Get the full instrument code (symbol.exchange).
    pub fn code(&self) -> String {
        if self.exchange == Exchange::UNKNOWN {
            self.symbol.clone()
        } else {
            format!("{}.{}", self.symbol, self.exchange.suffix())
        }
    }

    /// Parse an instrument code like "AAPL.NASDAQ" or "600519.SH".
    pub fn from_code(code: &str) -> Result<Self> {
        if let Some((symbol, exchange_str)) = code.rsplit_once('.') {
            let exchange: Exchange = exchange_str.parse()?;
            Ok(Instrument::new(symbol, exchange))
        } else {
            // No exchange suffix, try to infer
            Ok(Instrument::new(code, Exchange::UNKNOWN))
        }
    }

    /// Check if this is a Chinese A-share stock.
    pub fn is_china_a_share(&self) -> bool {
        matches!(self.exchange, Exchange::SSE | Exchange::SZSE)
    }

    /// Check if this is a US stock.
    pub fn is_us_stock(&self) -> bool {
        matches!(self.exchange, Exchange::NYSE | Exchange::NASDAQ)
    }

    /// Get the region/country code.
    pub fn region(&self) -> &'static str {
        self.exchange.region()
    }

    /// Get the currency.
    pub fn currency(&self) -> &'static str {
        self.exchange.currency()
    }
}

impl fmt::Display for Instrument {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.code())
    }
}

impl FromStr for Instrument {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        Instrument::from_code(s)
    }
}

impl PartialOrd for Instrument {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Instrument {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.code().cmp(&other.code())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_instrument_creation() {
        let inst = Instrument::new("AAPL", Exchange::NASDAQ);
        assert_eq!(inst.symbol, "AAPL");
        assert_eq!(inst.exchange, Exchange::NASDAQ);
        assert_eq!(inst.code(), "AAPL.NASDAQ");
    }

    #[test]
    fn test_instrument_from_code() {
        let inst = Instrument::from_code("AAPL.NASDAQ").unwrap();
        assert_eq!(inst.symbol, "AAPL");
        assert_eq!(inst.exchange, Exchange::NASDAQ);

        let inst = Instrument::from_code("600519.SH").unwrap();
        assert_eq!(inst.symbol, "600519");
        assert_eq!(inst.exchange, Exchange::SSE);
    }

    #[test]
    fn test_instrument_parsing() {
        let inst: Instrument = "MSFT.NYSE".parse().unwrap();
        assert_eq!(inst.symbol, "MSFT");
        assert_eq!(inst.exchange, Exchange::NYSE);
    }

    #[test]
    fn test_exchange_properties() {
        assert_eq!(Exchange::NYSE.region(), "US");
        assert_eq!(Exchange::NYSE.currency(), "USD");
        assert_eq!(Exchange::SSE.region(), "CN");
        assert_eq!(Exchange::SSE.currency(), "CNY");
    }

    #[test]
    fn test_china_a_share() {
        let sh = Instrument::new("600519", Exchange::SSE);
        let sz = Instrument::new("000001", Exchange::SZSE);
        let us = Instrument::new("AAPL", Exchange::NASDAQ);

        assert!(sh.is_china_a_share());
        assert!(sz.is_china_a_share());
        assert!(!us.is_china_a_share());
    }
}
