//! Data frequency definitions.

use serde::{Deserialize, Serialize};
use std::fmt;
use std::str::FromStr;

use crate::error::{Error, Result};

/// Data frequency for time series data.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[derive(Default)]
pub enum Frequency {
    /// Tick-level data (every trade).
    Tick,
    /// Second-level data.
    Second,
    /// Minute-level data.
    Minute,
    /// 5-minute bars.
    Minute5,
    /// 15-minute bars.
    Minute15,
    /// 30-minute bars.
    Minute30,
    /// Hourly data.
    Hour,
    /// Daily data (most common).
    #[default]
    Day,
    /// Weekly data.
    Week,
    /// Monthly data.
    Month,
    /// Quarterly data.
    Quarter,
    /// Yearly data.
    Year,
}

impl Frequency {
    /// Get the number of bars per day for this frequency.
    /// Returns None for frequencies >= Day.
    pub fn bars_per_day(&self) -> Option<u32> {
        match self {
            Frequency::Tick => None,          // Variable
            Frequency::Second => Some(23400), // 6.5 hours * 3600
            Frequency::Minute => Some(390),   // 6.5 hours * 60
            Frequency::Minute5 => Some(78),
            Frequency::Minute15 => Some(26),
            Frequency::Minute30 => Some(13),
            Frequency::Hour => Some(7), // ~6.5 hours
            Frequency::Day => Some(1),
            Frequency::Week => None,
            Frequency::Month => None,
            Frequency::Quarter => None,
            Frequency::Year => None,
        }
    }

    /// Get the duration in seconds for one bar.
    /// Returns None for variable frequencies (Tick) or longer periods.
    pub fn seconds(&self) -> Option<u64> {
        match self {
            Frequency::Tick => None,
            Frequency::Second => Some(1),
            Frequency::Minute => Some(60),
            Frequency::Minute5 => Some(300),
            Frequency::Minute15 => Some(900),
            Frequency::Minute30 => Some(1800),
            Frequency::Hour => Some(3600),
            Frequency::Day => Some(86400),
            Frequency::Week => Some(604800),
            Frequency::Month => None, // Variable
            Frequency::Quarter => None,
            Frequency::Year => None,
        }
    }

    /// Check if this is intraday frequency.
    pub fn is_intraday(&self) -> bool {
        matches!(
            self,
            Frequency::Tick
                | Frequency::Second
                | Frequency::Minute
                | Frequency::Minute5
                | Frequency::Minute15
                | Frequency::Minute30
                | Frequency::Hour
        )
    }

    /// Get the qlib-compatible frequency string.
    pub fn to_qlib_str(&self) -> &'static str {
        match self {
            Frequency::Tick => "tick",
            Frequency::Second => "1s",
            Frequency::Minute => "1min",
            Frequency::Minute5 => "5min",
            Frequency::Minute15 => "15min",
            Frequency::Minute30 => "30min",
            Frequency::Hour => "1h",
            Frequency::Day => "day",
            Frequency::Week => "week",
            Frequency::Month => "month",
            Frequency::Quarter => "quarter",
            Frequency::Year => "year",
        }
    }
}

impl fmt::Display for Frequency {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.to_qlib_str())
    }
}

impl FromStr for Frequency {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.to_lowercase().as_str() {
            "tick" => Ok(Frequency::Tick),
            "1s" | "second" | "s" => Ok(Frequency::Second),
            "1min" | "minute" | "min" | "1m" => Ok(Frequency::Minute),
            "5min" | "5m" => Ok(Frequency::Minute5),
            "15min" | "15m" => Ok(Frequency::Minute15),
            "30min" | "30m" => Ok(Frequency::Minute30),
            "1h" | "hour" | "h" => Ok(Frequency::Hour),
            "day" | "d" | "1d" | "daily" => Ok(Frequency::Day),
            "week" | "w" | "1w" | "weekly" => Ok(Frequency::Week),
            "month" | "mon" | "1mon" | "monthly" => Ok(Frequency::Month),
            "quarter" | "q" | "1q" | "quarterly" => Ok(Frequency::Quarter),
            "year" | "y" | "1y" | "yearly" | "annual" => Ok(Frequency::Year),
            _ => Err(Error::InvalidFrequency(s.to_string())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_frequency_parsing() {
        assert_eq!("day".parse::<Frequency>().unwrap(), Frequency::Day);
        assert_eq!("1min".parse::<Frequency>().unwrap(), Frequency::Minute);
        assert_eq!("5min".parse::<Frequency>().unwrap(), Frequency::Minute5);
        assert_eq!("hour".parse::<Frequency>().unwrap(), Frequency::Hour);
    }

    #[test]
    fn test_frequency_display() {
        assert_eq!(Frequency::Day.to_string(), "day");
        assert_eq!(Frequency::Minute.to_string(), "1min");
        assert_eq!(Frequency::Minute5.to_string(), "5min");
    }

    #[test]
    fn test_bars_per_day() {
        assert_eq!(Frequency::Day.bars_per_day(), Some(1));
        assert_eq!(Frequency::Minute.bars_per_day(), Some(390));
        assert_eq!(Frequency::Hour.bars_per_day(), Some(7));
    }

    #[test]
    fn test_is_intraday() {
        assert!(Frequency::Minute.is_intraday());
        assert!(Frequency::Hour.is_intraday());
        assert!(!Frequency::Day.is_intraday());
        assert!(!Frequency::Week.is_intraday());
    }
}
