//! Trading date and time types.

use chrono::{Datelike, NaiveDate, NaiveDateTime, NaiveTime, Timelike, Weekday};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::str::FromStr;

use crate::error::{Error, Result};

/// A trading date (date only, no time component).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct TradingDate(NaiveDate);

impl TradingDate {
    /// Create a new TradingDate from year, month, day.
    pub fn new(year: i32, month: u32, day: u32) -> Result<Self> {
        NaiveDate::from_ymd_opt(year, month, day)
            .map(TradingDate)
            .ok_or_else(|| Error::InvalidDateTime(format!("Invalid date: {year}-{month}-{day}")))
    }

    /// Create from a NaiveDate.
    pub fn from_naive(date: NaiveDate) -> Self {
        TradingDate(date)
    }

    /// Get the underlying NaiveDate.
    pub fn as_naive(&self) -> NaiveDate {
        self.0
    }

    /// Get the year.
    pub fn year(&self) -> i32 {
        self.0.year()
    }

    /// Get the month (1-12).
    pub fn month(&self) -> u32 {
        self.0.month()
    }

    /// Get the day of month (1-31).
    pub fn day(&self) -> u32 {
        self.0.day()
    }

    /// Get the weekday.
    pub fn weekday(&self) -> Weekday {
        self.0.weekday()
    }

    /// Check if this is a weekend.
    pub fn is_weekend(&self) -> bool {
        matches!(self.weekday(), Weekday::Sat | Weekday::Sun)
    }

    /// Add days to this date.
    pub fn add_days(&self, days: i64) -> Self {
        TradingDate(self.0 + chrono::Duration::days(days))
    }

    /// Subtract days from this date.
    pub fn sub_days(&self, days: i64) -> Self {
        TradingDate(self.0 - chrono::Duration::days(days))
    }

    /// Get the number of days between two dates.
    pub fn days_between(&self, other: &TradingDate) -> i64 {
        (other.0 - self.0).num_days()
    }

    /// Format as YYYY-MM-DD.
    pub fn to_string_iso(&self) -> String {
        self.0.format("%Y-%m-%d").to_string()
    }

    /// Format as YYYYMMDD (qlib format).
    pub fn to_string_compact(&self) -> String {
        self.0.format("%Y%m%d").to_string()
    }

    /// Parse from YYYYMMDD format.
    pub fn from_compact(s: &str) -> Result<Self> {
        NaiveDate::parse_from_str(s, "%Y%m%d")
            .map(TradingDate)
            .map_err(|e| Error::InvalidDateTime(format!("Invalid compact date '{s}': {e}")))
    }

    /// Get today's date.
    pub fn today() -> Self {
        TradingDate(chrono::Local::now().date_naive())
    }
}

impl fmt::Display for TradingDate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.to_string_iso())
    }
}

impl FromStr for TradingDate {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        // Try ISO format first
        if let Ok(date) = NaiveDate::parse_from_str(s, "%Y-%m-%d") {
            return Ok(TradingDate(date));
        }
        // Try compact format
        if let Ok(date) = NaiveDate::parse_from_str(s, "%Y%m%d") {
            return Ok(TradingDate(date));
        }
        Err(Error::InvalidDateTime(format!("Cannot parse date: {s}")))
    }
}

impl From<NaiveDate> for TradingDate {
    fn from(date: NaiveDate) -> Self {
        TradingDate(date)
    }
}

impl From<TradingDate> for NaiveDate {
    fn from(date: TradingDate) -> Self {
        date.0
    }
}

/// A trading time (time only, no date component).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct TradingTime(NaiveTime);

impl TradingTime {
    /// Create a new TradingTime from hour, minute, second.
    pub fn new(hour: u32, min: u32, sec: u32) -> Result<Self> {
        NaiveTime::from_hms_opt(hour, min, sec)
            .map(TradingTime)
            .ok_or_else(|| Error::InvalidDateTime(format!("Invalid time: {hour}:{min}:{sec}")))
    }

    /// Create from a NaiveTime.
    pub fn from_naive(time: NaiveTime) -> Self {
        TradingTime(time)
    }

    /// Get the underlying NaiveTime.
    pub fn as_naive(&self) -> NaiveTime {
        self.0
    }

    /// Get the hour.
    pub fn hour(&self) -> u32 {
        self.0.hour()
    }

    /// Get the minute.
    pub fn minute(&self) -> u32 {
        self.0.minute()
    }

    /// Get the second.
    pub fn second(&self) -> u32 {
        self.0.second()
    }

    /// Market open time (9:30 AM for US markets).
    pub fn market_open_us() -> Self {
        TradingTime(NaiveTime::from_hms_opt(9, 30, 0).unwrap())
    }

    /// Market close time (4:00 PM for US markets).
    pub fn market_close_us() -> Self {
        TradingTime(NaiveTime::from_hms_opt(16, 0, 0).unwrap())
    }

    /// Market open time (9:30 AM for China markets).
    pub fn market_open_cn() -> Self {
        TradingTime(NaiveTime::from_hms_opt(9, 30, 0).unwrap())
    }

    /// Market close time (3:00 PM for China markets).
    pub fn market_close_cn() -> Self {
        TradingTime(NaiveTime::from_hms_opt(15, 0, 0).unwrap())
    }
}

impl fmt::Display for TradingTime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0.format("%H:%M:%S"))
    }
}

impl FromStr for TradingTime {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        NaiveTime::parse_from_str(s, "%H:%M:%S")
            .or_else(|_| NaiveTime::parse_from_str(s, "%H:%M"))
            .map(TradingTime)
            .map_err(|e| Error::InvalidDateTime(format!("Cannot parse time '{s}': {e}")))
    }
}

impl From<NaiveTime> for TradingTime {
    fn from(time: NaiveTime) -> Self {
        TradingTime(time)
    }
}

impl From<TradingTime> for NaiveTime {
    fn from(time: TradingTime) -> Self {
        time.0
    }
}

/// A trading datetime (combined date and time).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct TradingDateTime(NaiveDateTime);

impl TradingDateTime {
    /// Create from date and time components.
    pub fn new(date: TradingDate, time: TradingTime) -> Self {
        TradingDateTime(NaiveDateTime::new(date.0, time.0))
    }

    /// Create from a NaiveDateTime.
    pub fn from_naive(dt: NaiveDateTime) -> Self {
        TradingDateTime(dt)
    }

    /// Get the underlying NaiveDateTime.
    pub fn as_naive(&self) -> NaiveDateTime {
        self.0
    }

    /// Get the date component.
    pub fn date(&self) -> TradingDate {
        TradingDate(self.0.date())
    }

    /// Get the time component.
    pub fn time(&self) -> TradingTime {
        TradingTime(self.0.time())
    }

    /// Add minutes to this datetime.
    pub fn add_minutes(&self, minutes: i64) -> Self {
        TradingDateTime(self.0 + chrono::Duration::minutes(minutes))
    }

    /// Get current datetime.
    pub fn now() -> Self {
        TradingDateTime(chrono::Local::now().naive_local())
    }

    /// Create from timestamp (seconds since Unix epoch).
    pub fn from_timestamp(secs: i64) -> Result<Self> {
        chrono::DateTime::from_timestamp(secs, 0)
            .map(|dt| TradingDateTime(dt.naive_utc()))
            .ok_or_else(|| Error::InvalidDateTime(format!("Invalid timestamp: {secs}")))
    }

    /// Get timestamp (seconds since Unix epoch).
    pub fn timestamp(&self) -> i64 {
        self.0.and_utc().timestamp()
    }
}

impl fmt::Display for TradingDateTime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0.format("%Y-%m-%d %H:%M:%S"))
    }
}

impl FromStr for TradingDateTime {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        NaiveDateTime::parse_from_str(s, "%Y-%m-%d %H:%M:%S")
            .or_else(|_| NaiveDateTime::parse_from_str(s, "%Y-%m-%dT%H:%M:%S"))
            .map(TradingDateTime)
            .map_err(|e| Error::InvalidDateTime(format!("Cannot parse datetime '{s}': {e}")))
    }
}

impl From<NaiveDateTime> for TradingDateTime {
    fn from(dt: NaiveDateTime) -> Self {
        TradingDateTime(dt)
    }
}

impl From<TradingDateTime> for NaiveDateTime {
    fn from(dt: TradingDateTime) -> Self {
        dt.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_trading_date_creation() {
        let date = TradingDate::new(2024, 1, 15).unwrap();
        assert_eq!(date.year(), 2024);
        assert_eq!(date.month(), 1);
        assert_eq!(date.day(), 15);
    }

    #[test]
    fn test_trading_date_parsing() {
        let date1: TradingDate = "2024-01-15".parse().unwrap();
        let date2: TradingDate = "20240115".parse().unwrap();
        assert_eq!(date1, date2);
    }

    #[test]
    fn test_trading_date_formatting() {
        let date = TradingDate::new(2024, 1, 15).unwrap();
        assert_eq!(date.to_string_iso(), "2024-01-15");
        assert_eq!(date.to_string_compact(), "20240115");
    }

    #[test]
    fn test_weekend_detection() {
        let friday = TradingDate::new(2024, 1, 12).unwrap();
        let saturday = TradingDate::new(2024, 1, 13).unwrap();
        let sunday = TradingDate::new(2024, 1, 14).unwrap();
        let monday = TradingDate::new(2024, 1, 15).unwrap();

        assert!(!friday.is_weekend());
        assert!(saturday.is_weekend());
        assert!(sunday.is_weekend());
        assert!(!monday.is_weekend());
    }

    #[test]
    fn test_trading_time() {
        let time = TradingTime::new(14, 30, 0).unwrap();
        assert_eq!(time.hour(), 14);
        assert_eq!(time.minute(), 30);
        assert_eq!(time.second(), 0);
    }

    #[test]
    fn test_trading_datetime() {
        let date = TradingDate::new(2024, 1, 15).unwrap();
        let time = TradingTime::new(14, 30, 0).unwrap();
        let dt = TradingDateTime::new(date, time);

        assert_eq!(dt.date(), date);
        assert_eq!(dt.time(), time);
        assert_eq!(dt.to_string(), "2024-01-15 14:30:00");
    }
}
