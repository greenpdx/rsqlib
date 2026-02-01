//! Trading calendar with market hours support.

use qlib_core::{Error, Frequency, Result, TradingDate, TradingTime};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

/// Market hours definition.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MarketHours {
    /// Market open time.
    pub open: TradingTime,
    /// Market close time.
    pub close: TradingTime,
    /// Lunch break start (optional, for markets like China).
    pub lunch_start: Option<TradingTime>,
    /// Lunch break end (optional).
    pub lunch_end: Option<TradingTime>,
}

impl MarketHours {
    /// Create market hours without lunch break.
    pub fn new(open: TradingTime, close: TradingTime) -> Self {
        MarketHours {
            open,
            close,
            lunch_start: None,
            lunch_end: None,
        }
    }

    /// Create market hours with lunch break.
    pub fn with_lunch(
        open: TradingTime,
        close: TradingTime,
        lunch_start: TradingTime,
        lunch_end: TradingTime,
    ) -> Self {
        MarketHours {
            open,
            close,
            lunch_start: Some(lunch_start),
            lunch_end: Some(lunch_end),
        }
    }

    /// US market hours (9:30 AM - 4:00 PM ET).
    pub fn us() -> Self {
        MarketHours::new(
            TradingTime::market_open_us(),
            TradingTime::market_close_us(),
        )
    }

    /// China A-share market hours (9:30-11:30, 13:00-15:00).
    pub fn china() -> Self {
        MarketHours::with_lunch(
            TradingTime::new(9, 30, 0).unwrap(),
            TradingTime::new(15, 0, 0).unwrap(),
            TradingTime::new(11, 30, 0).unwrap(),
            TradingTime::new(13, 0, 0).unwrap(),
        )
    }

    /// Check if a given time is within market hours.
    pub fn is_market_open(&self, time: TradingTime) -> bool {
        if time < self.open || time > self.close {
            return false;
        }
        if let (Some(lunch_start), Some(lunch_end)) = (self.lunch_start, self.lunch_end) {
            if time >= lunch_start && time < lunch_end {
                return false;
            }
        }
        true
    }
}

impl Default for MarketHours {
    fn default() -> Self {
        MarketHours::us()
    }
}

/// Trading calendar for a specific market.
#[derive(Debug, Clone)]
pub struct Calendar {
    /// Name of the calendar (e.g., "NYSE", "SSE").
    name: String,
    /// Set of holidays (non-trading days).
    holidays: HashSet<TradingDate>,
    /// Market hours.
    market_hours: MarketHours,
    /// Start date of the calendar.
    start_date: TradingDate,
    /// End date of the calendar.
    end_date: TradingDate,
    /// Cached list of trading days.
    trading_days: Vec<TradingDate>,
}

impl Calendar {
    /// Create a new calendar.
    pub fn new(
        name: impl Into<String>,
        start_date: TradingDate,
        end_date: TradingDate,
        holidays: HashSet<TradingDate>,
        market_hours: MarketHours,
    ) -> Self {
        let name = name.into();
        let trading_days = Self::compute_trading_days(start_date, end_date, &holidays);
        Calendar {
            name,
            holidays,
            market_hours,
            start_date,
            end_date,
            trading_days,
        }
    }

    /// Create a basic calendar with only weekend exclusions.
    pub fn basic(name: impl Into<String>, start_date: TradingDate, end_date: TradingDate) -> Self {
        Self::new(
            name,
            start_date,
            end_date,
            HashSet::new(),
            MarketHours::default(),
        )
    }

    fn compute_trading_days(
        start: TradingDate,
        end: TradingDate,
        holidays: &HashSet<TradingDate>,
    ) -> Vec<TradingDate> {
        let mut days = Vec::new();
        let mut current = start;
        while current <= end {
            if !current.is_weekend() && !holidays.contains(&current) {
                days.push(current);
            }
            current = current.add_days(1);
        }
        days
    }

    /// Get the calendar name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Get the market hours.
    pub fn market_hours(&self) -> &MarketHours {
        &self.market_hours
    }

    /// Check if a date is a trading day.
    pub fn is_trading_day(&self, date: TradingDate) -> bool {
        !date.is_weekend() && !self.holidays.contains(&date)
    }

    /// Get all trading days in the calendar range.
    pub fn trading_days(&self) -> &[TradingDate] {
        &self.trading_days
    }

    /// Get trading days between two dates (inclusive).
    pub fn trading_days_between(&self, start: TradingDate, end: TradingDate) -> Vec<TradingDate> {
        self.trading_days
            .iter()
            .filter(|&&d| d >= start && d <= end)
            .copied()
            .collect()
    }

    /// Get the number of trading days between two dates.
    pub fn count_trading_days(&self, start: TradingDate, end: TradingDate) -> usize {
        self.trading_days_between(start, end).len()
    }

    /// Get the next trading day after a given date.
    pub fn next_trading_day(&self, date: TradingDate) -> Option<TradingDate> {
        self.trading_days.iter().find(|&&d| d > date).copied()
    }

    /// Get the previous trading day before a given date.
    pub fn prev_trading_day(&self, date: TradingDate) -> Option<TradingDate> {
        self.trading_days.iter().rev().find(|&&d| d < date).copied()
    }

    /// Shift a date by N trading days.
    pub fn shift(&self, date: TradingDate, n: i32) -> Option<TradingDate> {
        if n == 0 {
            return if self.is_trading_day(date) {
                Some(date)
            } else {
                None
            };
        }

        // Find the index of the current date or the nearest trading day
        let idx = self.trading_days.iter().position(|&d| d >= date)?;

        if n > 0 {
            self.trading_days.get(idx + n as usize).copied()
        } else {
            let target_idx = idx as i32 + n;
            if target_idx >= 0 {
                self.trading_days.get(target_idx as usize).copied()
            } else {
                None
            }
        }
    }

    /// Get the index of a trading day.
    pub fn get_day_index(&self, date: TradingDate) -> Option<usize> {
        self.trading_days.iter().position(|&d| d == date)
    }

    /// Get a trading day by index.
    pub fn get_day_by_index(&self, index: usize) -> Option<TradingDate> {
        self.trading_days.get(index).copied()
    }

    /// Add a holiday to the calendar.
    pub fn add_holiday(&mut self, date: TradingDate) {
        self.holidays.insert(date);
        self.trading_days =
            Self::compute_trading_days(self.start_date, self.end_date, &self.holidays);
    }

    /// Get all holidays.
    pub fn holidays(&self) -> &HashSet<TradingDate> {
        &self.holidays
    }
}

/// Trait for calendar providers.
pub trait CalendarProvider {
    /// Get a calendar by name (e.g., "NYSE", "SSE").
    fn get_calendar(&self, name: &str) -> Result<Calendar>;

    /// List available calendar names.
    fn list_calendars(&self) -> Vec<String>;
}

/// Simple calendar provider with pre-configured calendars.
#[derive(Debug, Default)]
pub struct SimpleCalendarProvider {
    calendars: std::collections::HashMap<String, Calendar>,
}

impl SimpleCalendarProvider {
    /// Create a new empty provider.
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a calendar to the provider.
    pub fn add_calendar(&mut self, calendar: Calendar) {
        self.calendars.insert(calendar.name().to_string(), calendar);
    }

    /// Create a provider with default US and China calendars.
    pub fn with_defaults(start_date: TradingDate, end_date: TradingDate) -> Self {
        let mut provider = Self::new();

        // US calendar (no holidays for simplicity - real implementation would load holiday data)
        let us_calendar = Calendar::new(
            "NYSE",
            start_date,
            end_date,
            HashSet::new(),
            MarketHours::us(),
        );
        provider.add_calendar(us_calendar);

        // China calendar
        let cn_calendar = Calendar::new(
            "SSE",
            start_date,
            end_date,
            HashSet::new(),
            MarketHours::china(),
        );
        provider.add_calendar(cn_calendar);

        provider
    }
}

impl CalendarProvider for SimpleCalendarProvider {
    fn get_calendar(&self, name: &str) -> Result<Calendar> {
        self.calendars
            .get(name)
            .cloned()
            .ok_or_else(|| Error::Calendar(format!("Calendar not found: {name}")))
    }

    fn list_calendars(&self) -> Vec<String> {
        self.calendars.keys().cloned().collect()
    }
}

/// Generate minute-level timestamps for a trading day.
pub fn generate_minute_timestamps(
    date: TradingDate,
    market_hours: &MarketHours,
    frequency: Frequency,
) -> Vec<qlib_core::TradingDateTime> {
    use qlib_core::TradingDateTime;

    let mut timestamps = Vec::new();
    let step_minutes = match frequency {
        Frequency::Minute => 1,
        Frequency::Minute5 => 5,
        Frequency::Minute15 => 15,
        Frequency::Minute30 => 30,
        _ => return vec![TradingDateTime::new(date, market_hours.close)],
    };

    let mut current = TradingDateTime::new(date, market_hours.open);
    let end = TradingDateTime::new(date, market_hours.close);

    while current <= end {
        let time = current.time();
        if market_hours.is_market_open(time) {
            timestamps.push(current);
        }
        current = current.add_minutes(step_minutes);
    }

    timestamps
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_market_hours() {
        let hours = MarketHours::us();
        assert!(hours.is_market_open(TradingTime::new(10, 0, 0).unwrap()));
        assert!(hours.is_market_open(TradingTime::new(15, 30, 0).unwrap()));
        assert!(!hours.is_market_open(TradingTime::new(9, 0, 0).unwrap()));
        assert!(!hours.is_market_open(TradingTime::new(17, 0, 0).unwrap()));
    }

    #[test]
    fn test_china_market_hours() {
        let hours = MarketHours::china();
        assert!(hours.is_market_open(TradingTime::new(10, 0, 0).unwrap()));
        assert!(!hours.is_market_open(TradingTime::new(12, 0, 0).unwrap())); // lunch
        assert!(hours.is_market_open(TradingTime::new(14, 0, 0).unwrap()));
    }

    #[test]
    fn test_calendar_trading_days() {
        let start = TradingDate::new(2024, 1, 1).unwrap();
        let end = TradingDate::new(2024, 1, 31).unwrap();
        let calendar = Calendar::basic("TEST", start, end);

        // Should have ~22 trading days in January 2024
        assert!(calendar.trading_days().len() >= 20);
        assert!(calendar.trading_days().len() <= 23);

        // Check weekend exclusion
        let saturday = TradingDate::new(2024, 1, 6).unwrap();
        assert!(!calendar.is_trading_day(saturday));
    }

    #[test]
    fn test_calendar_shift() {
        let start = TradingDate::new(2024, 1, 1).unwrap();
        let end = TradingDate::new(2024, 12, 31).unwrap();
        let calendar = Calendar::basic("TEST", start, end);

        let monday = TradingDate::new(2024, 1, 8).unwrap();
        let shifted = calendar.shift(monday, 5).unwrap();

        // 5 trading days later (should skip weekend)
        assert!(shifted > monday);
        assert!(!shifted.is_weekend());
    }

    #[test]
    fn test_calendar_provider() {
        let start = TradingDate::new(2024, 1, 1).unwrap();
        let end = TradingDate::new(2024, 12, 31).unwrap();
        let provider = SimpleCalendarProvider::with_defaults(start, end);

        let nyse = provider.get_calendar("NYSE").unwrap();
        assert_eq!(nyse.name(), "NYSE");

        let sse = provider.get_calendar("SSE").unwrap();
        assert_eq!(sse.name(), "SSE");

        assert!(provider.get_calendar("INVALID").is_err());
    }
}
