//! Instrument provider with filtering capabilities.

use qlib_core::{Error, Exchange, Instrument, InstrumentType, Result, TradingDate};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

/// Filter criteria for instruments.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct InstrumentFilter {
    /// Filter by exchange.
    #[serde(default)]
    pub exchanges: Option<Vec<Exchange>>,
    /// Filter by instrument type.
    #[serde(default)]
    pub instrument_types: Option<Vec<InstrumentType>>,
    /// Filter by symbol prefix.
    #[serde(default)]
    pub symbol_prefix: Option<String>,
    /// Filter by symbol suffix.
    #[serde(default)]
    pub symbol_suffix: Option<String>,
    /// Include only these specific symbols.
    #[serde(default)]
    pub include_symbols: Option<HashSet<String>>,
    /// Exclude these specific symbols.
    #[serde(default)]
    pub exclude_symbols: Option<HashSet<String>>,
    /// Filter by region/country.
    #[serde(default)]
    pub region: Option<String>,
    /// Limit the number of results.
    #[serde(default)]
    pub limit: Option<usize>,
}

impl InstrumentFilter {
    /// Create a new empty filter (matches all instruments).
    pub fn new() -> Self {
        Self::default()
    }

    /// Filter by a single exchange.
    pub fn exchange(mut self, exchange: Exchange) -> Self {
        self.exchanges = Some(vec![exchange]);
        self
    }

    /// Filter by multiple exchanges.
    pub fn exchanges(mut self, exchanges: Vec<Exchange>) -> Self {
        self.exchanges = Some(exchanges);
        self
    }

    /// Filter by instrument type.
    pub fn instrument_type(mut self, instrument_type: InstrumentType) -> Self {
        self.instrument_types = Some(vec![instrument_type]);
        self
    }

    /// Filter by symbol prefix.
    pub fn with_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.symbol_prefix = Some(prefix.into());
        self
    }

    /// Filter by symbol suffix.
    pub fn with_suffix(mut self, suffix: impl Into<String>) -> Self {
        self.symbol_suffix = Some(suffix.into());
        self
    }

    /// Include only specific symbols.
    pub fn include(mut self, symbols: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.include_symbols = Some(symbols.into_iter().map(|s| s.into()).collect());
        self
    }

    /// Exclude specific symbols.
    pub fn exclude(mut self, symbols: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.exclude_symbols = Some(symbols.into_iter().map(|s| s.into()).collect());
        self
    }

    /// Filter by region.
    pub fn region(mut self, region: impl Into<String>) -> Self {
        self.region = Some(region.into());
        self
    }

    /// Limit the number of results.
    pub fn limit(mut self, limit: usize) -> Self {
        self.limit = Some(limit);
        self
    }

    /// Check if an instrument matches this filter.
    pub fn matches(&self, instrument: &Instrument) -> bool {
        // Check exchange
        if let Some(ref exchanges) = self.exchanges {
            if !exchanges.contains(&instrument.exchange) {
                return false;
            }
        }

        // Check instrument type
        if let Some(ref types) = self.instrument_types {
            if !types.contains(&instrument.instrument_type) {
                return false;
            }
        }

        // Check prefix
        if let Some(ref prefix) = self.symbol_prefix {
            if !instrument.symbol.starts_with(prefix) {
                return false;
            }
        }

        // Check suffix
        if let Some(ref suffix) = self.symbol_suffix {
            if !instrument.symbol.ends_with(suffix) {
                return false;
            }
        }

        // Check include list
        if let Some(ref include) = self.include_symbols {
            if !include.contains(&instrument.symbol) && !include.contains(&instrument.code()) {
                return false;
            }
        }

        // Check exclude list
        if let Some(ref exclude) = self.exclude_symbols {
            if exclude.contains(&instrument.symbol) || exclude.contains(&instrument.code()) {
                return false;
            }
        }

        // Check region
        if let Some(ref region) = self.region {
            if instrument.region() != region {
                return false;
            }
        }

        true
    }

    /// Apply this filter to a list of instruments.
    pub fn apply(&self, instruments: Vec<Instrument>) -> Vec<Instrument> {
        let mut filtered: Vec<Instrument> = instruments
            .into_iter()
            .filter(|inst| self.matches(inst))
            .collect();

        // Apply limit
        if let Some(limit) = self.limit {
            filtered.truncate(limit);
        }

        filtered
    }
}

/// Trait for instrument providers.
pub trait InstrumentProvider {
    /// Get all available instruments.
    fn list_instruments(&self) -> Result<Vec<Instrument>>;

    /// Get instruments matching a filter.
    fn filter_instruments(&self, filter: &InstrumentFilter) -> Result<Vec<Instrument>> {
        let all = self.list_instruments()?;
        Ok(filter.apply(all))
    }

    /// Get a specific instrument by code.
    fn get_instrument(&self, code: &str) -> Result<Instrument> {
        let instruments = self.list_instruments()?;
        instruments
            .into_iter()
            .find(|inst| inst.code() == code || inst.symbol == code)
            .ok_or_else(|| Error::DataNotFound(format!("Instrument not found: {code}")))
    }

    /// Get the list date for an instrument (first date with data).
    fn get_list_date(&self, instrument: &Instrument) -> Result<Option<TradingDate>>;

    /// Get the delist date for an instrument (last date with data).
    fn get_delist_date(&self, instrument: &Instrument) -> Result<Option<TradingDate>>;

    /// Check if an instrument was listed on a given date.
    fn is_listed_on(&self, instrument: &Instrument, date: TradingDate) -> Result<bool> {
        let list_date = self.get_list_date(instrument)?;
        let delist_date = self.get_delist_date(instrument)?;

        match (list_date, delist_date) {
            (Some(list), Some(delist)) => Ok(date >= list && date <= delist),
            (Some(list), None) => Ok(date >= list),
            (None, Some(delist)) => Ok(date <= delist),
            (None, None) => Ok(true), // Assume always listed if no dates
        }
    }
}

/// Simple in-memory instrument provider.
#[derive(Debug, Default)]
pub struct SimpleInstrumentProvider {
    instruments: Vec<Instrument>,
    list_dates: std::collections::HashMap<String, TradingDate>,
    delist_dates: std::collections::HashMap<String, TradingDate>,
}

impl SimpleInstrumentProvider {
    /// Create a new empty provider.
    pub fn new() -> Self {
        Self::default()
    }

    /// Add an instrument.
    pub fn add(&mut self, instrument: Instrument) {
        self.instruments.push(instrument);
    }

    /// Add an instrument with list date.
    pub fn add_with_list_date(&mut self, instrument: Instrument, list_date: TradingDate) {
        let code = instrument.code();
        self.instruments.push(instrument);
        self.list_dates.insert(code, list_date);
    }

    /// Add an instrument with list and delist dates.
    pub fn add_with_dates(
        &mut self,
        instrument: Instrument,
        list_date: TradingDate,
        delist_date: TradingDate,
    ) {
        let code = instrument.code();
        self.instruments.push(instrument);
        self.list_dates.insert(code.clone(), list_date);
        self.delist_dates.insert(code, delist_date);
    }

    /// Create from a list of instruments.
    pub fn from_instruments(instruments: Vec<Instrument>) -> Self {
        SimpleInstrumentProvider {
            instruments,
            list_dates: std::collections::HashMap::new(),
            delist_dates: std::collections::HashMap::new(),
        }
    }

    /// Create a sample US market provider.
    pub fn sample_us() -> Self {
        let mut provider = Self::new();

        let stocks = [
            ("AAPL", "Apple Inc."),
            ("MSFT", "Microsoft Corporation"),
            ("GOOGL", "Alphabet Inc."),
            ("AMZN", "Amazon.com Inc."),
            ("META", "Meta Platforms Inc."),
            ("NVDA", "NVIDIA Corporation"),
            ("TSLA", "Tesla Inc."),
            ("JPM", "JPMorgan Chase & Co."),
            ("V", "Visa Inc."),
            ("JNJ", "Johnson & Johnson"),
        ];

        for (symbol, name) in stocks {
            provider.add(Instrument::with_details(
                symbol,
                Exchange::NASDAQ,
                InstrumentType::Stock,
                Some(name.to_string()),
            ));
        }

        provider
    }

    /// Create a sample China A-share provider.
    pub fn sample_china() -> Self {
        let mut provider = Self::new();

        // Shanghai stocks (6xxxxx)
        let sh_stocks = [
            ("600519", "Kweichow Moutai", Exchange::SSE),
            ("601318", "Ping An Insurance", Exchange::SSE),
            ("600036", "China Merchants Bank", Exchange::SSE),
            ("600276", "Jiangsu Hengrui Medicine", Exchange::SSE),
            ("601166", "Industrial Bank", Exchange::SSE),
        ];

        // Shenzhen stocks (00xxxx, 300xxx)
        let sz_stocks = [
            ("000858", "Wuliangye Yibin", Exchange::SZSE),
            ("000333", "Midea Group", Exchange::SZSE),
            ("000001", "Ping An Bank", Exchange::SZSE),
            ("300750", "CATL", Exchange::SZSE),
            ("002415", "Hangzhou Hikvision", Exchange::SZSE),
        ];

        for (symbol, name, exchange) in sh_stocks.into_iter().chain(sz_stocks) {
            provider.add(Instrument::with_details(
                symbol,
                exchange,
                InstrumentType::Stock,
                Some(name.to_string()),
            ));
        }

        provider
    }
}

impl InstrumentProvider for SimpleInstrumentProvider {
    fn list_instruments(&self) -> Result<Vec<Instrument>> {
        Ok(self.instruments.clone())
    }

    fn get_list_date(&self, instrument: &Instrument) -> Result<Option<TradingDate>> {
        Ok(self.list_dates.get(&instrument.code()).copied())
    }

    fn get_delist_date(&self, instrument: &Instrument) -> Result<Option<TradingDate>> {
        Ok(self.delist_dates.get(&instrument.code()).copied())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_filter_by_exchange() {
        let provider = SimpleInstrumentProvider::sample_us();
        let filter = InstrumentFilter::new().exchange(Exchange::NASDAQ);

        let instruments = provider.filter_instruments(&filter).unwrap();
        assert!(!instruments.is_empty());
        assert!(instruments.iter().all(|i| i.exchange == Exchange::NASDAQ));
    }

    #[test]
    fn test_filter_by_prefix() {
        let provider = SimpleInstrumentProvider::sample_us();
        let filter = InstrumentFilter::new().with_prefix("A");

        let instruments = provider.filter_instruments(&filter).unwrap();
        assert!(!instruments.is_empty());
        assert!(instruments.iter().all(|i| i.symbol.starts_with('A')));
    }

    #[test]
    fn test_filter_include() {
        let provider = SimpleInstrumentProvider::sample_us();
        let filter = InstrumentFilter::new().include(["AAPL", "MSFT"]);

        let instruments = provider.filter_instruments(&filter).unwrap();
        assert_eq!(instruments.len(), 2);
    }

    #[test]
    fn test_filter_exclude() {
        let provider = SimpleInstrumentProvider::sample_us();
        let filter = InstrumentFilter::new().exclude(["AAPL"]);

        let instruments = provider.filter_instruments(&filter).unwrap();
        assert!(instruments.iter().all(|i| i.symbol != "AAPL"));
    }

    #[test]
    fn test_filter_limit() {
        let provider = SimpleInstrumentProvider::sample_us();
        let filter = InstrumentFilter::new().limit(3);

        let instruments = provider.filter_instruments(&filter).unwrap();
        assert_eq!(instruments.len(), 3);
    }

    #[test]
    fn test_filter_region() {
        let mut provider = SimpleInstrumentProvider::sample_us();
        // Add some China stocks
        provider.add(Instrument::new("600519", Exchange::SSE));

        let filter = InstrumentFilter::new().region("CN");
        let instruments = provider.filter_instruments(&filter).unwrap();
        assert_eq!(instruments.len(), 1);
        assert!(instruments[0].is_china_a_share());
    }

    #[test]
    fn test_get_instrument() {
        let provider = SimpleInstrumentProvider::sample_us();

        let inst = provider.get_instrument("AAPL").unwrap();
        assert_eq!(inst.symbol, "AAPL");

        let inst = provider.get_instrument("AAPL.NASDAQ").unwrap();
        assert_eq!(inst.symbol, "AAPL");

        assert!(provider.get_instrument("INVALID").is_err());
    }

    #[test]
    fn test_list_dates() {
        let mut provider = SimpleInstrumentProvider::new();
        let inst = Instrument::new("AAPL", Exchange::NASDAQ);
        let list_date = TradingDate::new(2020, 1, 1).unwrap();
        let delist_date = TradingDate::new(2024, 12, 31).unwrap();

        provider.add_with_dates(inst.clone(), list_date, delist_date);

        assert_eq!(provider.get_list_date(&inst).unwrap(), Some(list_date));
        assert_eq!(provider.get_delist_date(&inst).unwrap(), Some(delist_date));

        // Check is_listed_on
        let check_date = TradingDate::new(2022, 6, 15).unwrap();
        assert!(provider.is_listed_on(&inst, check_date).unwrap());

        let before_list = TradingDate::new(2019, 1, 1).unwrap();
        assert!(!provider.is_listed_on(&inst, before_list).unwrap());
    }
}
