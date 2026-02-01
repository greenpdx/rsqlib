//! Storage backends for reading and writing market data.

use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use memmap2::Mmap;
use polars::prelude::*;
use qlib_core::{Error, Frequency, Instrument, Result, TradingDate};
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use tracing::{debug, warn};

/// Storage configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StorageConfig {
    /// Base directory for data storage.
    pub base_path: PathBuf,
    /// Default storage format.
    pub format: StorageFormat,
}

impl Default for StorageConfig {
    fn default() -> Self {
        StorageConfig {
            base_path: PathBuf::from("./data"),
            format: StorageFormat::Csv,
        }
    }
}

/// Supported storage formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StorageFormat {
    /// CSV files
    Csv,
    /// Parquet files
    Parquet,
    /// Qlib binary format
    QlibBinary,
}

/// Trait for storage backends.
pub trait StorageBackend: Send + Sync {
    /// Read data for an instrument.
    fn read(
        &self,
        instrument: &Instrument,
        frequency: Frequency,
        start_date: TradingDate,
        end_date: TradingDate,
        fields: &[String],
    ) -> Result<DataFrame>;

    /// Write data for an instrument.
    fn write(&self, instrument: &Instrument, frequency: Frequency, data: &DataFrame) -> Result<()>;

    /// Check if data exists for an instrument.
    fn exists(&self, instrument: &Instrument, frequency: Frequency) -> bool;

    /// List available instruments.
    fn list_instruments(&self, frequency: Frequency) -> Result<Vec<Instrument>>;

    /// Get the date range available for an instrument.
    fn date_range(
        &self,
        instrument: &Instrument,
        frequency: Frequency,
    ) -> Result<(TradingDate, TradingDate)>;
}

/// CSV storage backend.
pub struct CsvStorage {
    base_path: PathBuf,
}

impl CsvStorage {
    /// Create a new CSV storage backend.
    pub fn new(base_path: impl Into<PathBuf>) -> Self {
        CsvStorage {
            base_path: base_path.into(),
        }
    }

    fn get_file_path(&self, instrument: &Instrument, frequency: Frequency) -> PathBuf {
        self.base_path
            .join(frequency.to_qlib_str())
            .join(format!("{}.csv", instrument.code()))
    }
}

impl StorageBackend for CsvStorage {
    fn read(
        &self,
        instrument: &Instrument,
        frequency: Frequency,
        start_date: TradingDate,
        end_date: TradingDate,
        fields: &[String],
    ) -> Result<DataFrame> {
        let path = self.get_file_path(instrument, frequency);
        debug!("Reading CSV from {:?}", path);

        if !path.exists() {
            return Err(Error::DataNotFound(format!(
                "No data file for {} at {:?}",
                instrument, path
            )));
        }

        let df = CsvReadOptions::default()
            .with_has_header(true)
            .try_into_reader_with_file_path(Some(path.clone()))
            .map_err(|e| Error::DataProvider(format!("Failed to create CSV reader: {e}")))?
            .finish()
            .map_err(|e| Error::DataProvider(format!("Failed to read CSV: {e}")))?;

        // Filter by date range
        let df = filter_by_date_range(df, start_date, end_date)?;

        // Select requested fields (plus date column)
        let df = select_fields(df, fields)?;

        Ok(df)
    }

    fn write(&self, instrument: &Instrument, frequency: Frequency, data: &DataFrame) -> Result<()> {
        let path = self.get_file_path(instrument, frequency);

        // Create directory if needed
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }

        let file = File::create(&path)?;
        let mut writer = CsvWriter::new(file);
        writer
            .finish(&mut data.clone())
            .map_err(|e| Error::DataProvider(format!("Failed to write CSV: {e}")))?;

        Ok(())
    }

    fn exists(&self, instrument: &Instrument, frequency: Frequency) -> bool {
        self.get_file_path(instrument, frequency).exists()
    }

    fn list_instruments(&self, frequency: Frequency) -> Result<Vec<Instrument>> {
        let dir = self.base_path.join(frequency.to_qlib_str());
        if !dir.exists() {
            return Ok(Vec::new());
        }

        let mut instruments = Vec::new();
        for entry in std::fs::read_dir(&dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().is_some_and(|ext| ext == "csv") {
                if let Some(stem) = path.file_stem() {
                    if let Some(name) = stem.to_str() {
                        if let Ok(inst) = name.parse::<Instrument>() {
                            instruments.push(inst);
                        }
                    }
                }
            }
        }
        Ok(instruments)
    }

    fn date_range(
        &self,
        instrument: &Instrument,
        frequency: Frequency,
    ) -> Result<(TradingDate, TradingDate)> {
        let path = self.get_file_path(instrument, frequency);
        let df = CsvReadOptions::default()
            .with_has_header(true)
            .try_into_reader_with_file_path(Some(path))
            .map_err(|e| Error::DataProvider(format!("Failed to create CSV reader: {e}")))?
            .finish()
            .map_err(|e| Error::DataProvider(format!("Failed to read CSV: {e}")))?;

        get_date_range_from_df(&df)
    }
}

/// Parquet storage backend.
pub struct ParquetStorage {
    base_path: PathBuf,
}

impl ParquetStorage {
    /// Create a new Parquet storage backend.
    pub fn new(base_path: impl Into<PathBuf>) -> Self {
        ParquetStorage {
            base_path: base_path.into(),
        }
    }

    fn get_file_path(&self, instrument: &Instrument, frequency: Frequency) -> PathBuf {
        self.base_path
            .join(frequency.to_qlib_str())
            .join(format!("{}.parquet", instrument.code()))
    }
}

impl StorageBackend for ParquetStorage {
    fn read(
        &self,
        instrument: &Instrument,
        frequency: Frequency,
        start_date: TradingDate,
        end_date: TradingDate,
        fields: &[String],
    ) -> Result<DataFrame> {
        let path = self.get_file_path(instrument, frequency);
        debug!("Reading Parquet from {:?}", path);

        if !path.exists() {
            return Err(Error::DataNotFound(format!(
                "No data file for {} at {:?}",
                instrument, path
            )));
        }

        let file = File::open(&path)?;
        let df = ParquetReader::new(file)
            .finish()
            .map_err(|e| Error::DataProvider(format!("Failed to read Parquet: {e}")))?;

        let df = filter_by_date_range(df, start_date, end_date)?;
        let df = select_fields(df, fields)?;

        Ok(df)
    }

    fn write(&self, instrument: &Instrument, frequency: Frequency, data: &DataFrame) -> Result<()> {
        let path = self.get_file_path(instrument, frequency);

        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }

        let file = File::create(&path)?;
        ParquetWriter::new(file)
            .finish(&mut data.clone())
            .map_err(|e| Error::DataProvider(format!("Failed to write Parquet: {e}")))?;

        Ok(())
    }

    fn exists(&self, instrument: &Instrument, frequency: Frequency) -> bool {
        self.get_file_path(instrument, frequency).exists()
    }

    fn list_instruments(&self, frequency: Frequency) -> Result<Vec<Instrument>> {
        let dir = self.base_path.join(frequency.to_qlib_str());
        if !dir.exists() {
            return Ok(Vec::new());
        }

        let mut instruments = Vec::new();
        for entry in std::fs::read_dir(&dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().is_some_and(|ext| ext == "parquet") {
                if let Some(stem) = path.file_stem() {
                    if let Some(name) = stem.to_str() {
                        if let Ok(inst) = name.parse::<Instrument>() {
                            instruments.push(inst);
                        }
                    }
                }
            }
        }
        Ok(instruments)
    }

    fn date_range(
        &self,
        instrument: &Instrument,
        frequency: Frequency,
    ) -> Result<(TradingDate, TradingDate)> {
        let path = self.get_file_path(instrument, frequency);
        let file = File::open(&path)?;
        let df = ParquetReader::new(file)
            .finish()
            .map_err(|e| Error::DataProvider(format!("Failed to read Parquet: {e}")))?;

        get_date_range_from_df(&df)
    }
}

/// Qlib binary storage format.
///
/// The Qlib binary format stores each field as a separate .bin file:
/// - Uses float32 for compact storage
/// - Column-oriented for efficient reads
/// - Memory-mappable for large datasets
///
/// Directory structure:
/// ```text
/// base_path/
///   {frequency}/
///     {instrument}/
///       {field}.bin     # Raw float32 values
///       calendar.txt    # Trading dates index
/// ```
pub struct QlibBinaryStorage {
    base_path: PathBuf,
}

impl QlibBinaryStorage {
    /// Create a new Qlib binary storage backend.
    pub fn new(base_path: impl Into<PathBuf>) -> Self {
        QlibBinaryStorage {
            base_path: base_path.into(),
        }
    }

    fn get_instrument_dir(&self, instrument: &Instrument, frequency: Frequency) -> PathBuf {
        self.base_path
            .join(frequency.to_qlib_str())
            .join(instrument.code())
    }

    fn get_field_path(
        &self,
        instrument: &Instrument,
        frequency: Frequency,
        field: &str,
    ) -> PathBuf {
        self.get_instrument_dir(instrument, frequency)
            .join(format!("{field}.bin"))
    }

    fn get_calendar_path(&self, instrument: &Instrument, frequency: Frequency) -> PathBuf {
        self.get_instrument_dir(instrument, frequency)
            .join("calendar.txt")
    }

    fn read_calendar(
        &self,
        instrument: &Instrument,
        frequency: Frequency,
    ) -> Result<Vec<TradingDate>> {
        let path = self.get_calendar_path(instrument, frequency);
        let content = std::fs::read_to_string(&path)?;

        content
            .lines()
            .filter(|line| !line.trim().is_empty())
            .map(|line| {
                line.parse::<TradingDate>()
                    .map_err(|e| Error::DataProvider(format!("Invalid date in calendar: {e}")))
            })
            .collect()
    }

    fn write_calendar(
        &self,
        instrument: &Instrument,
        frequency: Frequency,
        dates: &[TradingDate],
    ) -> Result<()> {
        let path = self.get_calendar_path(instrument, frequency);
        let content: String = dates
            .iter()
            .map(|d| d.to_string_compact())
            .collect::<Vec<_>>()
            .join("\n");

        std::fs::write(&path, content)?;
        Ok(())
    }

    fn read_field_data(
        &self,
        instrument: &Instrument,
        frequency: Frequency,
        field: &str,
    ) -> Result<Vec<f32>> {
        let path = self.get_field_path(instrument, frequency, field);

        if !path.exists() {
            return Err(Error::DataNotFound(format!(
                "Field {} not found for {}",
                field, instrument
            )));
        }

        let file = File::open(&path)?;
        let mmap = unsafe { Mmap::map(&file)? };

        let num_values = mmap.len() / 4; // f32 = 4 bytes
        let mut values = Vec::with_capacity(num_values);
        let mut cursor = std::io::Cursor::new(&mmap[..]);

        for _ in 0..num_values {
            values.push(cursor.read_f32::<LittleEndian>()?);
        }

        Ok(values)
    }

    fn write_field_data(
        &self,
        instrument: &Instrument,
        frequency: Frequency,
        field: &str,
        data: &[f32],
    ) -> Result<()> {
        let path = self.get_field_path(instrument, frequency, field);

        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }

        let file = File::create(&path)?;
        let mut writer = BufWriter::new(file);

        for &value in data {
            writer.write_f32::<LittleEndian>(value)?;
        }

        writer.flush()?;
        Ok(())
    }
}

impl StorageBackend for QlibBinaryStorage {
    fn read(
        &self,
        instrument: &Instrument,
        frequency: Frequency,
        start_date: TradingDate,
        end_date: TradingDate,
        fields: &[String],
    ) -> Result<DataFrame> {
        debug!("Reading Qlib binary for {}", instrument);

        let calendar = self.read_calendar(instrument, frequency)?;

        // Find date range indices
        let start_idx = calendar.iter().position(|&d| d >= start_date).unwrap_or(0);
        let end_idx = calendar
            .iter()
            .rposition(|&d| d <= end_date)
            .unwrap_or(calendar.len().saturating_sub(1));

        if start_idx > end_idx {
            return Err(Error::DataNotFound("No data in date range".to_string()));
        }

        let date_slice: Vec<String> = calendar[start_idx..=end_idx]
            .iter()
            .map(|d| d.to_string_iso())
            .collect();

        let mut columns: Vec<Column> = vec![Series::new("date".into(), &date_slice).into()];

        for field in fields {
            if field == "date" || field == "datetime" {
                continue;
            }
            let all_data = self.read_field_data(instrument, frequency, field)?;
            let field_slice: Vec<f64> = all_data[start_idx..=end_idx]
                .iter()
                .map(|&v| v as f64)
                .collect();
            columns.push(Series::new(field.as_str().into(), &field_slice).into());
        }

        DataFrame::new(columns)
            .map_err(|e| Error::DataProvider(format!("Failed to create DataFrame: {e}")))
    }

    fn write(&self, instrument: &Instrument, frequency: Frequency, data: &DataFrame) -> Result<()> {
        let dir = self.get_instrument_dir(instrument, frequency);
        std::fs::create_dir_all(&dir)?;

        // Extract and write calendar
        let date_col = data
            .column("date")
            .map_err(|_| Error::DataProvider("Missing date column".to_string()))?;

        let dates: Vec<TradingDate> = date_col
            .str()
            .map_err(|e| Error::DataProvider(format!("Date column not string: {e}")))?
            .into_iter()
            .filter_map(|opt| opt.and_then(|s| s.parse().ok()))
            .collect();

        self.write_calendar(instrument, frequency, &dates)?;

        // Write each field
        for col_name in data.get_column_names() {
            if col_name == "date" || col_name == "datetime" {
                continue;
            }

            let col = data.column(col_name).unwrap();
            let values: Vec<f32> = col
                .cast(&DataType::Float64)
                .map_err(|e| Error::DataProvider(format!("Cast error: {e}")))?
                .f64()
                .map_err(|e| Error::DataProvider(format!("Float conversion error: {e}")))?
                .into_iter()
                .map(|opt| opt.unwrap_or(f64::NAN) as f32)
                .collect();

            self.write_field_data(instrument, frequency, col_name, &values)?;
        }

        Ok(())
    }

    fn exists(&self, instrument: &Instrument, frequency: Frequency) -> bool {
        self.get_calendar_path(instrument, frequency).exists()
    }

    fn list_instruments(&self, frequency: Frequency) -> Result<Vec<Instrument>> {
        let dir = self.base_path.join(frequency.to_qlib_str());
        if !dir.exists() {
            return Ok(Vec::new());
        }

        let mut instruments = Vec::new();
        for entry in std::fs::read_dir(&dir)? {
            let entry = entry?;
            if entry.path().is_dir() {
                if let Some(name) = entry.file_name().to_str() {
                    if let Ok(inst) = name.parse::<Instrument>() {
                        instruments.push(inst);
                    }
                }
            }
        }
        Ok(instruments)
    }

    fn date_range(
        &self,
        instrument: &Instrument,
        frequency: Frequency,
    ) -> Result<(TradingDate, TradingDate)> {
        let calendar = self.read_calendar(instrument, frequency)?;
        if calendar.is_empty() {
            return Err(Error::DataNotFound("Empty calendar".to_string()));
        }

        Ok((calendar[0], calendar[calendar.len() - 1]))
    }
}

/// Combined storage that delegates to the appropriate backend.
pub struct Storage {
    csv: Option<CsvStorage>,
    parquet: Option<ParquetStorage>,
    qlib_binary: Option<QlibBinaryStorage>,
    default_format: StorageFormat,
}

impl Storage {
    /// Create a new storage with all backends.
    pub fn new(base_path: impl Into<PathBuf>, default_format: StorageFormat) -> Self {
        let base_path = base_path.into();
        Storage {
            csv: Some(CsvStorage::new(base_path.join("csv"))),
            parquet: Some(ParquetStorage::new(base_path.join("parquet"))),
            qlib_binary: Some(QlibBinaryStorage::new(base_path.join("bin"))),
            default_format,
        }
    }

    /// Create storage with only CSV backend.
    pub fn csv_only(base_path: impl Into<PathBuf>) -> Self {
        Storage {
            csv: Some(CsvStorage::new(base_path)),
            parquet: None,
            qlib_binary: None,
            default_format: StorageFormat::Csv,
        }
    }

    /// Create storage with only Parquet backend.
    pub fn parquet_only(base_path: impl Into<PathBuf>) -> Self {
        Storage {
            csv: None,
            parquet: Some(ParquetStorage::new(base_path)),
            qlib_binary: None,
            default_format: StorageFormat::Parquet,
        }
    }

    /// Create storage with only Qlib binary backend.
    pub fn qlib_binary_only(base_path: impl Into<PathBuf>) -> Self {
        Storage {
            csv: None,
            parquet: None,
            qlib_binary: Some(QlibBinaryStorage::new(base_path)),
            default_format: StorageFormat::QlibBinary,
        }
    }

    /// Read data using the specified format.
    pub fn read(
        &self,
        instrument: &Instrument,
        frequency: Frequency,
        start_date: TradingDate,
        end_date: TradingDate,
        fields: &[String],
        format: Option<StorageFormat>,
    ) -> Result<DataFrame> {
        let format = format.unwrap_or(self.default_format);

        match format {
            StorageFormat::Csv => self
                .csv
                .as_ref()
                .ok_or_else(|| Error::DataProvider("CSV storage not configured".to_string()))?
                .read(instrument, frequency, start_date, end_date, fields),
            StorageFormat::Parquet => self
                .parquet
                .as_ref()
                .ok_or_else(|| Error::DataProvider("Parquet storage not configured".to_string()))?
                .read(instrument, frequency, start_date, end_date, fields),
            StorageFormat::QlibBinary => self
                .qlib_binary
                .as_ref()
                .ok_or_else(|| {
                    Error::DataProvider("Qlib binary storage not configured".to_string())
                })?
                .read(instrument, frequency, start_date, end_date, fields),
        }
    }

    /// Write data using the specified format.
    pub fn write(
        &self,
        instrument: &Instrument,
        frequency: Frequency,
        data: &DataFrame,
        format: Option<StorageFormat>,
    ) -> Result<()> {
        let format = format.unwrap_or(self.default_format);

        match format {
            StorageFormat::Csv => self
                .csv
                .as_ref()
                .ok_or_else(|| Error::DataProvider("CSV storage not configured".to_string()))?
                .write(instrument, frequency, data),
            StorageFormat::Parquet => self
                .parquet
                .as_ref()
                .ok_or_else(|| Error::DataProvider("Parquet storage not configured".to_string()))?
                .write(instrument, frequency, data),
            StorageFormat::QlibBinary => self
                .qlib_binary
                .as_ref()
                .ok_or_else(|| {
                    Error::DataProvider("Qlib binary storage not configured".to_string())
                })?
                .write(instrument, frequency, data),
        }
    }
}

// Helper functions

fn has_column(df: &DataFrame, name: &str) -> bool {
    df.get_column_names().iter().any(|c| c.as_str() == name)
}

fn filter_by_date_range(
    df: DataFrame,
    start_date: TradingDate,
    end_date: TradingDate,
) -> Result<DataFrame> {
    // Try to find date column
    let date_col_name = if has_column(&df, "date") {
        "date"
    } else if has_column(&df, "datetime") {
        "datetime"
    } else {
        warn!("No date column found, returning full DataFrame");
        return Ok(df);
    };

    let start_str = start_date.to_string_iso();
    let end_str = end_date.to_string_iso();

    let mask = df
        .column(date_col_name)
        .map_err(|e| Error::DataProvider(format!("Failed to get date column: {e}")))?
        .str()
        .map_err(|e| Error::DataProvider(format!("Date column not string: {e}")))?
        .into_iter()
        .map(|opt| opt.is_some_and(|s| s >= start_str.as_str() && s <= end_str.as_str()))
        .collect::<BooleanChunked>();

    df.filter(&mask)
        .map_err(|e| Error::DataProvider(format!("Failed to filter by date: {e}")))
}

fn select_fields(df: DataFrame, fields: &[String]) -> Result<DataFrame> {
    if fields.is_empty() {
        return Ok(df);
    }

    let mut columns = vec!["date".to_string()];
    for field in fields {
        if field != "date" && field != "datetime" && has_column(&df, field) {
            columns.push(field.clone());
        }
    }

    df.select(columns.iter().map(|s| s.as_str()))
        .map_err(|e| Error::DataProvider(format!("Failed to select fields: {e}")))
}

fn get_date_range_from_df(df: &DataFrame) -> Result<(TradingDate, TradingDate)> {
    let date_col_name = if has_column(df, "date") {
        "date"
    } else if has_column(df, "datetime") {
        "datetime"
    } else {
        return Err(Error::DataProvider("No date column found".to_string()));
    };

    let dates = df
        .column(date_col_name)
        .map_err(|e| Error::DataProvider(format!("Failed to get date column: {e}")))?
        .str()
        .map_err(|e| Error::DataProvider(format!("Date column not string: {e}")))?;

    let first = dates
        .get(0)
        .ok_or_else(|| Error::DataNotFound("Empty DataFrame".to_string()))?;
    let last = dates
        .get(dates.len() - 1)
        .ok_or_else(|| Error::DataNotFound("Empty DataFrame".to_string()))?;

    let start: TradingDate = first
        .parse()
        .map_err(|e| Error::DataProvider(format!("Invalid start date: {e}")))?;
    let end: TradingDate = last
        .parse()
        .map_err(|e| Error::DataProvider(format!("Invalid end date: {e}")))?;

    Ok((start, end))
}

#[cfg(test)]
mod tests {
    use super::*;
    use qlib_core::Exchange;
    use tempfile::TempDir;

    fn create_test_df() -> DataFrame {
        DataFrame::new(vec![
            Series::new("date".into(), &["2024-01-02", "2024-01-03", "2024-01-04"]).into(),
            Series::new("open".into(), &[100.0f64, 101.0, 102.0]).into(),
            Series::new("high".into(), &[105.0f64, 106.0, 107.0]).into(),
            Series::new("low".into(), &[99.0f64, 100.0, 101.0]).into(),
            Series::new("close".into(), &[104.0f64, 105.0, 106.0]).into(),
            Series::new("volume".into(), &[1000000u64, 1100000, 1200000]).into(),
        ])
        .unwrap()
    }

    #[test]
    fn test_csv_storage() {
        let tmp_dir = TempDir::new().unwrap();
        let storage = CsvStorage::new(tmp_dir.path());

        let inst = Instrument::new("AAPL", Exchange::NASDAQ);
        let df = create_test_df();

        // Write
        storage.write(&inst, Frequency::Day, &df).unwrap();
        assert!(storage.exists(&inst, Frequency::Day));

        // Read
        let start = TradingDate::new(2024, 1, 1).unwrap();
        let end = TradingDate::new(2024, 1, 31).unwrap();
        let read_df = storage
            .read(&inst, Frequency::Day, start, end, &["close".to_string()])
            .unwrap();

        assert_eq!(read_df.height(), 3);
        assert!(read_df
            .get_column_names()
            .iter()
            .any(|c| c.as_str() == "close"));
    }

    #[test]
    fn test_parquet_storage() {
        let tmp_dir = TempDir::new().unwrap();
        let storage = ParquetStorage::new(tmp_dir.path());

        let inst = Instrument::new("AAPL", Exchange::NASDAQ);
        let df = create_test_df();

        // Write
        storage.write(&inst, Frequency::Day, &df).unwrap();
        assert!(storage.exists(&inst, Frequency::Day));

        // Read
        let start = TradingDate::new(2024, 1, 1).unwrap();
        let end = TradingDate::new(2024, 1, 31).unwrap();
        let read_df = storage
            .read(&inst, Frequency::Day, start, end, &["close".to_string()])
            .unwrap();

        assert_eq!(read_df.height(), 3);
    }

    #[test]
    fn test_qlib_binary_storage() {
        let tmp_dir = TempDir::new().unwrap();
        let storage = QlibBinaryStorage::new(tmp_dir.path());

        let inst = Instrument::new("AAPL", Exchange::NASDAQ);
        let df = create_test_df();

        // Write
        storage.write(&inst, Frequency::Day, &df).unwrap();
        assert!(storage.exists(&inst, Frequency::Day));

        // Read
        let start = TradingDate::new(2024, 1, 1).unwrap();
        let end = TradingDate::new(2024, 1, 31).unwrap();
        let read_df = storage
            .read(&inst, Frequency::Day, start, end, &["close".to_string()])
            .unwrap();

        assert_eq!(read_df.height(), 3);
    }
}
