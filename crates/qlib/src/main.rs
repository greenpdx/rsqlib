//! Qlib CLI application.

use anyhow::Result;
use clap::{Parser, Subcommand};
use std::path::PathBuf;

/// Qlib - AI-oriented quantitative investment platform
#[derive(Parser)]
#[command(name = "qlib")]
#[command(author, version, about, long_about = None)]
struct Cli {
    /// Configuration file path
    #[arg(short, long, global = true)]
    config: Option<PathBuf>,

    /// Verbosity level
    #[arg(short, long, action = clap::ArgAction::Count, global = true)]
    verbose: u8,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Initialize a new qlib project
    Init {
        /// Project directory
        #[arg(default_value = ".")]
        path: PathBuf,
    },

    /// Run a backtest
    Backtest {
        /// Configuration file
        #[arg(short, long)]
        config: PathBuf,

        /// Output directory for results
        #[arg(short, long, default_value = "./results")]
        output: PathBuf,
    },

    /// Generate a sample configuration file
    GenConfig {
        /// Output path
        #[arg(short, long, default_value = "qlib.yaml")]
        output: PathBuf,

        /// Format (yaml or toml)
        #[arg(short, long, default_value = "yaml")]
        format: String,
    },

    /// Show information about the installation
    Info,
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    // Set up logging based on verbosity
    let log_level = match cli.verbose {
        0 => "warn",
        1 => "info",
        2 => "debug",
        _ => "trace",
    };

    tracing_subscriber::fmt()
        .with_env_filter(format!("qlib={}", log_level))
        .init();

    match cli.command {
        Commands::Init { path } => {
            init_project(&path)?;
        }
        Commands::Backtest { config, output } => {
            run_backtest(&config, &output)?;
        }
        Commands::GenConfig { output, format } => {
            generate_config(&output, &format)?;
        }
        Commands::Info => {
            show_info();
        }
    }

    Ok(())
}

fn init_project(path: &PathBuf) -> Result<()> {
    println!("Initializing qlib project in {:?}", path);

    // Create directory structure
    std::fs::create_dir_all(path.join("data"))?;
    std::fs::create_dir_all(path.join("models"))?;
    std::fs::create_dir_all(path.join("results"))?;
    std::fs::create_dir_all(path.join("configs"))?;

    // Create sample configuration
    let config = qlib::config::create_sample_config();
    config.save_yaml(path.join("configs/default.yaml"))?;

    println!("Created project structure:");
    println!("  data/     - Market data storage");
    println!("  models/   - Trained models");
    println!("  results/  - Backtest results");
    println!("  configs/  - Configuration files");
    println!();
    println!("Edit configs/default.yaml to configure your backtest.");

    Ok(())
}

fn run_backtest(config_path: &PathBuf, output_path: &PathBuf) -> Result<()> {
    println!("Loading configuration from {:?}", config_path);
    let config = qlib::config::QlibConfig::from_file(config_path)?;

    println!(
        "Configuration loaded. Storage: {:?}",
        config.storage.base_path
    );

    // Create output directory
    std::fs::create_dir_all(output_path)?;

    // Placeholder for actual backtest implementation
    println!();
    println!("Backtest Implementation Notes:");
    println!("==============================");
    println!("To run a full backtest, you need to:");
    println!("1. Load market data into the data directory");
    println!("2. Configure features and labels in the config file");
    println!("3. Select or train a model");
    println!("4. Run the backtest engine");
    println!();
    println!("Example code:");
    println!("```rust");
    println!("use qlib::prelude::*;");
    println!();
    println!("// Load data");
    println!("let storage = Storage::csv_only(\"./data\");");
    println!("let provider = FeatureProvider::with_storage(storage);");
    println!();
    println!("// Create strategy");
    println!("let strategy = TopKStrategy::default_config(50);");
    println!();
    println!("// Configure backtest");
    println!("let config = BacktestConfig::new(");
    println!("    1_000_000.0,");
    println!("    TradingDate::new(2023, 1, 1).unwrap(),");
    println!("    TradingDate::new(2023, 12, 31).unwrap(),");
    println!(");");
    println!();
    println!("// Run backtest");
    println!("let mut engine = BacktestEngine::new(config, calendar);");
    println!("let result = engine.run(&strategy)?;");
    println!("```");

    Ok(())
}

fn generate_config(output: &PathBuf, format: &str) -> Result<()> {
    let config = qlib::config::create_sample_config();

    match format.to_lowercase().as_str() {
        "yaml" | "yml" => {
            config.save_yaml(output)?;
        }
        "toml" => {
            config.save_toml(output)?;
        }
        _ => {
            anyhow::bail!("Unknown format: {}. Use 'yaml' or 'toml'", format);
        }
    }

    println!("Generated configuration file: {:?}", output);
    Ok(())
}

fn show_info() {
    println!("Qlib - AI-oriented Quantitative Investment Platform");
    println!("====================================================");
    println!();
    println!("Version: {}", qlib::version());
    println!();
    println!("Components:");
    println!("  qlib-core     - Core types and utilities");
    println!("  qlib-data     - Data storage and feature providers");
    println!("  qlib-expr     - Expression DSL for alpha factors");
    println!("  qlib-model    - ML model framework");
    println!("  qlib-strategy - Trading strategy implementations");
    println!("  qlib-portfolio- Portfolio and account management");
    println!("  qlib-backtest - Backtesting engine");
    println!();
    println!("Supported features:");
    println!("  - CSV, Parquet, and Qlib binary data formats");
    println!("  - Expression DSL: Mean($close, 5) / Std($close, 20)");
    println!("  - Rolling operators: Mean, Sum, Std, EMA, etc.");
    println!("  - Time operators: Ref, Delta");
    println!("  - TopK strategy with configurable parameters");
    println!("  - Commission and slippage models");
    println!("  - Performance metrics: Sharpe, Sortino, Max DD, etc.");
    println!();
    println!("For more information, see: https://github.com/microsoft/qlib");
}
