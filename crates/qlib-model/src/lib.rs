//! ML model framework for qlib.
//!
//! This crate provides:
//! - Model traits (BaseModel, TrainableModel)
//! - Dataset abstraction for training and inference
//! - Processors for data normalization and feature engineering
//! - Model evaluation utilities

mod dataset;
mod model;
mod processor;

pub use dataset::{Dataset, DatasetBuilder, DatasetConfig, SplitConfig};
pub use model::{
    BaseModel, LinearModel, Model, ModelConfig, ModelOutput, PredictionResult, TrainableModel,
};
pub use processor::{
    CSRankProcessor, ClipProcessor, DropnaProcessor, FillnaProcessor, NormalizationProcessor,
    Processor, ProcessorChain,
};
