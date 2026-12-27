//! Offline audio analysis, mood prediction, and playlist continuation core for NextPlay.
//!
//! Optional population predictions describe rated musical mood, not a listener's felt emotion.

pub mod audio;
pub mod catalog;
pub mod concepts;
pub mod continuation;
pub mod descriptors;
mod dsp;
pub mod model;
pub mod nextplay;
pub mod personal;
pub mod storage;
