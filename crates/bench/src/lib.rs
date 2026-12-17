//! `gripmap-bench`: reproduce the published table and score any driver by the whole protocol.
//! See `docs/BENCHMARK.md`.

pub mod driver;
pub mod protocol;
pub mod published;
pub mod scoring;
pub mod stats;
pub mod table;

/// Version of the program and of the result files it writes.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
