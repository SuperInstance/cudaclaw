//! Persistent GPU command dispatch over a lock-free queue in unified memory.
//!
//! Everything that talks to a GPU is behind the `cuda` feature. Without it the queue, the
//! dispatcher and the simulations still build and run on any machine.

#[cfg(feature = "cuda")]
pub mod agent;
#[cfg(feature = "cuda")]
pub mod alignment;
#[cfg(feature = "cuda")]
pub mod bridge;
pub mod constraint_theory;
pub mod cuda_claw;
pub mod dispatcher;
pub mod dna;
pub mod gpu_cell_agent;
pub mod gpu_metrics;
pub mod installer;
pub mod lock_free_queue;
pub mod ml_feedback;
pub mod monitor;
pub mod ramify;
pub mod ramify_monitor;
pub mod runtime;
pub mod spreadsheet_bridge;
#[cfg(feature = "cuda")]
pub mod volatile_dispatcher;
