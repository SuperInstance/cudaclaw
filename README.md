# CudaClaw

**CudaClaw** is a Rust + CUDA library implementing a GPU-resident persistent worker kernel for agent command dispatch — featuring lock-free command queues in unified memory and warp-level parallelism for the SuperInstance agent fleet.

## Install

```sh
cargo add cudaclaw
```

or in Cargo.toml:

```toml
[dependencies]
cudaclaw = "0.2.2"
```

Latest release: **0.2.2** — [docs.rs](https://docs.rs/cudaclaw) · [source](https://github.com/SuperInstance/cudaclaw) · [CHANGELOG](CHANGELOG.md)

## Version history

| Version | Released | What changed |
|---|---|---|
| 0.2.2 | 2026-12-25 | README: install instructions, the latest version, and a version history. |
| 0.2.1 | 2026-12-25 | The library code is formatted with `cargo fmt`. That is the only change to `src/`, and it is formatting only - the diff is empty when whites |
| 0.2.0 | 2026-12-24 | Released 2026-12-24. |
| 0.1.0 | 2026-04-25 | Released 2026-04-25. |



## Why It Matters

GPU computing for AI agents has traditionally focused on neural network inference (cuDNN, TensorRT). CudaClaw takes a fundamentally different approach: it runs the *agent dispatch loop itself* on the GPU, treating the GPU as a general-purpose parallel agent processor. A persistent CUDA kernel stays resident on the GPU, polling a lock-free command queue in unified memory. This eliminates the kernel-launch overhead (typically 5–20 μs per launch) that dominates latency in traditional host-driven GPU workflows. The design targets sub-microsecond dispatch, with warp-level parallelism servicing 32 agents simultaneously per warp scheduler, and a 10–100× throughput improvement over CPU-based dispatch for fleet-scale simulations of thousands of agents. Those figures are **design targets, not measurements** — see [Performance](#performance) for what this repository actually measures.

## How It Works

**Unified Memory Architecture:**
The command queue is allocated in CUDA Unified Memory via `cust::memory::UnifiedBuffer`. Both CPU and GPU access the same physical memory page — the CUDA driver handles migration and coherence automatically. This enables zero-copy communication:

```
// CPU writes command
queue.commands[0] = Command { op: Add, a: 1.0, b: 2.0 };
queue.status = STATUS_READY;

// GPU polls (persistent kernel)
while (queue->status != STATUS_READY) { __nanosleep(100); }
result = queue->commands[0].a + queue->commands[0].b;
queue->status = STATUS_DONE;
```

**Lock-free queue:**
Head and tail indices use atomic operations (`atomicAdd`, `atomicCAS`) for thread-safe concurrent access. The queue is bounded (ring buffer), preventing unbounded memory growth.

**Persistent worker kernel:**
Unlike the traditional launch-process-terminate cycle, CudaClaw's kernel stays alive indefinitely:

```
__global__ void persistent_worker(CommandQueue* queue) {
    while (true) {
        // Warp-level poll for commands
        if (queue->has_pending()) {
            process_command(queue->dequeue());
        }
        __nanosleep(100); // yield
    }
}
```

**Memory alignment:** All structs use `#[repr(C)]` with explicit alignment matching the CUDA-side definitions. `Command` is 48 bytes. `CommandQueueHost` is 49,192 bytes: a 1,024-slot ring buffer plus the queue's counters. Compile-time assertions verify that the Rust and CUDA layouts agree, and a test checks the two against the kernel header.

## Performance

What this repository measures, and what it only claims:

| Figure | Status |
|---|---|
| Command dispatch latency on the GPU — design target: < 1 μs over the unified-memory path | **Design target.** Not measured here: the GPU path needs CUDA hardware, and nothing in this repository's test suite runs on a GPU. |
| Kernel launch overhead | **Design property.** The worker kernel stays resident, so a command does not pay a launch. |
| Throughput against CPU-based dispatch — design target: 10–100× | **Design target.** No benchmark in this repository compares the two. |
| Host-side queue push latency | **Measured.** `cargo run --bin cudaclaw -- benchmark` times 1,000,000 host-side pushes and writes `latency_report.json`. It measures the host's push into the queue, not the GPU's dispatch of it. |
| Warp utilization | Measured by `GpuMetricsCollector` when a GPU is present. **With no GPU the collector returns simulated numbers**, so the GPU section of that report is not a measurement. |

The `benchmark` subcommand runs without a GPU, and its GPU section is simulated in that case. The GPU benchmarks need the `cuda` feature and CUDA hardware.

## Quick Start

```rust
// This is the host side of the queue, and it runs without a GPU.
// The GPU path needs the CUDA toolkit and the `cuda` feature:
//   cargo run --features cuda

use cudaclaw::cuda_claw::{Command, CommandQueueHost, CommandType};

fn main() {
    let mut queue = CommandQueueHost::default();
    queue.buffer[0] = Command::new(CommandType::NoOp, 0);
    println!("Command queue initialized with {} slots", queue.buffer.len());
}
```

## API

| Module | Description |
|--------|-------------|
| `CommandQueueHost` | Host-side queue representation (mirrors GPU layout) |
| `CudaClawExecutor` | High-level executor with persistent worker kernel |
| `KernelVariant` | PersistentWorker, SpinLockDispatcher variants |
| `LockFreeCommandQueue` | Lock-free ring buffer for concurrent dispatch |
| `GpuMetricsCollector` | Latency and utilization measurement |

## Architecture Notes

CudaClaw provides the **GPU-accelerated agent dispatch layer** for the SuperInstance fleet. Within γ + η = C, it parallelizes the γ-layer computation: thousands of ternary agents ({-1, 0, +1}) are dispatched across GPU warps, each evaluating conservation-law constraints simultaneously. The persistent kernel model ensures that the GPU is always ready to process conservation violations in real-time.

See [ARCHITECTURE.md](https://github.com/SuperInstance/SuperInstance/blob/main/ARCHITECTURE.md).

## References

1. NVIDIA (2024). *CUDA C++ Programming Guide*. Section 6.2: Unified Memory.
2. Herlihy, M. & Shavit, N. (2012). *The Art of Multiprocessor Programming*. Chapter 10: Lock-Free Data Structures.
3. Cook, H. et al. (2013). "A Hardware-Efficient Guide to Persistent GPU Kernels." *HotPar*.

## License

MIT

## Python: text matching for agents

The `cudaclaw` Python package answers one question for an agent loop: *which of the things I know how to do does this
request mean?* It has no dependencies, needs no GPU (it does not use one), and gives the same answer on every machine.

```bash
pip install git+https://github.com/SuperInstance/cudaclaw
```

```python
from cudaclaw import CudaClaw

known = ["bring the intro lights in later", "bring the intro lights in earlier", "hold the haze"]
claw = CudaClaw()
claw.match("could you bring intro lights in later", known)   # Match(candidate='bring the intro lights in later', ...)
claw.match("make it more purple", known)                      # None: nothing is close
claw.match("bring the intro lights in", known)                # None: two are, and it will not guess
claw.match("do not hold the haze", known)                     # None: close, and not the same thing at all
```

| Call | Returns |
|---|---|
| `match(query, candidates, threshold=0.6, margin=0.1)` | the one candidate with the same words, politeness aside, or `None` |
| `match(..., loose=True)` | the closest, if it is clearly closest. For suggestions only |
| `batch_similarity(query, candidates)` | all of them, ranked |
| `similarity(a, b)` | 0 to 1; about 0.5 is nothing in common |
| `generate_embedding(text, dim=128)` | the vector itself |

**It compares spelling, not meaning.** "Earlier" is spelled much like "later", and "do not hold the haze" is nearly "hold the haze". Until 1.2.0 `match` would
take one for the other. Now it answers only when the words are the same, apart from politeness and a plural, and leaves everything else to
`loose=True`, a language model, or a person. This is a known trap for embeddings too:
[negation often barely moves them](https://arxiv.org/abs/2504.00584). From a shell:

```bash
cudaclaw match "bring intro lights in later" --candidates examples/known_requests.txt --json   # exits with 5 if unclear
```

`python examples/agent_router.py` is a complete small agent loop.
[superinstance-pchi-plugins](https://github.com/SuperInstance/superinstance-pchi-plugins) uses it to turn requests into
cue proposals for a live show.

Nothing is sent anywhere unless you set `CUDACLAW_PLATO_URL` or pass `plato_url`.
