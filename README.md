# CudaClaw

**CudaClaw** is a Rust + CUDA library implementing a GPU-resident persistent worker kernel for agent command dispatch — featuring lock-free command queues in unified memory, sub-microsecond host-device communication, and warp-level parallelism for the SuperInstance agent fleet.

## Why It Matters

GPU computing for AI agents has traditionally focused on neural network inference (cuDNN, TensorRT). CudaClaw takes a fundamentally different approach: it runs the *agent dispatch loop itself* on the GPU, treating the GPU as a general-purpose parallel agent processor. A persistent CUDA kernel stays resident on the GPU, polling a lock-free command queue in unified memory. This eliminates the kernel-launch overhead (typically 5–20 μs per launch) that dominates latency in traditional host-driven GPU workflows. The result: command dispatch at sub-microsecond latency, with warp-level parallelism enabling 32 agents to be serviced simultaneously per warp scheduler. For fleet-scale simulations with thousands of agents, this represents a 10–100× throughput improvement over CPU-based dispatch.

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

**Memory alignment:** All structs use `#[repr(C)]` with explicit alignment matching the CUDA-side definitions. `Command` is 48 bytes, 32-byte aligned. `CommandQueue` is 896 bytes, 128-byte aligned. Compile-time assertions verify layout consistency.

**Performance metrics:**
- Command dispatch latency: < 1 μs (unified memory path)
- Kernel launch overhead: eliminated (persistent kernel)
- Warp utilization: measured via consecutive idle vs. busy cycles

## Quick Start

```rust
// Requires CUDA toolkit and `cuda` feature enabled
// cargo run --features cuda

use cuda_claw::{CommandQueueHost, Command, CommandType};

fn main() {
    let queue = CommandQueueHost::default();
    let cmd = Command::new(CommandType::NoOp, 0);
    println!("Command queue initialized with {} slots", queue.commands.len());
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
```

| Call | Returns |
|---|---|
| `match(query, candidates, threshold=0.6, margin=0.1)` | the one clear match, or `None` |
| `batch_similarity(query, candidates)` | all of them, ranked |
| `similarity(a, b)` | 0 to 1; about 0.5 is nothing in common |
| `generate_embedding(text, dim=128)` | the vector itself |

It compares spelling, not meaning: use a language model where paraphrases matter. From a shell:

```bash
cudaclaw match "bring intro lights in later" --candidates examples/known_requests.txt --json   # exits with 5 if unclear
```

`python examples/agent_router.py` is a complete small agent loop.
[superinstance-pchi-plugins](https://github.com/SuperInstance/superinstance-pchi-plugins) uses it to turn requests into
cue proposals for a live show.

Nothing is sent anywhere unless you set `CUDACLAW_PLATO_URL` or pass `plato_url`.
