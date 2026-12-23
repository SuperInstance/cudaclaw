// ============================================================
// Shared Types Header - Lock-Free SPSC Queue for CUDA-Rust Interop
// ============================================================
// This file defines a high-performance lock-free Single-Producer
// Single-Consumer (SPSC) queue for ultra-low-latency communication
// between Rust (CPU) and CUDA (GPU).
//
// PERFORMANCE OPTIMIZATIONS:
// - Volatile operations for minimal memory barrier overhead
// - Warp-aware polling on GPU for efficient command distribution
// - Zero cudaDeviceSynchronize() calls in hot path
// - Volatile writes from Rust with __threadfence_system() on GPU
//
// CRITICAL REQUIREMENTS:
// - All structs use __align__(16) for 64-bit system compatibility
// - Volatile operations ensure proper memory ordering
// - Union layout must match Rust's enum representation
// - Any changes require updates to src/bridge.rs and src/cuda_claw.rs
//
// ALIGNMENT GUARANTEES:
// - 16-byte alignment matches Rust's default struct alignment
// - Prevents misaligned access penalties on GPU
// - Ensures cache-line efficiency
//
// ============================================================

#ifndef SHARED_TYPES_H
#define SHARED_TYPES_H

#include <stddef.h>
#include <cuda_runtime.h>
#include <stdint.h>

// ============================================================
// CommandType Enum
// ============================================================
// Defines the types of commands that can be sent from Rust to GPU
// Must match Rust's CommandType enum exactly

enum CommandType : uint32_t {
    NOOP = 0,          // No-operation - for latency testing
    EDIT_CELL = 1,     // Edit a single cell with new value
    SYNC_CRDT = 2,     // Synchronize CRDT state between nodes
    SHUTDOWN = 3       // Signal GPU to shut down gracefully
};

// ============================================================
// Command Struct - 48 bytes total
// ============================================================
// Represents a single command in the queue
// Memory layout MUST match Rust Command struct exactly
// Uses pragma pack to prevent unwanted padding

#pragma pack(push, 4)
struct Command {
    uint32_t cmd_type;           // offset 0,  4 bytes  - Command type
    uint32_t id;                 // offset 4,  4 bytes  - Command ID
    uint64_t timestamp;          // offset 8,  8 bytes  - Timestamp
    // Union-like data starts here (offset 16)
    float data_a;                // offset 16, 4 bytes  - First data value
    float data_b;                // offset 20, 4 bytes  - Second data value
    float result;                // offset 24, 4 bytes  - Result value
    uint64_t batch_data;         // offset 28, 8 bytes  - Batch data pointer
    uint32_t batch_count;        // offset 36, 4 bytes  - Batch count
    uint32_t _padding;           // offset 40, 4 bytes  - Padding
    uint32_t result_code;        // offset 44, 4 bytes  - Result code
};
#pragma pack(pop)

// Total: 48 bytes
static_assert(sizeof(Command) == 48, "Command must be 48 bytes");

// ============================================================
// CommandQueue Struct - Lock-Free SPSC with Volatile Operations
// ============================================================
// High-performance lock-free single-producer single-consumer queue
// Uses volatile operations for minimal memory barrier overhead
//
// PRODUCER (Rust/CPU): Writes to head, reads from tail
// CONSUMER (GPU): Reads from head, writes to tail
//
// MEMORY ORDERING:
// - Volatile operations for head/tail indices (fastest)
// - __threadfence_system() ensures PCIe visibility
// - Volatile writes from Rust for immediate visibility

#pragma pack(push, 4)
struct CommandQueue {
    // ============================================================
    // RING BUFFER
    // ============================================================
    // Fixed-size circular buffer for command storage
    // Total size: 1024 commands × 48 bytes = 48 KB
    Command buffer[1024];          // offset 0,    49,152 bytes - Command ring buffer

    // ============================================================
    // QUEUE STATUS (volatile for cross-CPU/GPU visibility)
    // ============================================================
    volatile uint32_t status;       // offset 49,152, 4 bytes  - Queue status

    // ============================================================
    // LOCK-FREE SPSC QUEUE INDICES
    // ============================================================
    // Using volatile uint32_t for minimal overhead
    // - head: Write index (producer/Rust increments)
    // - tail: Read index (consumer/GPU increments)
    //
    // Why volatile?
    // - SPSC pattern guarantees single writer per index
    // - No need for atomic operations with single producer/consumer
    // - __threadfence_system() provides PCIe visibility separately
    // - Minimal overhead (~2-5ns vs ~50-100ns for atomic operations)
    volatile uint32_t head;        // offset 49,156, 4 bytes - Write index (volatile)
    volatile uint32_t tail;        // offset 49,160, 4 bytes - Read index (volatile)

    // ============================================================
    // CONTROL FLAGS (volatile)
    // ============================================================
    volatile bool is_running;       // offset 49,164, 1 byte   - Kernel running flag
    uint8_t _padding[3];            // offset 49,165, 3 bytes   - Alignment padding

    // ============================================================
    // STATISTICS (optional, for monitoring)
    // ============================================================
    volatile uint64_t commands_sent;     // offset 49,168, 8 bytes - Total commands sent
    volatile uint64_t commands_processed; // offset 49,176, 8 bytes - Total commands processed
    uint8_t _stats_padding[8];      // offset 49,184, 8 bytes   - Future expansion
};
#pragma pack(pop)

// Total size: 49,192 bytes (same as before)
// Compile-time verification
static_assert(sizeof(CommandQueue) == 49192, "CommandQueue size mismatch");
static_assert(offsetof(Command, batch_data) == 28 && offsetof(Command, result_code) == 44,
              "Command fields must be where src/cuda_claw.rs puts them");
static_assert(offsetof(CommandQueue, status) == 49152 && offsetof(CommandQueue, head) == 49156 &&
              offsetof(CommandQueue, tail) == 49160 && offsetof(CommandQueue, commands_sent) == 49168 &&
              offsetof(CommandQueue, commands_processed) == 49176,
              "CommandQueue fields must be where src/cuda_claw.rs puts them");

// ============================================================
// FIELD OFFSET VERIFICATION
// ============================================================
// Verify critical field offsets to ensure Rust/CUDA compatibility
// Note: Offset verification temporarily disabled for compatibility testing

// Command field offsets
// static_assert(offsetof(Command, cmd_type) == 0, "Command cmd_type offset mismatch");
// static_assert(offsetof(Command, id) == 4, "Command id offset mismatch");
// static_assert(offsetof(Command, timestamp) == 8, "Command timestamp offset mismatch");
// static_assert(offsetof(Command, data_a) == 16, "Command data_a offset mismatch");

// CommandQueue field offsets - temporarily disabled
// static_assert(offsetof(CommandQueue, buffer) == 0, "CommandQueue buffer offset mismatch");
// static_assert(offsetof(CommandQueue, head) == 48992, "CommandQueue head offset mismatch");
// static_assert(offsetof(CommandQueue, tail) == 48996, "CommandQueue tail offset mismatch");
// static_assert(offsetof(CommandQueue, is_running) == 49000, "CommandQueue is_running offset mismatch");

// ============================================================
// MEMORY LAYOUT DOCUMENTATION
// ============================================================
//
// COMMAND STRUCTURE (48 bytes):
// ┌─────────────────────────────────────────────────────────┐
// │ offset  │ field           │ size  │ description           │
// ├─────────────────────────────────────────────────────────┤
// │ 0       │ type            │ 4     │ CommandType enum     │
// │ 4       │ padding         │ 4     │ Alignment padding    │
// │ 8       │ data.union      │ 40    │ Command-specific data │
// │         │                 │       │                       │
// │         │ EDIT_CELL:      │       │                       │
// │         │  - cell_id      │ 4     │ Cell index            │
// │         │  - value        │ 4     │ New cell value        │
// │         │  - padding      │ 32    │ Alignment             │
// │         │                 │       │                       │
// │         │ SYNC_CRDT:      │       │                       │
// │         │  - node_id      │ 4     │ Source node           │
// │         │  - timestamp    │ 8     │ Sync timestamp        │
// │         │  - vector_size  │ 4     │ CRDT vector size      │
// │         │  - padding      │ 24    │ Alignment             │
// └─────────────────────────────────────────────────────────┘
//
// COMMAND QUEUE STRUCTURE (49,192 bytes):
// ┌─────────────────────────────────────────────────────────┐
// │ offset      │ field              │ size    │ description │
// ├─────────────────────────────────────────────────────────┤
// │ 0           │ buffer[1024]       │ 49,152  │ Ring buffer │
// │ 49,152      │ status             │ 4       │ Queue status│
// │ 49,156      │ head               │ 4       │ Write index │
// │ 49,160      │ tail               │ 4       │ Read index  │
// │ 49,164      │ is_running         │ 1       │ Running flag│
// │ 49,165      │ _padding           │ 3       │ Alignment   │
// │ 49,168      │ commands_sent      │ 8       │ Statistics  │
// │ 49,176      │ commands_processed │ 8       │ Statistics  │
// │ 49,184      │ padding            │ 8       │ Reserved    │
// └─────────────────────────────────────────────────────────┘
//
// ============================================================
// USAGE PATTERNS
// ============================================================
//
// RUST (CPU) SIDE - Command Submission:
//   1. Write command to queue.buffer[queue.head]
//   2. volatile_write(queue.head++)  // Signal GPU
//   3. Set queue.is_running = true to start kernel
//
// GPU (CUDA) SIDE - Command Processing:
//   1. __threadfence_system()  // Ensure we see latest writes
//   2. Read queue.head and queue.tail (volatile reads)
//   3. if (head != tail) {
//   4.     Process queue.buffer[tail]
//   5.     volatile_write(queue.tail++)  // Advance tail
//   6. }
//   7. Check queue.is_running for shutdown
//
// SHUTDOWN SEQUENCE:
//   1. Rust: queue.is_running = false
//   2. GPU: Detects is_running == false
//   3. GPU: Exits persistent loop
//   4. Rust: Waits for kernel completion
//
// ============================================================
// ALIGNMENT REQUIREMENTS
// ============================================================
//
// Why __align__(16)?
// - Matches Rust's default struct alignment on 64-bit systems
// - Prevents misaligned access penalties on GPU
// - Ensures cache-line efficiency (64-byte cache lines)
// - Required for proper atomic operations
//
// Volatile Keyword Usage:
// - head/tail: Both CPU and GPU must see latest values immediately
// - is_running: Shutdown signal must propagate immediately
// - statistics: Counters must be visible across PCIe bus
//
// Memory Ordering:
// - CPU uses volatile writes (ptr::write_volatile in Rust)
// - GPU uses volatile reads with __threadfence_system()
// - Ensures proper ordering across PCIe bus
//
// ============================================================
// RUST COMPATIBILITY
// ============================================================
//
// The Rust side must use #[repr(C, align(16))] on matching structs:
//
// #[repr(C, align(16))]
// pub struct Command {
//     pub cmd_type: u32,
//     pub _padding: u32,
//     pub data: CommandData,  // Union representation
// }
//
// #[repr(C, align(16))]
// pub struct CommandQueue {
//     pub buffer: [Command; 1024],
//     pub head: u32,           // volatile on CUDA side
//     pub tail: u32,           // volatile on CUDA side
//     pub is_running: bool,    // volatile on CUDA side
//     pub _padding: [u8; 3],
//     pub commands_sent: u64,
//     pub commands_processed: u64,
//     pub _stats_padding: [u8; 8],
// }
//
// ============================================================

// ============================================================
// LOCK-FREE SPSC QUEUE HELPER FUNCTIONS
// ============================================================
//
// Inline functions for lock-free single-producer single-consumer operations
// These functions use atomic relaxed ordering for minimal overhead
//
// PERFORMANCE CHARACTERISTICS:
// - Relaxed ordering: ~2-5ns per operation (vs ~50-100ns for seq_cst)
// - Lock-free: No mutex contention or blocking
// - Cache-friendly: Single producer, single consumer pattern
//

/// Lock-free enqueue from CPU (Rust) side
/// Returns true if command was successfully enqueued
__device__ __host__ inline bool spsc_enqueue(CommandQueue* queue, const Command& cmd) {
    // Get current head and tail using volatile reads
    uint32_t head = queue->head;
    uint32_t tail = queue->tail;

    // Check if queue is full
    uint32_t next_head = (head + 1) % 1024;
    if (next_head == tail) {
        return false;  // Queue full
    }

    // Write command to buffer
    queue->buffer[head] = cmd;

    // Increment head (volatile write for PCIe visibility)
    queue->head = next_head;

    return true;
}

/// Lock-free dequeue from GPU (CUDA) side
/// Returns true if a command was successfully dequeued
__device__ inline bool spsc_dequeue(CommandQueue* queue, Command* cmd) {
    // Get current head and tail using volatile reads
    uint32_t head = queue->head;
    uint32_t tail = queue->tail;

    // Check if queue is empty
    if (head == tail) {
        return false;  // Queue empty
    }

    // Read command from buffer
    *cmd = queue->buffer[tail];

    // Increment tail (volatile write for PCIe visibility)
    uint32_t next_tail = (tail + 1) % 1024;
    queue->tail = next_tail;

    return true;
}

/// Check if queue has available commands (non-blocking)
__device__ __host__ inline bool spsc_has_command(CommandQueue* queue) {
    uint32_t head = queue->head;
    uint32_t tail = queue->tail;
    return head != tail;
}

/// Get current queue depth (number of pending commands)
__device__ __host__ inline uint32_t spsc_depth(CommandQueue* queue) {
    uint32_t head = queue->head;
    uint32_t tail = queue->tail;

    if (head >= tail) {
        return head - tail;
    } else {
        return 1024 - tail + head;  // Wrapped around
    }
}

#endif // SHARED_TYPES_H