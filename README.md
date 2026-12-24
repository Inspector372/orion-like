# Orion-like

## Environments

CUDA - 12.8

Architecture - GeForce RTX 3090

g++ - 11 or 13


## Testcases

Each `.cu` file defines kernels and one complete host workload declared in
`testcase.h`. Workloads own allocation, initialization, launches, synchronization,
CPU verification, and cleanup. They contain no scheduler mutexes.

`registry.cpp` maps names to functions and parses workload parameters.
`thread_wrapper()` handles client startup, invokes the selected workload, and
records its result.

## Build and run

Build the scheduler and hooking library:

```sh
make hooking.so threading
```

List available workloads:

```sh
./threading --list
```

Run the same workload in every client:

```sh
LD_PRELOAD=./hooking.so ./threading coverage:4097:3
LD_PRELOAD=./hooking.so ./threading matmul:64:10
```

Use the CUDA toolkit and architecture appropriate to your GPU. Keep build
settings consistent when comparing results.

## Workload parameters

Specifications use this format:

```text
name[:size[:iterations[:work[:seed]]]]
```

* `size`: element count, or square matrix dimension for matmul.
* `iterations`: kernel repetitions. The chained workload launches one initializer
  followed by this many dependent transforms.
* `work`: integer recurrence steps per thread; used only by compute.
* `seed`: deterministic input seed, including zero.

Default workloads and sizes:

| Name         | Default size | Purpose                                       |
| ------------ | -----------: | --------------------------------------------- |
| `coverage`   |         4097 | Detect missing or duplicated execution        |
| `vector_add` |        65536 | Exercise memory traffic and verify addition   |
| `matmul`     |           64 | Verify matrix multiplication with 1D indexing |
| `compute`    |         4096 | Vary arithmetic work per thread               |
| `chained`    |         4097 | Verify dependent kernel execution             |

Defaults for `iterations`, `work`, and `seed` are 1, 256, and 1.

Supported sizes are 1–67108864 elements, or 1–1024 for matmul.
Iterations and work must be within 1–1000000. Large settings can take substantial
time, including CPU verification.

All supplied kernels use 1D grids and 256-thread blocks, aligned with the
scheduler's current 1024-thread atoms.

## Client selection

`threading` accepts:

* No specifications: run coverage with default parameters for every client.
* One specification: run that configuration for every client.
* Exactly `THREAD_NUM` specifications: assign one configuration to each client.

The current configuration uses four clients. Arguments are validated before
scheduler initialization. Workload mismatches or errors produce a nonzero
exit status.

The scheduler runs until all clients finish and queues drain. Use an external
timeout to detect hangs:

```sh
timeout 60s env LD_PRELOAD=./hooking.so ./threading coverage:4097:3
```

## Scheduling scenarios

Compute versus memory:

```sh
LD_PRELOAD=./hooking.so ./threading \
    compute:4096:10:4096 \
    vector_add:1048576:10 \
    compute:4096:10:4096 \
    vector_add:1048576:10
```

Short versus long kernels:

```sh
LD_PRELOAD=./hooking.so ./threading \
    coverage:256:100 \
    compute:16384:10:4096 \
    coverage:256:100 \
    compute:16384:10:4096
```

Ordering and mixed workloads:

```sh
LD_PRELOAD=./hooking.so ./threading \
    chained:4097:10 \
    matmul:64:10 \
    vector_add:65536:10 \
    coverage:4097:10
```

Start with coverage sizes 256, 768, 1024, 1025, 1280, 1792, 2048, 2304,
and 4097 to exercise launches around atom boundaries. Then run the other
workloads individually across clients before trying mixed scenarios.

## Timing and compatibility

The hook redirects kernels to per-client scheduler streams. These tests use a
final device synchronization before reading outputs. Device-wide waits can
include other clients, so whole-function runtime is not isolated GPU latency.

Accurate per-client GPU timing requires events on the scheduler's actual streams.
This correctness suite imposes no performance thresholds or fairness guarantees.

The low-level interception and metadata injection require GPU validation.
Multidimensional, cooperative, and library launches are not covered by these
initial workloads.

## Add a workload

1. Create `testcase/name.cu` with `Result name(const Config&)` and its kernels.
2. Declare the function in `testcase.h`.
3. Add its name, function, and default size to `registry.cpp`.
4. Update parameter validation if it needs different limits or semantics.
5. Run `make threading` to compile and link it.
6. Run the workload across clients, then alongside existing workloads.

The Makefile discovers workload `.cu` files through `TEST_SOURCES`.
`TEST_OBJECTS` must also include `testcase/registry.o`.

Use checked CUDA calls, deterministic per-call inputs, and meaningful output
verification. Resources must outlive all launches. Workload files should expose
their registered function rather than define `main()`.

Exceptions are caught by `thread_wrapper()`, and the common device buffer
releases allocations during exception unwinding.

## Stream, event, and async memory workloads

These workloads build with `vector_add` through the regular CUDA rule.
They use the CUDA Runtime API and require neither cuDNN nor LibTorch.

```sh
make hooking.so threading
./threading --list
LD_PRELOAD=./hooking.so ./threading stream_work:4097:3
LD_PRELOAD=./hooking.so ./threading event_multiple_record:4097:2
LD_PRELOAD=./hooking.so ./threading async_alloc_copy:65536:5
```

| Workload | What each client checks |
| --- | --- |
| `stream_work` | Synchronize one stream after copying the result back to the host. |
| `stream_work_multiple` | Join four streams using events and synchronize the first created stream once. |
| `stream_query` | Poll `cudaStreamQuery` until the copy completes. |
| `event_dependency` | Make a second stream wait for the first stream's result. |
| `event_dependency_cascade` | Pass a result through 20 streams using a separate event per link. |
| `event_query` | Poll `cudaEventQuery` on an event recorded after the copy. |
| `event_multiple_record` | Reuse one event to order 10 streams. |
| `async_alloc_copy` | Allocate asynchronously and verify host-to-device, device-to-device, and device-to-host copies. |
| `async_memset_copy` | Verify an offset byte fill and both guard bytes. |

The default size is 4097 elements per stream for `stream_work_multiple`,
4097 bytes for `async_memset_copy`, and 4097 elements for the other tests.
Each dependency test repeats the full chain for every iteration.
All nine accept the standard workload parameters and ignore `work`.

## Memset stress workload

The ordinary workloads initialize device outputs with host-to-device copies.
The dedicated `memset` workload alternates `cudaMemset` and
`cudaMemsetAsync`, each followed by two dependent kernels. It verifies every
round's values and execution counts.

```sh
make hooking.so threading
LD_PRELOAD=./hooking.so ./threading memset:4097:1:100
```

For this workload, `size` is the number of unsigned elements, `iterations` is
the number of batches, and `work` is the number of fill/kernel rounds per batch.
The default is 256 rounds. Each round performs one fill and two explicit kernel
launches. The seed selects the changing byte patterns. Device synchronization
between phases preserves dependencies across scheduler-remapped streams; this
is a correctness stress test, not an asynchronous overlap benchmark. Internal
fill kernels remain CUDA implementation-dependent.

## cuBLASLt workloads

- `cublaslt_matmul`: square FP32 GEMM, C = A * B.
- `cublaslt_chained`: two dependent square FP32 GEMMs, C = A * B,
  then D = C * A. The intermediate remains on the GPU.

Both use column-major matrices, per-client handles and workspace, heuristic
algorithm selection, and full CPU reference verification on every iteration.
FP32 pedantic computation avoids automatic reduced-precision input conversion.
There are no explicit memset calls in these workloads; library internals may
still submit auxiliary work.

```sh
make hooking.so threading
LD_PRELOAD=./hooking.so ./threading cublaslt_matmul:64:10
LD_PRELOAD=./hooking.so ./threading cublaslt_chained:64:10
```

Size is the square matrix dimension (1..1024, default 64). Iterations repeats
the operation or pair; work is unused and seed controls inputs. Device-wide
synchronization after each GEMM establishes completion across remapped streams,
so these test correctness rather than asynchronous overlap.

These are library compatibility tests: cuBLASLt selects its own launch geometry
and may launch multiple internal kernels. The existing 1D atomization and
injected-entry design may not support those kernels. A successful API submission
alone does not establish scheduler compatibility. The Makefile links
`-lcublasLt`; CUDA compilation and GPU execution must be validated locally.

## cuDNN C++ API tests

Optional cuDNN Frontend workloads: `cudnn_matmul`, `cudnn_convolution`,
`cudnn_layernorm`, and `cudnn_attention`. They include complete CPU verification
and no explicit memset calls. Enable with `ENABLE_CUDNN=1` and supply your cuDNN
and Frontend include/library paths. See [cuDNN setup, shapes, and examples](testcase/CUDNN.md).

## LibTorch CUDA tests

Two optional forward-only C++ workloads use the existing registry:

- `libtorch_feedforward`: Linear, ReLU, Linear (default feature width 64).
- `libtorch_convolution`: explicit LibTorch cuDNN convolution and ReLU (default image side 16).

Both verify GPU results against CPU references on every iteration. The Makefile
uses `../libtorch` by default; no CMake conversion is needed.

```sh
make ENABLE_LIBTORCH=1
LD_PRELOAD=./hooking.so ./threading libtorch_feedforward:64:3
LD_PRELOAD=./hooking.so ./threading libtorch_convolution:16:3
```

See [LibTorch setup, ABI settings, and interception notes](testcase/LIBTORCH.md).
These host `.cpp` files dispatch GPU operations through LibTorch, so they are
compiled by g++ and linked into the same `threading` executable.

## TODO

Universal hook code against cuda driver APIs

cudaStream hooking / Async APIs to behave stream behaviors

Python frontend support

CudaGraph hook implementation(parallel)



## Notes on Default Stream Behavior

There are some synchronization that default stream is supposed to do.

https://docs.nvidia.com/cuda/cuda-driver-api/stream-sync-behavior.html

For now, we only implement the blocking behavior.