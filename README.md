<h1 align="center">
  Fused RMSNorm + RoPE on Pascal
  <br>
</h1>

<p align="center">
  One CUDA kernel that normalises and rotates each attention head in a single pass, targeting the TITAN Xp (sm_61).
</p>

## What this is

Fused RMSNorm + RoPE CUDA kernel for Pascal (sm_61, TITAN Xp): half-split RoPE with precomputed cos/sin tables, one warp per head row, warp-shuffle reduction and pair exchange, vectorised 16-byte I/O, plus a grid-strided persistent variant. 14x faster than a naive implementation and within 3% of memcpy.

RMSNorm scales a head vector down to unit RMS and applies a learned gain. RoPE then rotates it by an angle set by the token's position, which is how attention learns where a token sits in the sequence. Transformers run both on every query and key head, and here they are fused into a single kernel that reads each head once and writes it once.

Most fused RoPE kernels target Ampere or later and lean on `cp.async`, TMA or warp specialisation to overlap the load with the maths. None of that exists on sm_61, so this one gets its speed from three things instead: one warp owns a whole row, so the row never leaves registers; the row's sum and its rotation partners are both reached with `__shfl_xor_sync`, so there is no shared-memory reduction and no barrier; and `gain`, `cos` and `sin` are staged into shared memory once per block, which is worth 3.8x on its own (0.62 ms per call reading them from global against 0.16 ms staged, at 65 536 rows). That is roughly what a Pascal-era fused kernel can do and no more, which is why it lands within 3% of a plain memory copy.

It is a learning project with 4 kernels that logically improve on each other rather than a library. I use a TitanXp so I'm limited to Pascal architecture (compute capability 6.1) so no tensor cores and no TMA.
Implementation is "optimsed" as much as I could given the above constraints. 

## Performance Table

TITAN Xp, dim 128, best of 20 event-timed runs, pageable in-place x. `x` traffic is
input+output only; `naive` and `unfused` move more than that.

| rows | x | naive | unfused | fused | persistent |
|---|---|---|---|---|---|
| 8 192 | 4 MB | 0.340 ms | 0.371 ms | **0.0262 ms** | 0.0240 ms |
| 65 536 | 34 MB | 2.514 ms | 2.865 ms | 0.1634 ms | 0.1639 ms |
| 1 048 576 | 537 MB | 35.247 ms | 42.536 ms | 2.503 ms | 2.518 ms |

Fused is **14x faster than naive** at 537 MB, and **17x faster than unfused**
(the same maths with a scratch buffer between the two stages) at the same size.
It lands within 3% of a plain copy of the same data.

I had issues when profiling this due to limitations on wsl, there is a 4% error margin.

## Build and run

```bash
cmake -S . -B build -G Ninja     # once
cmake --build build
./build/fusedrope_demo                          # every variant vs the CPU oracle
./build/fusedrope_demo naive unfused            # just these
./build/fusedrope_demo fused persistent         # the fast pair
ctest --test-dir build                          # unit and end-to-end tests
```

Requirements: CUDA 12.x (`nvcc` on `PATH`), CMake 3.18+, Ninja, a C++17 host
compiler, and an NVIDIA GPU for the demo and tests.

## The variants

The maths is the same for all, but I use 4 kernels, with unfused introducing a shared scratch and fused removing the number of moves done. There is a fourth, `persistent`, which does the same work as `fused` with a different launch lifetime, to test whether that matters.

- **`naive`**: one thread per channel. The norm and the rotation are separate kernels and each rescans the head row.
- **`unfused`**: norm writes to a scratch buffer in device memory, then a rotation kernel reads it back. More traffic, cleaner stages.
- **`fused`**: the head stays in registers the whole time, partner channels are fetched with a warp shuffle, and it is written once.
- **`persistent`**: same kernel body as `fused`, but a capped grid that stages cos/sin and gain once per block and grid-strides rows for the whole launch.

Persistent does not win here: both `fused` and `persistent` are already on the memory roof, so it is within noise at every size. On non-Pascal GPUs it is worth having as the envelope for TMA, warp specialisation and async copies, which Pascal lacks. It is still worth choosing when batching small requests (MoE experts, decode), because it stages tables and gain once per launch instead of once per request, giving lower per-request launch overhead: flat 5.5-5.7 us/call from 1 to 256 rows against `fused`'s 5.5-6.1 us. It cannot exceed the memory roof either way.

## How it works

A warp is 32 threads. A head is 128 numbers. So one warp handles one row, each thread takes 4 channels (thread 0 → 0–3, thread 1 → 4–7, … thread 31 → 124–127). Every load and store is one 16-byte access per thread, so a warp moves a 512-byte chunk at a time.

Rather than share memory, to get the row's total we swap with XOR: each thread squares its 4 numbers, then thread 0 adds thread 16's, then thread 8's, then 4, 2, 1. After 5 swaps every thread has the full sum.

Then the rotation. The angle comes from the cos/sin table and the partner is 16 threads away, so one swap with thread `me ^ 16` hands each thread the 4 numbers it has to rotate against. Both calls to `__shfl_xor_sync` are the same trick, just used twice.

Three small arrays are needed by every row: `gain`, `cos`, `sin`. Reading them from global memory per row was most of the kernel's time. Copying them to shared memory once per block (one value per thread, then `__syncthreads()`) dropped it to nothing. With a fixed `position` the table is built once on the host and reused.

`fused` starts one block per group of rows, each warp does a few rows then exits.

`persistent` starts a fixed pool of blocks instead. Warp *w* does row *w*, then every Nth row after it, so every warp stays busy for the whole launch. Consecutive warps work on consecutive rows, so the memory they touch is adjacent.

Both take about the same time, and about the same as a plain copy of the same data. Persistent is only faster on small inputs.

## Layout

```text
src/                fused.cu          the fused kernel: batched launch, registers only
                    naive.cu          one thread per channel + separate rotate
                    unfused.cu        norm to HBM scratch, rotate, copy back
                    persistent.cu     fused but with capped grid, stages once per launch
                    rope.cu           cos/sin table at a position, built once
                    kernels.h         one entry point per variant
                    fused.h           Tensor, check(), the contract
                    main.cpp          the entry point: diffs variants vs the CPU
tests/              variants_test.cpp end-to-end: every variant vs the CPU oracle
                    rope_test.cpp     unit: table values, cache, validation
                    demo_test.cpp     end-to-end: the shipped binary's argv paths
CMakeLists.txt      one library, `fusedrope_demo`, and `ctest` targets
```

## License

MIT
