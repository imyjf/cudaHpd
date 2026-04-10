# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

CUDA matrix multiplication benchmark comparing three kernel implementations:
1. **Naive kernel** (`matmul_kernel`) — each thread computes one element of C directly from global memory
2. **Shared memory tiled kernel** (`matmul_shared_kernel`) — uses shared memory tiles to reduce global memory accesses
3. **Shared memory + transposed B tile kernel** (`matmul_shared_kernel_cache_line`) — adds transposed storage of B tile to eliminate shared memory bank conflicts

All kernels operate on square NxN float matrices (default N=8192) with TILE_SIZE=16.

## Build Commands

Uses CMake with Ninja generator (CLion project). Target GPU architecture: SM 75 (Turing).

```bash
# Configure (from project root)
cmake -B cmake-build-release -DCMAKE_BUILD_TYPE=Release -G Ninja
cmake -B cmake-build-debug -DCMAKE_BUILD_TYPE=Debug -G Ninja

# Build
cmake --build cmake-build-release
cmake --build cmake-build-debug

# Run
./cmake-build-release/CudaMatMul.exe
./cmake-build-debug/CudaMatMul.exe
```

Release builds apply `-O3` to CUDA compilation. MSVC-specific flags handle UTF-8 encoding and suppress warning 4819.

## Code Structure

Single-file project: `main.cu` contains all three kernels and a `main()` that runs each sequentially, timing the full host-to-device copy + kernel + device-to-host copy cycle. Verification checks `C[N*N-1]` (expected: `2*N` for all-ones A and all-twos B).