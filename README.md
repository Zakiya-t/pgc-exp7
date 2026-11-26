# Experiment 7: Profiling and GPU Utilization

> **Course Lab Report & Performance Analysis** — Profiling a PyTorch CUDA workload to identify host-device transfer bottlenecks and idle GPU gaps, classifying kernels via the Roofline model, and overlapping data transfers with computation using pinned host memory, dual CUDA streams, and double buffering.

---

## 1. Problem Statement

In naive GPU-accelerated pipelines, each batch is processed sequentially on the default CUDA stream: data is copied from pageable host RAM to GPU device memory (H2D), compute kernels execute, and results are copied synchronously back to the host (D2H) before the next batch begins. This creates two major inefficiencies:

1. **Compute Idle Gaps:** While the GPU copy engine transfers data over PCIe, the Streaming Multiprocessors (SMs) sit completely idle; conversely, while kernels execute, the copy engine sits idle.
2. **Pageable Staging Overhead & CPU Blocking:** Normal host memory is pageable, forcing the CUDA driver to copy tensors into an internal pinned staging buffer before DMA transfer, preventing asynchronous `non_blocking=True` execution. Calling blocking `.cpu()` at the end of every batch further stalls the CPU from queuing subsequent transfers early.

Without timeline profiling and arithmetic-intensity analysis, it is unclear whether runtime is dominated by PCIe transfers, memory-bandwidth-bound element-wise kernels, or compute-bound matrix multiplications.

---

## 2. Objectives

- Capture execution timelines (`trace_*.json`) using `torch.profiler` and live hardware telemetry using `nvidia-smi`.
- Identify GPU idle gaps and quantify host-to-device / device-to-host transfer overhead.
- Classify every CUDA kernel as **compute-bound** or **memory-bound** using Arithmetic Intensity ($\text{AI} = \text{FLOPs} / \text{Bytes Moved}$) against the GPU's Roofline ridge point.
- Eliminate transfer stalls by implementing **pinned host memory**, **two CUDA streams** (`copy_s` and `comp_s`), **double buffering**, and **CUDA event synchronization**.
- Quantify end-to-end improvements in total execution time, batch latency, throughput, kernel-copy overlap, and GPU utilization while verifying numerical equivalence via checksums.

---

## 3. System & Environment Configuration

| Component | Specification / Version |
| :--- | :--- |
| **GPU** | NVIDIA RTX 4500 Ada Generation |
| **GPU Peak FP32 Performance** | 39.6 TFLOP/s |
| **GPU Memory Bandwidth** | 432 GB/s |
| **GPU Roofline Ridge Point** | $\approx 91.7\text{ FLOP/byte}$ ($39{,}600 / 432$) |
| **Operating System** | Windows (64-bit) |
| **Python** | 3.14 (64-bit) |
| **PyTorch** | `2.11.0+cu128` (CUDA Runtime `12.8`) |
| **NumPy** | `2.5.5` |
| **Profiling & Telemetry Tools** | `torch.profiler` (Chrome Trace JSON), `analyze_trace.py`, `nvidia-smi` (`-lms 100`), Perfetto UI |
| **Workload Parameters** | `200` timed batches (`10` profiled), `16384 × 1024` FP32 tensor (`67 MB` / `64 MiB` per batch), `reps = 3`, weight matrix `1024 × 1024` |

---

## 4. Architecture & Methodology

### 4.1 Baseline vs. Optimized Pipeline Architecture

```mermaid
flowchart LR
    subgraph Baseline["Baseline Architecture (Single Default Stream + Pageable Memory)"]
        direction LR
        B1["Pageable H2D<br/>host[i].cuda()"] --> B2["Compute Kernels<br/>(3× GEMM/ReLU/Mul/Add + Sum)"] --> B3["Blocking D2H<br/>r.cpu()"] --> B4["Next Batch<br/>(SMs Idle During Copy)"]
    end

    subgraph Optimized["Optimized Architecture (Dual Streams + Pinned Memory + Double Buffering)"]
        direction TB
        subgraph CopyStream["Stream 1: copy_s (DMA Engine)"]
            C1["wait freed[k]"] --> C2["Async H2D into buf[k]<br/>(non_blocking=True)"] --> C3["record copied[k]"]
        end
        subgraph CompStream["Stream 2: comp_s (SMs)"]
            K1["wait copied[k]"] --> K2["compute(buf[k], w, reps)"] --> K3["record freed[k]"] --> K4["Async D2H to out_host[i]<br/>(Pinned)"]
        end
        C3 -. "copied[k] signals batch k ready" .-> K1
        K3 -. "freed[k] signals buf[k] reusable" .-> C1
    end
```

1. **Baseline (`run_baseline` in [`gpu_workload.py`](gpu_workload.py#L40-L49)):**
   - Host batches live in standard pageable memory.
   - Each iteration executes `.cuda()`, `compute()`, and `.cpu()` sequentially on the default stream, forcing the GPU compute units and PCIe copy engine to take turns.
2. **Optimized (`run_optimized` in [`gpu_workload.py`](gpu_workload.py#L52-L101)):**
   - **Pinned Memory:** Input batches (`make_host_batches(..., pinned=True)`) and pre-allocated output buffer (`out_host`) use `.pin_memory()`, enabling direct GPU DMA transfers without an intermediate driver staging copy.
   - **Dual CUDA Streams:** Separate `copy_s` and `comp_s` streams allow the DMA copy engine to prefetch batch $i+1$ concurrently while the SMs execute kernels for batch $i$.
   - **Double Buffering & Event Sync:** Two device buffers (`buf[0]`, `buf[1]`) are guarded by `copied[k]` and `freed[k]` `torch.cuda.Event` objects (`k = i % 2`). Removing these events would cause data races (overwriting an active buffer or reading an unfilled buffer).
   - **Non-blocking D2H:** Results are copied asynchronously into `out_host[i]` with a single `torch.cuda.synchronize()` at the end of all batches.

### 4.2 Kernel Classification Methodology (Roofline Analysis)

Each kernel's **Arithmetic Intensity (AI)** is computed from its operational FLOPs and global memory traffic (bytes read + written) for $R = 16384$ rows and $N = 1024$ columns (FP32 = 4 bytes):

| Operation (`compute()`) | FLOPs per Call | Bytes Moved (Read + Write) | Arithmetic Intensity (AI) | Classification ($\text{Ridge} \approx 91.7\text{ FLOP/B}$) |
| :--- | :--- | :--- | :--- | :--- |
| **GEMM** (`16384×1024 @ 1024×1024`) | $2 R N^2 = 34.4\text{ GFLOPs}$ | $(RN + N^2 + RN) \times 4 \approx 138\text{ MB}$ | $\approx 249\text{ FLOP/byte}$ | **Compute-bound** ($\text{AI} > 91.7$) |
| **ReLU / Mul / Add** (each) | $R N = 16.8\text{ MFLOPs}$ | $(RN + RN) \times 4 = 134\text{ MB}$ | $0.125\text{ FLOP/byte}$ | **Memory-bound** ($\text{AI} < 91.7$) |
| **Sum Reduction** (`dim=1`) | $R N = 16.8\text{ MFLOPs}$ | $(RN + R) \times 4 \approx 67\text{ MB}$ | $0.25\text{ FLOP/byte}$ | **Memory-bound** ($\text{AI} < 91.7$) |

---

## 5. Experiment Performed Steps

1. **Environment Setup & CUDA Verification:**
   ```bash
   python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
   python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0))"
   ```
2. **Baseline Execution & Telemetry Logging:**
   - Terminal 1 (background `nvidia-smi` polling every 100 ms):
     ```bash
     nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -lms 100 > smi_baseline.csv
     ```
   - Terminal 2 (timed 200-batch run + 10-batch `torch.profiler` trace):
     ```bash
     python gpu_workload.py --mode baseline --profile
     ```
3. **Baseline Trace Inspection & Bottleneck Identification:**
   - Inspected `trace_baseline.json` in Perfetto UI and ran [`analyze_trace.py`](analyze_trace.py) to measure profiled window, kernel busy time, idle gaps $> 50\ \mu\text{s}$, copy type (`Pageable -> Device`), and per-kernel timings.
4. **Optimized Execution & Telemetry Logging:**
   - Logged hardware utilization into [`smi_optimized.csv`](smi_optimized.csv) and executed the dual-stream, pinned-memory workload:
     ```bash
     nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -lms 100 > smi_optimized.csv
     python gpu_workload.py --mode optimized --profile
     ```
5. **Comparative Trace Analysis & Correctness Check:**
   ```bash
   python analyze_trace.py trace_baseline.json trace_optimized.json
   ```
   Verified identical output checksum (`4.198830e+09`) across both modes.

---

## 6. Results & Performance Analysis

### 6.1 Baseline vs. Optimized Metrics Summary

| Metric | Baseline (`--mode baseline`) | Optimized (`--mode optimized`) | Speedup / Change |
| :--- | :--- | :--- | :--- |
| **GPU Model** | NVIDIA RTX 4500 Ada Generation | NVIDIA RTX 4500 Ada Generation | — |
| **Total Run Time (200 batches)** | `2.485 s` | `1.524 s` | **`1.63×` faster (`-38.7%`)** |
| **Time per Batch** | `12.43 ms` | `7.62 ms` | **`-4.81 ms` / batch** |
| **Throughput** | `80.5 batches/s` | `131.2 batches/s` | **`+63.0%`** |
| **GPU-Util, `nvidia-smi` Active Avg** | `83.8%` (range `83–87%`, `1566 MiB`) | `99.3%` (range `99–100%`, `1880 MiB`) | **`+15.5` percentage points** |
| **Kernel Busy / Window (10-batch trace)** | `56.9%` (`73.59 ms / 129.23 ms`) | `86.6%` (`74.83 ms / 86.40 ms`) | **`+29.7` percentage points** |
| **Profiled Window (10 batches)** | `129.23 ms` | `86.40 ms` | **`1.50×` shorter window** |
| **Copy Busy Time (10 batches)** | `49.37 ms` (`49.33 ms` H2D + `0.04 ms` D2H) | `28.57 ms` (`28.54 ms` H2D + `0.04 ms` D2H) | **`1.73×` faster transfers** |
| **Copy Overlapped with Kernels** | `0.00 ms` | `22.57 ms` | **`79.0%` of copy hidden behind compute** |
| **Idle Gaps $> 50\ \mu\text{s}$** | `9` gaps (`46.00 ms` total) | `9` gaps (`1.23 ms` total) | **`-97.3%` idle gap duration** |
| **Host-to-Device Copy Type** | Pageable (`~4.93 ms/batch`) | Pinned (`~2.85 ms/batch`) | **Direct DMA (no staging buffer)** |
| **Output Checksum** | `4.198830e+09` | `4.198830e+09` | **Identical (verified correct)** |

> **Note on `nvidia-smi` sampling:** `nvidia-smi -lms 100` polls at 100 ms intervals and reports the percentage of time *any* GPU engine/kernel was active during the sample window rather than SM compute efficiency. During the active burst, baseline averaged `83.8%` (`24` active samples at `1566 MiB`), whereas optimized averaged `99.3%` (`15` active samples at `1880 MiB` due to double-buffered device allocation). The trace analyzer (`56.9%` $\rightarrow$ `86.6%`) measures true SM kernel occupancy over the profiled window.

### 6.2 Performance & Timeline Comparison Graphs

![Baseline vs Optimized GPU Workload Performance Comparison](results/performance_comparison.png)

![Actual GPU Execution Timeline Comparison from PyTorch Profiler Traces](results/trace_timeline_comparison.png)

**Key Observations from the Real Traces:**
- **Eliminating Serial H2D Stalls:** In [`trace_baseline.json`](trace_baseline.json), all operations execute on Stream 7. Between every batch, the SMs sit idle for `~5.0–5.4 ms` while `Memcpy HtoD (Pageable -> Device)` runs, accounting for `46.00 ms` of wasted idle time across 10 batches.
- **Effective Copy-Compute Overlap:** In [`trace_optimized.json`](trace_optimized.json), `copy_s` (Stream 29) prefetches batch $i+1$ in `~2.85 ms` concurrently while `comp_s` (Stream 33) runs kernels for batch $i$ (`~7.48 ms`). Because compute per batch (`7.48 ms`) exceeds pinned copy time (`2.85 ms`), `22.57 ms` of the `28.57 ms` total transfer time is hidden behind compute.
- **Why Speedup (`1.63×`) Differs from Theoretical Limit & Residual `1.23 ms` Gaps:** Batch 0's initial H2D transfer cannot be hidden (cold pipeline fill), and Windows WDDM driver scheduling plus `torch.cuda.Event` / kernel-launch latency introduce tiny `~0.14 ms` inter-batch gaps (`1.23 ms` total across 9 gaps).

### 6.3 Kernel Classification & Roofline Analysis

![Roofline Model Placement and Kernel Time Breakdown](results/roofline_kernel_analysis.png)

Measured across 10 profiled batches (`130` kernel calls total):

| Profiler Kernel Name (Demangled / Role) | Calls | Baseline Time (ms) | Optimized Time (ms) | Share of Kernel Time | AI (FLOP/B) | Classification |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `cutlass_80_simt_sgemm_256x128_8x4_nn...` (**GEMM**) | 30 | `38.99` | `39.58` | `53.0%` | $\approx 249$ | **Compute-bound** |
| `vectorized_elementwise_kernel` (**ReLU**) | 30 | `10.42` | `10.53` | `14.2%` | `0.125` | **Memory-bound** |
| `vectorized_elementwise_kernel` (**Mul**) | 30 | `10.99` | `11.19` | `14.9%` | `0.125` | **Memory-bound** |
| `vectorized_elementwise_kernel` (**Add**) | 30 | `10.99` | `11.27` | `14.9%` | `0.125` | **Memory-bound** |
| `reduce_kernel` (**Sum over columns**) | 10 | `2.20` | `2.27` | `3.0%` | `0.25` | **Memory-bound** |
| **Total Kernel Time** | **130** | **`73.59`** | **`74.83`** | **`100%`** | — | — |

On the **NVIDIA RTX 4500 Ada Generation** (ridge point $\approx 91.7\text{ FLOP/byte}$), only the CUTLASS SGEMM kernel sits in the compute-bound region ($\text{AI} \approx 249$), achieving $\sim 26.5\text{ TFLOP/s}$ FP32. Meanwhile, the four memory-bound kernels (`ReLU`, `Mul`, `Add`, `Reduce`) consume **`34.60 ms` (`47.0%` of total GPU kernel time)** in the baseline trace despite performing negligible arithmetic, because each kernel repeatedly streams the `67 MB` tensor through GPU VRAM.

### 6.4 Bottlenecks Found & Fixes Applied

| # | Bottleneck Identified (Evidence) | Fix Applied | Measured Impact |
| :---: | :--- | :--- | :--- |
| 1 | **Pageable Host Memory:** H2D copies routed through hidden driver staging buffer (`Memcpy HtoD (Pageable -> Device)`, `49.33 ms` / 10 batches). | Allocated host inputs and `out_host` with `.pin_memory()`. | H2D time reduced from `49.33 ms` to `28.54 ms` (`1.73×` faster). |
| 2 | **Serial Copy & Compute Execution:** Single default stream caused `9` idle gaps totaling `46.00 ms` (`56.9%` utilization). | Dual CUDA streams (`copy_s`, `comp_s`) + double buffering (`buf[2]`) + CUDA events (`copied`, `freed`). | `22.57 ms` transfer hidden behind compute; utilization rose to `86.6%`, idle gaps fell to `1.23 ms`. |
| 3 | **Per-Batch Blocking `.cpu()`:** Forced CPU stall after every batch, preventing early prefetch queuing. | Asynchronous `out_host[i].copy_(r, non_blocking=True)` with single final `torch.cuda.synchronize()`. | Pipeline remains saturated across all 200 batches (`1.63×` overall speedup). |
| 4 | **Unfused Element-wise Kernels:** Three separate launches (`relu`, `mul`, `add`) re-read/write the `67 MB` tensor (`32.40 ms` / 10 batches). | *Not modified in this lab* (future work: kernel fusion via `torch.compile` / Triton). | Identified as the next primary optimization target after H2D overlap. |

### 6.5 Captured Terminal & Profiler Screenshots

<details>
<summary>Click to expand raw execution screenshots from the completed experiment</summary>

- **Baseline Workload Run:** [`results/workload2.png`](results/workload2.png) (`2.485 s`, `12.43 ms/batch`, `80.5 batches/s`, Checksum `4.198830e+09`)
- **Optimized Workload Run:** [`results/workload1.png`](results/workload1.png) (`1.524 s`, `7.62 ms/batch`, `131.2 batches/s`, Checksum `4.198830e+09`)
- **Trace Analyzer Comparison:** [`results/analyze1.png`](results/analyze1.png) (`56.9%` $\rightarrow$ `86.6%` utilization, `0.0` $\rightarrow$ `22.6 ms` overlap)
- **CUDA & Environment Verification:** [`results/cuda.png`](results/cuda.png), [`results/requirements.png`](results/requirements.png)

</details>

---

## 7. Conclusion

Profiling the baseline PyTorch workload on the **NVIDIA RTX 4500 Ada Generation** revealed that the GPU sat idle for **`46.00 ms` out of `129.23 ms`** (`56.9%` kernel utilization) due to serial execution on a single stream and pageable host-to-device memory copies (`49.33 ms`).

By switching host tensors to **pinned memory** and overlapping H2D transfers with kernel execution using **two CUDA streams (`copy_s`, `comp_s`) and double buffering**, H2D transfer time dropped by **`1.73×`** (`49.33 ms` $\rightarrow$ `28.54 ms`), **`22.57 ms`** of data transfer was hidden behind active computation, trace-measured GPU utilization climbed from **`56.9%` to `86.6%`** (`83.8%` $\rightarrow$ `99.3%` `nvidia-smi` active average), and total 200-batch runtime improved from **`2.485 s` to `1.524 s`** (**`1.63×` speedup**, **`+63.0%` throughput**) with an identical checksum (`4.198830e+09`). With PCIe copy stalls largely eliminated, the pipeline is now compute- and kernel-execution-bound—where future speedups can come from fusing the three memory-bound element-wise kernels (`44.0%` of total kernel time).

---

## 8. Repository Structure

```text
exxp7/
├── gpu_workload.py                      # Baseline & optimized CUDA workload + PyTorch profiler runner
├── analyze_trace.py                     # Chrome trace JSON parser for utilization, overlap, and idle gaps
├── trace_baseline.json                  # Captured 10-batch profiler trace (baseline)
├── trace_optimized.json                 # Captured 10-batch profiler trace (optimized)
├── smi_baseline.csv                     # nvidia-smi utilization & memory log (baseline)
├── smi_optimized.csv                    # nvidia-smi utilization & memory log (optimized)
├── results/
│   ├── performance_comparison.png       # 4-panel baseline vs. optimized metrics dashboard
│   ├── trace_timeline_comparison.png    # Actual GPU timeline (idle gaps vs. dual-stream overlap)
│   ├── roofline_kernel_analysis.png     # RTX 4500 Ada Roofline plot & kernel time breakdown
│   ├── workload1.png / workload2.png    # Terminal outputs for optimized & baseline runs
│   ├── analyze.png / analyze1.png       # Trace analyzer terminal outputs
│   └── cuda.png / requirements.png      # CUDA & PyTorch environment setup screenshots
└── README.md
```

---

## 9. Author

- **Name:** `Zakiya-t`
- **Email:** `01fe24bci038@kletech.ac.in`
- **Institution:** KLE Technological University
