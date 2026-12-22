# Experiment 7: GPU Profiling and Utilization Optimization

## 1. Introduction

This experiment analyzes GPU performance using PyTorch Profiler, Perfetto, and `nvidia-smi` on an NVIDIA GeForce RTX 5060 Ti.

The main objective is to identify performance bottlenecks caused by memory transfers and GPU idle periods, and then improve execution efficiency through asynchronous data transfers and overlapping computation.

Two execution approaches are compared:

- **Baseline:** Uses pageable host memory, one default CUDA stream, and blocking memory transfers.
- **Optimized:** Uses pinned host memory, separate CUDA copy and compute streams, asynchronous transfers, and double buffering.

Both approaches execute the same batch-based GPU workload, allowing their performance and output correctness to be compared.

## 2. Objectives

- Profile CUDA workloads using PyTorch Profiler.
- Visualize GPU activity through Perfetto timelines.
- Monitor GPU utilization and memory consumption using `nvidia-smi`.
- Identify host-to-device transfer bottlenecks.
- Understand the difference between pageable and pinned host memory.
- Implement asynchronous memory transfers.
- Apply double buffering using two device buffers.
- Overlap data transfers with GPU computation.
- Compare execution time, throughput, and GPU utilization.

## 3. Experimental Environment

| Parameter | Configuration |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Ti |
| Runtime | Python 3.9+ |
| Deep Learning Framework | CUDA-enabled PyTorch |
| Profiler | `torch.profiler` |
| Timeline Viewer | Perfetto |
| GPU Monitoring | `nvidia-smi` |
| Batch Count | 200 |
| Input Dimensions | 16384 × 1024 |
| Data Type | Float32 |
| Data Size per Batch | Approximately 67 MB |
| Repetitions | 3 |
| Profiled Batches | 10 |

Each batch performs three repetitions of matrix multiplication, ReLU activation, in-place multiplication and addition, and row-wise sum reduction.

## 4. Baseline and Optimized Approaches

### 4.1 Baseline Execution

The baseline implementation uses:

- Pageable host memory.
- A single default CUDA stream.
- Blocking host-to-device and device-to-host transfers.
- Sequential batch processing.
- Single-buffer execution.

Because transfers and computation are performed sequentially, memory-copy operations can leave the GPU waiting before the next computation begins.

### 4.2 Optimized Execution

The optimized implementation introduces several improvements:

- **Pinned Host Memory:** Uses `pin_memory()` to enable efficient asynchronous transfers.
- **Separate CUDA Streams:** Uses one copy stream and one compute stream.
- **Double Buffering:** Alternates between two device buffers.
- **Asynchronous Transfers:** Uses `non_blocking=True`.
- **CUDA Events:** Coordinates buffer availability and transfer completion.

The copy stream prepares the next batch while the compute stream processes the current batch.

CUDA events ensure that a buffer is not overwritten before its previous computation finishes.

## 5. Implementation Details

### 5.1 GPU Workload

The main implementation is located in:

`src/gpu_workload.py`

It includes the following functions:

- `make_host_batches()`
- `make_weights()`
- `compute()`
- `run_baseline()`
- `run_optimized()`

Each batch has dimensions 16384 × 1024 using Float32 values.

The computation consists of:

1. Matrix multiplication.
2. ReLU activation.
3. In-place scaling and bias using `mul_()` and `add_()`.
4. Row-wise sum reduction.

Default benchmark settings:

| Parameter | Value |
|---|---:|
| Batches | 200 |
| Rows | 16384 |
| Columns | 1024 |
| Repetitions | 3 |
| Profiled Batches | 10 |

### 5.2 Trace Analysis

The file `src/analyze_trace.py` processes Chrome trace events exported by PyTorch Profiler.

It measures:

- GPU kernel busy time.
- Total profiled execution span.
- GPU busy/span utilization.
- Copy and kernel overlap.
- Kernel-to-kernel idle gaps exceeding 50 µs.

The analyzer also uses kernel-name hints to distinguish compute-intensive and memory-intensive operations.

## 6. Repository Structure

```text
Experiment_7/
│
├── data/
│   ├── smi_baseline.csv
│   ├── smi_optimized.csv
│   ├── trace_baseline.json
│   └── trace_optimized.json
│
├── images/
│   ├── 01_baseline_execution.png
│   ├── 02_optimized_execution.png
│   ├── 03_trace_comparison.png
│   ├── 04_perfetto_baseline_timeline.png
│   ├── 05_perfetto_optimized_timeline.png
│   ├── performance_comparison_dashboard.png
│   ├── profiler_timeline_breakdown.png
│   ├── kernel_and_transfer_analysis.png
│   └── smi_utilization_profile.png
│
├── scripts/
│   └── generate_charts.py
│
├── src/
│   ├── analyze_trace.py
│   └── gpu_workload.py
│
├── .gitignore
└── README.md
```

### Important Files

| File | Description |
|---|---|
| `src/gpu_workload.py` | Runs baseline and optimized GPU workloads |
| `src/analyze_trace.py` | Analyzes profiler traces and GPU idle gaps |
| `scripts/generate_charts.py` | Generates performance and utilization charts |
| `data/trace_baseline.json` | Baseline profiler trace |
| `data/trace_optimized.json` | Optimized profiler trace |
| `data/smi_baseline.csv` | Baseline GPU telemetry |
| `data/smi_optimized.csv` | Optimized GPU telemetry |

## 7. Execution Procedure

### Step 1: Verify the Environment

```bash
python --version
nvidia-smi
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
```

### Step 2: Run the Baseline Workload

Start GPU telemetry collection:

```bash
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -lms 100 > smi_baseline.csv
```

Execute the baseline:

```bash
python gpu_workload.py --mode baseline --profile
```

### Step 3: Run the Optimized Workload

Start telemetry collection:

```bash
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -lms 100 > smi_optimized.csv
```

Execute the optimized workload:

```bash
python gpu_workload.py --mode optimized --profile
```

### Step 4: Analyze Profiler Traces

```bash
python analyze_trace.py trace_baseline.json trace_optimized.json
```

The generated Chrome trace files can also be opened in Perfetto to inspect GPU activity and stream execution.

## 8. Experimental Results

### 8.1 Overall Workload Performance

Both modes were benchmarked over 200 batches.

| Metric | Baseline | Optimized |
|---|---:|---:|
| Total Execution Time | 3.890 s | 1.947 s |
| Time per Batch | 19.45 ms | 9.73 ms |
| Throughput | 51.4 batches/s | 102.7 batches/s |
| Output Checksum | 4.198830e+09 | 4.198830e+09 |

<badge color="success">2.00× end-to-end speedup</badge>

The optimized approach nearly doubles throughput while maintaining the same output checksum.

### 8.2 Profiler Comparison

The following measurements were collected over a separate 10-batch profiling window.

| Profiler Metric | Baseline | Optimized |
|---|---:|---:|
| Profiled Window | 219.46 ms | 109.26 ms |
| Kernel Busy Time | 94.48 ms | 94.33 ms |
| GPU Busy/Span | 43.1% | 86.3% |
| Copy Busy Time | 115.98 ms | 49.92 ms |
| Copy/Kernel Overlap | 0.00 ms | 38.38 ms |
| Idle Gaps > 50 µs | 9 | 9 |
| Total Idle Gap Duration | 109.13 ms | 1.67 ms |

The optimized implementation reduced the total duration of large idle gaps by **98.5%**.

### 8.3 GPU Telemetry

GPU utilization and memory usage were monitored using `nvidia-smi` at 100 ms intervals.

| Metric | Baseline | Optimized |
|---|---:|---:|
| Total Samples | 413 | 183 |
| Mean GPU Utilization | 7.44% | 10.41% |
| Peak GPU Utilization | 82% | 99% |
| Peak VRAM Usage | 1827 MiB | 2087 MiB |

The optimized implementation reached a peak GPU utilization of 99%, with a moderate increase in VRAM consumption due to double buffering.

## 9. Execution Evidence and Visualizations

The repository contains screenshots and charts documenting the experiment.

### Execution Evidence

- Baseline execution output.
- Optimized execution output.
- Trace analyzer comparison.

### Perfetto Timelines

- Baseline execution timeline showing sequential transfers and computation.
- Optimized timeline showing asynchronous copies and concurrent computation.

### Performance Charts

- Overall performance comparison dashboard.
- Profiler timeline breakdown.
- Kernel and memory-transfer analysis.
- `nvidia-smi` GPU utilization profile.

## 10. Performance Analysis

### 10.1 Reducing GPU Idle Time

In baseline mode, blocking transfers create gaps between GPU computation stages.

The profiled execution window was 219.46 ms, even though kernel busy time was 94.48 ms.

After introducing pinned memory, asynchronous transfers, and double buffering, the execution window decreased to 109.26 ms.

### 10.2 Pageable vs. Pinned Memory

Pageable memory may require additional CPU-side staging before data can be transferred to the GPU.

Pinned memory allows more efficient DMA transfers.

The measured host-to-device transfer time decreased from 115.92 ms to 49.77 ms across the 10 profiled calls, achieving a **2.33× improvement**.

### 10.3 Overlapping Transfers and Computation

Separate CUDA streams allow memory transfers and GPU computation to overlap.

The optimized execution achieved 38.38 ms of copy/kernel overlap, compared with zero overlap in the baseline.

This reduced the total duration of idle gaps exceeding 50 µs from 109.13 ms to 1.67 ms.

### 10.4 Kernel Behavior

The matrix multiplication operation accounts for most of the kernel busy time and is compute-intensive.

Other operations, such as ReLU, element-wise multiplication, addition, and row-wise reduction, involve lower arithmetic intensity and are more sensitive to memory bandwidth.

### 10.5 GPU Utilization Monitoring

PyTorch Profiler measures activity within the selected profiling window, while `nvidia-smi` samples GPU utilization throughout the process lifecycle.

Therefore, full-capture average utilization and active-window GPU utilization represent different measurements.

## 11. Conclusion

This experiment demonstrated how GPU profiling can identify memory-transfer bottlenecks and unnecessary idle periods in CUDA workloads.

The optimized implementation combined pinned host memory, separate copy and compute streams, asynchronous transfers, double buffering, and CUDA event synchronization.

The changes reduced total execution time from **3.890 seconds to 1.947 seconds** across 200 batches, achieving a **2.00× speedup**.

GPU busy/span utilization increased from 43.1% to 86.3%, while copy/kernel overlap reached 38.38 ms.

The experiment highlights the importance of efficient memory transfers, stream management, and overlapping data movement with computation to improve GPU utilization and throughput.
