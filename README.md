# Sharing Computation Across Parameters for Batched First-Passage Queries

Given historical time-series streams, a sorted grid of candidate smoothing gains, and alert thresholds, this engine evaluates every parameter setting under the exact sequential IEEE-754 binary64 FMA recurrence and returns a run-length table of maximal contiguous gain ranges that share the same first-alert frame (for both one-sided EWMA and two-moment EWMA-Z). This repository contains the input traces, sequential reference and GPU/CPU implementations, recorded measurement trials, numerical derivations, and reproduction entry points for the paper.

## Reconstruct and check the recorded results (CPU)

With Python 3.10+ and NumPy installed (`python -m pip install numpy`), run the CPU check from the repository root:

```sh
python paper/reproduce.py check
```

The shell and PowerShell equivalents are `sh reproduce.sh --quick --system` and `.\reproduce.ps1 -Mode quick -EnvMode system`.

`check` reconstructs and cross-checks the recorded trials, execution orders, and deterministic work counts across Tables 3, 4, 6, and 7 (including the host-to-host comparisons, the A100 cross-GPU archive, and external engines), verifies the subnet 85 coarse-grid gap and the 5-frame exact binary64 counterexample in Table 5, and checks the May 2024 replay counts (`474` fine-grid vs `451` coarse-grid pairs, 23 missed ranges, and institution 12). See the [paper index](paper/README.md) for a complete map from every table, figure, and inline claim to its inputs, commands, and stored records, and [numerical proofs](proofs/NUMERICAL_PROOFS_FP64.md) for the binary64 FMA bounds and frame-by-frame inductions promised in §3.2–§4.1.

| Where to look | Result reconstructed from the records |
|---|---|
| Table 3(a), one-sided EWMA | On resident inputs, two selected candidates and running-peak endpoints take 27.10 and 16.11 ms through delivery of the same host run table. The endpoint method visits 34.63% fewer leaf frames. |
| §5.4, host-to-host EWMA | Starting with prepared host arrays, per-gain early stopping and time-parallel sharing take 1,125.85 and 27.07 ms. |
| Table 7(c), two-moment EWMA-Z on MAWI | Serial selected candidates and the time-parallel midpoint take 47.46 and 30.63 ms on the CUDA clock, or 47.66 and 30.86 ms on the host clock. |

## Redraw Figures 1–4

```sh
python -m pip install -r requirements.txt
python paper/reproduce.py plots
```

The four English paper PDFs (`fig_sensitivity_en.pdf`, `fig2_twobound.pdf`, `fig_scaling_en.pdf`, `fig_thresholds_en.pdf`) are written to `build/paper/figures/` (pass `--output-dir PATH` to write into `PATH/figures/`).

## Repeat a GPU or native CPU workload from raw inputs

For live GPU re-execution on an NVIDIA GPU (tested on Windows 11 and Ubuntu Linux/WSL2; requires ~6 GiB free VRAM for the full suite), install the CuPy wheel matching your CUDA toolkit together with `psutil` and `nvidia-ml-py` (plus `pywin32` on Windows), e.g. `python -m pip install cupy-cuda12x psutil nvidia-ml-py` (and `pywin32` on Windows). Running `python paper/reproduce.py full` executes `check`, `plots`, and the monitored paired GPU sessions below in sequence, writing fresh outputs and hardware telemetry under `build/paper/` while comparing every returned `(runs, offsets)` table element-for-element against the sequential binary64 FMA reference:

- **Stepwise interval ablation and host jobs (Table 3a, §5.4).** `python paper/reproduce.py benchmark` interleaves the four interval implementations and per-gain early stopping in ten Williams blocks, then alternates the two host-to-host plans in ten pairs, followed by untimed interval-set accounting. Stored records: [table3_measurements.json](paper/evidence/table3_measurements.json) and [table3_work.json](paper/evidence/table3_work.json).
- **Additional paired conditions (Table 3b, Table 7b).** `python paper/reproduce.py extensions` runs the two 256-gain byte settings, the 65,536-gain packet setting, and the serial fixed-floor two-moment comparison ([paired_extensions.json](paper/evidence/paired_extensions.json); see [interval_counts_and_settings.json](results/interval_counts_and_settings.json) for the separate §5.3 small-grid timings where per-gain early stopping wins at `5.45` vs `5.72 ms`).
- **Dated May 2024 replay (§5.2).** `python paper/reproduce.py dated` recomputes the May 2024 EWMA-Z maps on GPU, checks full run-table agreement between serial midpoint and unpruned FMA, evaluates all 1,024 coarse gains directly, and rebuilds the event-window counts in [may_replay.json](paper/evidence/may_replay.json).
- **Per-method workspace (§5.3).** `python paper/reproduce.py small-host` measures grid-sized versus common workspace reservations at 256 gains and leaf width 16 ([small_host.json](paper/evidence/small_host.json)).
- **Queue capacity (§5.1) and paired MAWI two-moment plans (Table 7c).** `python paper/reproduce.py queue` runs the final-frame trigger batch ([queue_capacity.json](paper/evidence/queue_capacity.json)); `python paper/reproduce.py mawi-pair` runs the 16,777,216-gain comparison between serial selected corners and the time-parallel midpoint using [mawi_16m_grid.npz](data/mawi_16m_grid.npz) and [mawi_grid.py](paper/evidence/mawi_grid.py) ([mawi_pair.json](paper/evidence/mawi_pair.json)).

Standalone benchmark drivers under `benchmarks/` re-run individual cells, heuristic controls, and Table 4 CPU/external engines:

- **Individual GPU plans (Tables 4, 6, 7a, Figure 3).** [benchmarks/plan.py](benchmarks/plan.py) runs individual EWMA (`A`, `C`, `D`) and EWMA-Z (`Unpruned`, `ZA`, `ZE256`, `BoxIA-Ser`, `BoxIA-TP32`, `CornerIA-Ser`, `Selected-Ser`, `ZG-Ser`, `ZG-TP32`) plans on resident GPU inputs through host output delivery. In Table 4 (`--case hourly`), `GPU-D` uses `--leaf 4` across all six grid sizes, whereas `GPU-C` uses `--leaf` `4, 16, 16, 32, 64, 64` at `64, 256, 1024, 4096, 16384, 65536` gains respectively (e.g. `python benchmarks/plan.py C --case hourly --gains 65536 --leaf 64`). In Table 6 (`--case mawi --gains 134217728`), run per-gain early stopping with `python benchmarks/plan.py A --case mawi --gains 134217728 [--dense]` and shared interval plans with `python benchmarks/plan.py <C|D> --case mawi --gains 134217728 --leaf 64 [--dense]`. [benchmarks/crossover.py](benchmarks/crossover.py) repeats a controlled-concurrency point from Figure 3(c) (`python benchmarks/crossover.py --trajectories 8192 --cap 272`).
- **Heuristic shortcut error counts (Table 5).** `python benchmarks/shortcut_examples.py` recomputes on GPU all six heuristic shortcut failure counts on CESNET, synthetic two-moment, MAWI, and Power inputs against the exact binary64 FMA reference.
- **Table 4 native CPU and external engines (§5.4).** Compile the C++17 targets with `cmake -S src/cpu -B build/native` and `cmake --build build/native --config Release`, then pass the built `paper_ewma` shared library via `--library` to `python benchmarks/backends.py CPU-C --gains 65536 --library <path>` (or select `CPU-A`, `torch.compile`, `jax.scan`, `numba`; set CPU thread counts explicitly when comparing latencies). For §5.4 VictoriaMetrics (`v1.157.0`), start an empty local instance with retention covering the 2024 replay dates (`victoria-metrics-prod -storageDataPath=/path/to/empty_vm_data -httpListenAddr=127.0.0.1:8428 -retentionPeriod=100y -memory.allowedBytes=4GB -search.maxPointsPerTimeseries=32768 -search.maxUniqueTimeseries=2000000 -search.maxQueryLen=131072 -search.maxConcurrentRequests=4 -search.maxMemoryPerQuery=1GB -search.maxQueryDuration=120s -search.disableCache=true`), run `python benchmarks/metricsql.py ingest`, flush via `curl -s http://127.0.0.1:8428/internal/force_flush`, and run `python benchmarks/metricsql.py query` (measures query latency and reports `firing_groups: 67383`).
- **Untimed CPU accounting (Figure 4b, §5.3).** With NumPy and Numba installed, `python paper/evidence/threshold_work.py build/threshold_work.json` and `python paper/evidence/endpoint_gaps.py build/endpoint_gaps.json` recompute from raw inputs the per-threshold work table and unit-invariance / delayed-peak counts on CPU.
- **Archived-only records (stored trials without separate CLI drivers).** Four secondary items in the paper are verified from their stored pre-submission records rather than separate standalone CLI drivers in `benchmarks/`: (i) the A100-SXM4-40GB sweep in [results/crossover.json](results/crossover.json), (ii) the Table 6 note's pre-touched pageable/pinned host-buffer trials (`host_buffer_trials`) and 1 GiB grid upload (`grid_upload`) in [results/output_and_splits.json](results/output_and_splits.json), (iii) §5.7's single-stream $2^{27}$-gain `CPU-C` timings (`single_stream_cpu`) in [results/output_and_splits.json](results/output_and_splits.json), and (iv) the recorded per-frame VictoriaMetrics `diffs_vs_Sep: 0` / `diffs_vs_FMA: 0` counts in [results/host_and_external.json](results/host_and_external.json). In Table 2, the `390 x 8,192` long-horizon CESNET control was measured only at `N = 65,536` gains (`46,726` runs in [results/ewma_subnets.json](results/ewma_subnets.json)).
