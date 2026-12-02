"""Synchronized >=4 Hz GPU and host CPU/RAM telemetry recorder.

Starts before the first GPU workload, captures a baseline sample synchronously,
records timestamped samples every <=250 ms until shutdown, writes a raw CSV with
explicit units, and renders a phase-annotated waveform PNG.
"""

from __future__ import annotations

import csv
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import psutil


class HardwareTelemetryRecorder:
    """Background >=4 Hz telemetry sampler with phase markers."""

    CSV_HEADER = [
        "elapsed_s",
        "epoch_s",
        "phase",
        "gpu_util_pct",
        "gpu_mem_ctrl_util_pct",
        "gpu_mem_used_mib",
        "gpu_power_w",
        "gpu_sm_mhz",
        "gpu_mem_mhz",
        "gpu_temp_c",
        "host_cpu_pct",
        "host_ram_total_mib",
        "host_ram_avail_mib",
        "host_commit_used_mib",
        "host_commit_limit_mib",
        "proc_tree_cpu_pct",
        "proc_tree_rss_mib",
    ]

    def __init__(self, csv_path: Path, interval_s: float = 0.20) -> None:
        self.csv_path = Path(csv_path)
        # Target <= 0.20 s (5 Hz nominal) with deadline pacing so actual rate
        # stays strictly >= 4.0 Hz even with Windows 15.6 ms timer granularity.
        self.interval_s = min(interval_s, 0.20)
        self._phase = "init"
        self._phase_events: list[tuple[float, str]] = []
        self._rows: list[list[Any]] = []
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._t0 = 0.0
        self._root_proc = psutil.Process(os.getpid())
        self._unavailable_counters: set[str] = set()

    def mark_phase(self, name: str) -> None:
        """Annotate a workload phase transition on the shared timeline."""
        self._phase = name
        if self._t0 > 0.0:
            self._phase_events.append((time.perf_counter() - self._t0, name))

    def _sample_once(self) -> list[Any]:
        now_epoch = time.time()
        elapsed = time.perf_counter() - self._t0

        # Query NVIDIA GPU metrics via nvidia-smi.
        gpu_vals: list[Any] = [None] * 7
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,utilization.memory,memory.used,power.draw,"
                    "clocks.current.sm,clocks.current.memory,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=1.5,
            ).strip()
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            if len(parts) >= 7:
                gpu_vals = [float(p) if p not in ("", "[N/A]", "N/A") else None for p in parts[:7]]
        except Exception:
            self._unavailable_counters.add("nvidia_smi_gpu")

        # Query host CPU, physical RAM, commit memory, and process-tree usage.
        # Guard PDH-backed counters (e.g. psutil.swap_memory / cpu_percent on
        # restricted Windows sandboxes) so missing counters degrade to None
        # instead of aborting the benchmark.
        host_ram_total: float | None = None
        host_ram_avail: float | None = None
        vm_used: float | None = None
        vm_total: float | None = None
        try:
            vm = psutil.virtual_memory()
            host_ram_total = round(vm.total / (1024**2), 1)
            host_ram_avail = round(vm.available / (1024**2), 1)
            vm_used = float(vm.used)
            vm_total = float(vm.total)
        except Exception:
            self._unavailable_counters.add("psutil.virtual_memory")

        commit_used: float | None = None
        commit_limit: float | None = None
        try:
            sm = psutil.swap_memory()
            if vm_used is not None and vm_total is not None:
                commit_used = round((vm_used + sm.used) / (1024**2), 1)
                commit_limit = round((vm_total + sm.total) / (1024**2), 1)
        except Exception:
            self._unavailable_counters.add("psutil.swap_memory")

        host_cpu: float | None = None
        try:
            host_cpu = round(float(psutil.cpu_percent(interval=None)), 1)
        except Exception:
            self._unavailable_counters.add("psutil.cpu_percent")

        proc_cpu = 0.0
        proc_rss = 0.0
        try:
            procs = [self._root_proc] + self._root_proc.children(recursive=True)
            for p in procs:
                try:
                    proc_cpu += p.cpu_percent(interval=None)
                    proc_rss += p.memory_info().rss / (1024**2)
                except Exception:
                    pass
        except Exception:
            self._unavailable_counters.add("psutil.process_tree")

        return [
            round(elapsed, 4),
            round(now_epoch, 4),
            self._phase,
            *gpu_vals,
            host_cpu,
            host_ram_total,
            host_ram_avail,
            commit_used,
            commit_limit,
            round(proc_cpu, 1),
            round(proc_rss, 1),
        ]

    def _loop(self) -> None:
        next_deadline = time.perf_counter() + self.interval_s
        while not self._stop_event.is_set():
            rem = next_deadline - time.perf_counter()
            if rem > 0:
                if self._stop_event.wait(rem):
                    break
            self._rows.append(self._sample_once())
            now = time.perf_counter()
            next_deadline += self.interval_s
            if next_deadline < now:
                next_deadline = now + self.interval_s

    def start(self) -> None:
        """Collect initial synchronous sample before launching background thread."""
        try:
            psutil.cpu_percent(interval=None)
        except Exception:
            self._unavailable_counters.add("psutil.cpu_percent")
        try:
            self._root_proc.cpu_percent(interval=None)
        except Exception:
            self._unavailable_counters.add("psutil.process_cpu_percent")
        self._t0 = time.perf_counter()
        self._phase_events.append((0.0, self._phase))
        self._rows.append(self._sample_once())
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self, plot_png: Path | None = None) -> dict[str, Any]:
        """Stop sampling, persist CSV, and optionally render a waveform plot."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        self._rows.append(self._sample_once())

        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        with self.csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(self.CSV_HEADER)
            writer.writerows(self._rows)

        if plot_png is not None and len(self._rows) >= 2:
            self._render_plot(plot_png)

        gpu_utils = [r[3] for r in self._rows if r[3] is not None]
        gpu_mems = [r[5] for r in self._rows if r[5] is not None]
        gpu_pwrs = [r[6] for r in self._rows if r[6] is not None]
        mem_clks = [r[8] for r in self._rows if r[8] is not None]
        repo_root = Path(__file__).resolve().parents[2]
        try:
            rel_csv = self.csv_path.resolve().relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            rel_csv = self.csv_path.name
        return {
            "csv_path": rel_csv,
            "num_samples": len(self._rows),
            "duration_s": round(self._rows[-1][0], 3) if self._rows else 0.0,
            "avg_hz": round(len(self._rows) / max(self._rows[-1][0], 1e-6), 2)
            if self._rows
            else 0.0,
            "gpu_util_peak_pct": max(gpu_utils) if gpu_utils else None,
            "gpu_mem_peak_mib": max(gpu_mems) if gpu_mems else None,
            "gpu_power_peak_w": max(gpu_pwrs) if gpu_pwrs else None,
            "gpu_mem_clock_max_observed_mhz": max(mem_clks) if mem_clks else None,
            "unavailable_counters": sorted(self._unavailable_counters),
        }

    def _render_plot(self, png_path: Path) -> None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        ts = [r[0] for r in self._rows]
        gpu_util = [r[3] if r[3] is not None else 0.0 for r in self._rows]
        gpu_mem = [r[5] if r[5] is not None else 0.0 for r in self._rows]
        gpu_pwr = [r[6] if r[6] is not None else 0.0 for r in self._rows]
        host_cpu = [r[10] if r[10] is not None else 0.0 for r in self._rows]
        proc_rss = [r[16] if r[16] is not None else 0.0 for r in self._rows]

        fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
        axes[0].plot(ts, gpu_util, label="GPU Core Util (%)", color="#1f77b4")
        axes[0].set_ylabel("GPU Util (%)")
        axes[0].set_ylim(-5, 105)
        axes[0].grid(True, alpha=0.3)
        axes[0].legend(loc="upper right", fontsize=8)

        ax0_r = axes[1].twinx()
        axes[1].plot(ts, gpu_mem, label="GPU VRAM (MiB)", color="#2ca02c")
        ax0_r.plot(ts, gpu_pwr, label="Board Power (W)", color="#d62728", alpha=0.8)
        axes[1].set_ylabel("VRAM (MiB)")
        ax0_r.set_ylabel("Power (W)")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend(loc="upper left", fontsize=8)
        ax0_r.legend(loc="upper right", fontsize=8)

        ax2_r = axes[2].twinx()
        axes[2].plot(ts, host_cpu, label="Host CPU (%)", color="#9467bd")
        ax2_r.plot(ts, proc_rss, label="Process Tree RSS (MiB)", color="#ff7f0e")
        axes[2].set_ylabel("Host CPU (%)")
        ax2_r.set_ylabel("RSS (MiB)")
        axes[2].set_xlabel("Elapsed Time (s)")
        axes[2].grid(True, alpha=0.3)
        axes[2].legend(loc="upper left", fontsize=8)
        ax2_r.legend(loc="upper right", fontsize=8)

        for t_ev, label in self._phase_events:
            for ax in axes:
                ax.axvline(t_ev, color="gray", linestyle="--", linewidth=0.7, alpha=0.6)
            axes[0].text(
                t_ev, 98, f" {label}", rotation=90, va="top", ha="left", fontsize=7
            )

        fig.suptitle(f"Hardware Telemetry Waveform ({self.csv_path.stem})", fontsize=11)
        fig.tight_layout()
        png_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png_path, dpi=150)
        plt.close(fig)
