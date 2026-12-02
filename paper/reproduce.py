"""Inspect the recorded paper results, redraw the figures, or repeat the matched GPU timing."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

PAPER = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("PVLDB_ARTIFACT", PAPER.parent)).resolve()
EVIDENCE = PAPER / "evidence"

def run_python(path, args=(), env=None):
    subprocess.run([sys.executable, "-B", "-u", str(path), *map(str, args)], env=env, check=True)

def check():
    run_python(EVIDENCE/"table3_results.py")
    run_python(EVIDENCE/"extension_results.py")
    run_python(EVIDENCE/"physical_results.py")
    run_python(EVIDENCE/"mawi_pair_result.py")
    run_python(EVIDENCE/"may_replay.py")
    run_python(EVIDENCE/"cases_and_floor_timings.py")
    run_python(EVIDENCE/"reported_results.py")
    run_python(PAPER/"figure_source/check_finite_grid.py")

def figures(out):
    out.mkdir(exist_ok=True, parents=True)
    env = {**os.environ, "PVLDB_FIGURE_DIR":str(out)}
    for name in ("render_sensitivity.py", "render_intervals.py", "render_performance.py"):
        run_python(PAPER/"figure_source"/name, env=env)
    print(f"Figures: {out}")

def benchmark(out, extensions=False, dated=False, extra=None):
    out.mkdir(exist_ok=True, parents=True)
    env = {**os.environ, "PVLDB_RUN_DIR":str(out), "PYTHONDONTWRITEBYTECODE":"1"}
    if os.name == "nt":
        if extra:
            run_python(EVIDENCE/"monitor_table3.py", ("--"+extra,), env=env)
        elif dated:
            run_python(EVIDENCE/"monitor_table3.py", ("--dated",), env=env)
        elif extensions:
            run_python(EVIDENCE/"monitor_table3.py", ("--extensions",), env=env)
        else:
            run_python(EVIDENCE/"monitor_table3.py", env=env)
            run_python(EVIDENCE/"monitor_table3.py", ("--counts",), env=env)
        return
    sys.path.insert(0,str(ROOT/"src/py"))
    from telemetry import HardwareTelemetryRecorder
    active = subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"],text=True).strip()
    if active: raise RuntimeError(f"GPU compute process already active: {active}")
    env.setdefault("CUPY_GPU_MEMORY_LIMIT",str(6*2**30))
    with tempfile.TemporaryDirectory() as folder:
        phase=Path(folder)/"phase"
        phase.write_text("setup",encoding="ascii")
        class RunRecorder(HardwareTelemetryRecorder):
            def _sample_once(self):
                try:
                    label=phase.read_text(encoding="ascii").strip()
                    if label and label!=self._phase: self.mark_phase(label)
                except OSError:
                    pass
                return super()._sample_once()
        rec=RunRecorder(out/"hardware.csv",interval_s=.1)
        rec.start()
        try:
            if extra:
                worker, recname = {"mawi-pair":("mawi_pair.py","mawi_pair.json"),
                                   "queue":("queue_capacity.py","queue_capacity.json"),
                                   "small-host":("small_host_workspace.py","small_host.json")}[extra]
                run_python(EVIDENCE/worker,(phase,out/recname),env)
            elif dated:
                run_python(EVIDENCE/"may_replay.py",(phase,out/"dated_results.json"),env)
            elif extensions:
                run_python(EVIDENCE/"paired_extensions.py",(phase,out/"paired_extensions.json"),env)
            else:
                run_python(EVIDENCE/"table3_measure.py",(phase,out/"table3_measurements.json"),env)
                run_python(EVIDENCE/"table3_cells.py",(phase,out/"table3_work.json"),env)
        finally:
            meta=rec.stop(plot_png=out/"hardware.png")
            (out/"hardware.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf8")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("check","plots","benchmark","extensions","dated","small-host","queue","mawi-pair","full"),nargs="?",default="check")
    default_out = ROOT/"build/paper" if (ROOT/"src/py").is_dir() else PAPER/"build"
    parser.add_argument("--output-dir",type=Path,default=default_out)
    args=parser.parse_args()
    dest=args.output_dir.resolve()
    if args.mode in ("check","full"): check()
    if args.mode in ("plots","full"): figures(dest/"figures")
    if args.mode in ("benchmark","full"): benchmark(dest/"run")
    if args.mode in ("extensions","full"): benchmark(dest/"extensions", extensions=True)
    if args.mode in ("dated","full"): benchmark(dest/"dated", dated=True)
    for task in ("small-host","queue","mawi-pair"):
        if args.mode in (task,"full"): benchmark(dest/task,extra=task)
if __name__=="__main__":
    main()
