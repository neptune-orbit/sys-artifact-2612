"""Run a single GPU process under the project's native Windows sampler."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import psutil
import win32api
import win32job

HERE = Path(__file__).resolve().parent
from study_paths import artifact_root, run_directory
ART = artifact_root()
os.environ.update(PVLDB_ARTIFACT=str(ART), MPLBACKEND="Agg", OMP_NUM_THREADS="1",
                  MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
from native_monitor import HostSampler


def main():
    if sys.argv[1:] not in ([], ["--counts"], ["--extensions"], ["--dated"], ["--small-host"], ["--queue"], ["--mawi-pair"]):
        raise SystemExit("Unknown monitored measurement; see paper/reproduce.py for supported entries.")
    count_only = sys.argv[1:] == ["--counts"]
    tag = "counts_hardware" if count_only else "hardware"
    worker, output = ("table3_cells.py", "table3_work.json") if count_only else ("table3_measure.py", "table3_measurements.json")
    if sys.argv[1:] == ["--extensions"]:
        tag, worker, output = "extensions_hardware", "paired_extensions.py", "paired_extensions.json"
    if sys.argv[1:] == ["--dated"]:
        tag,worker,output="dated_hardware","may_replay.py","dated_results.json"
    if sys.argv[1:] == ["--small-host"]:
        tag,worker,output="small_host_hardware","small_host_workspace.py","small_host.json"
    if sys.argv[1:] == ["--queue"]:
        tag,worker,output="queue_hardware","queue_capacity.py","queue_capacity.json"
    if sys.argv[1:] == ["--mawi-pair"]:
        tag,worker,output="mawi_pair_hardware","mawi_pair.py","mawi_pair.json"
    active = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid",
                                      "--format=csv,noheader"], text=True).strip()
    if active:
        raise RuntimeError("A GPU compute process is active: " + active)
    job = win32job.CreateJobObject(None, "")
    limit = win32job.QueryInformationJobObject(job, win32job.JobObjectExtendedLimitInformation)
    limit["BasicLimitInformation"]["LimitFlags"] |= (
        win32job.JOB_OBJECT_LIMIT_JOB_MEMORY | win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE)
    limit["JobMemoryLimit"] = 12 * 2**30
    win32job.SetInformationJobObject(job, win32job.JobObjectExtendedLimitInformation, limit)
    destination = run_directory()
    with tempfile.TemporaryDirectory(dir=destination, prefix="compile_") as temp:
        phase = Path(temp) / "phase"
        phase.write_text("preflight", encoding="ascii")
        recorder = HostSampler(phase)
        recorder.csv_path = destination / (tag+".csv")
        os.environ["MPLCONFIGDIR"] = str(Path(temp) / "mpl")
        env = dict(os.environ, TEMP=temp, TMP=temp, CUPY_CACHE_DIR=str(Path(temp) / "cache"),
                   CUPY_CACHE_IN_MEMORY="1", CUPY_GPU_MEMORY_LIMIT=str(6*2**30),
                   PYTHONDONTWRITEBYTECODE="1")
        recorder.start()
        child = None
        try:
            initial = recorder._rows[0][5]
            if initial > 24*1024 or psutil.virtual_memory().available < 8*2**30:
                raise RuntimeError("Insufficient free host or GPU memory.")
            child = subprocess.Popen([sys.executable, "-B", "-u", str(HERE/worker),
                                      str(phase), str(destination/output)], env=env)
            h = win32api.OpenProcess(0x0100 | 0x0001, False, child.pid)
            win32job.AssignProcessToJobObject(job, h)
            h.Close()
            while child.poll() is None:
                used = recorder._rows[-1][5]
                if (used > 31.5*1024 or used-initial > 21*1024
                        or psutil.virtual_memory().available < 4*2**30):
                    raise RuntimeError("Configured memory stop line reached.")
                time.sleep(.07)
            if child.returncode:
                raise SystemExit(child.returncode)
        finally:
            if child and child.poll() is None:
                child.terminate()
                child.wait(timeout=10)
            summary = recorder.stop(destination/(tag+".png"))
            gaps = [b[0]-a[0] for a,b in zip(recorder._rows,recorder._rows[1:])]
            summary.update(max_gap_s=max(gaps,default=0),gaps_over_250ms=sum(x>.25 for x in gaps),
                           host_job_limit_gib=12, host_free_stop_gib=4, cupy_limit_gib=6)
            (destination/(tag+".json")).write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")
            job.Close()


if __name__ == "__main__":
    main()
