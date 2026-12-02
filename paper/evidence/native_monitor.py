"""Windows NVML and host performance sampling used for the matched run."""
import ctypes as ct
import sys
import time
from study_paths import HERE, artifact_root
sys.path.insert(0,str(artifact_root()/"src/py"))
from telemetry import HardwareTelemetryRecorder

class HostSampler(HardwareTelemetryRecorder):
    CSV_HEADER=HardwareTelemetryRecorder.CSV_HEADER+['nvml_clock_event_mask']

    def __init__(self,phase):
        super().__init__(HERE/'hardware.csv',interval_s=.08)
        import pynvml as nv
        import psutil
        self.nv,self.ps,self.phase=nv,psutil,phase
        nv.nvmlInit()
        self.device=nv.nvmlDeviceGetHandleByIndex(0)
        self.hist={};self.hostlast=None

    def _sample_once(self):
        nv,h,ps=self.nv,self.device,self.ps
        now=time.perf_counter()
        try: phase=self.phase.read_text().strip()
        except OSError: phase='start'
        if phase and phase!=self._phase:self.mark_phase(phase)
        util=nv.nvmlDeviceGetUtilizationRates(h)
        vm=ps.virtual_memory()
        class Perf(ct.Structure):
            _fields_=[('cb',ct.c_ulong)]+[(n,ct.c_size_t) for n in
                      ('used','limit','peak','pt','pa','cache','kt','kp','kn','page')]+[
                      (n,ct.c_ulong) for n in ('handles','procs','threads')]
        pi=Perf();pi.cb=ct.sizeof(pi)
        if not ct.windll.psapi.GetPerformanceInfo(ct.byref(pi),pi.cb):raise ct.WinError()
        idle,kern,user=(ct.c_uint64() for _ in range(3))
        ct.windll.kernel32.GetSystemTimes(ct.byref(idle),ct.byref(kern),ct.byref(user))
        total=kern.value+user.value
        host=0. if self.hostlast is None else 100*(1-(idle.value-self.hostlast[0])/max(1,total-self.hostlast[1]))
        self.hostlast=idle.value,total
        rss=cpu=0.
        for p in [self._root_proc,*self._root_proc.children(recursive=True)]:
            try:
                rss+=p.memory_info().rss
                ts=p.cpu_times(); used=ts.user+ts.system
                before=self.hist.get(p.pid)
                if before:cpu+=100*(used-before[0])/max(1.e-6,now-before[1])
                self.hist[p.pid]=(used,now)
            except ps.NoSuchProcess:pass
        return [round(now-self._t0,6),time.time(),self._phase,util.gpu,util.memory,
                nv.nvmlDeviceGetMemoryInfo(h).used/2**20,nv.nvmlDeviceGetPowerUsage(h)/1000,
                nv.nvmlDeviceGetClockInfo(h,nv.NVML_CLOCK_SM),nv.nvmlDeviceGetClockInfo(h,nv.NVML_CLOCK_MEM),
                nv.nvmlDeviceGetTemperature(h,nv.NVML_TEMPERATURE_GPU),host,vm.total/2**20,vm.available/2**20,
                pi.used*pi.page/2**20,pi.limit*pi.page/2**20,cpu,rss/2**20,
                nv.nvmlDeviceGetCurrentClocksEventReasons(h)]
