"""Low-rate supplementary process and device metrics.

MLflow native system metrics remain authoritative for system GPU/CPU/RAM
utilization and power. NVML memory here is whole-device memory, NOT process or
model allocation. Peaks are sampled and are lower bounds on true peaks.
"""
from __future__ import annotations
import os
import resource
import threading
import time
import numpy as np


class ResourceSampler:
    def __init__(self, interval_seconds=5., gpu_index=0):
        import psutil
        self.interval_seconds = float(interval_seconds)
        self.process = psutil.Process(os.getpid())
        self.samples = []
        self.last_sample = -float('inf')
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self.nvml = None
        self.gpu = None
        try:
            import pynvml
            pynvml.nvmlInit()
            self.gpu = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
            self.nvml = pynvml
        except ImportError:
            pass
        except Exception as exc:
            # NVML can be installed on machines without a working NVIDIA driver.
            if not isinstance(exc, pynvml.NVMLError):
                raise
        self.process.cpu_percent(None)

    def sample(self, force=False):
        with self._lock:
            return self._sample_locked(force)

    def _sample_locked(self, force=False):
        now = time.monotonic()
        if not force and now - self.last_sample < self.interval_seconds:
            return None
        self.last_sample = now
        sample = {'resources/process_rss_gb': self.process.memory_info().rss / 2**30,
                  'resources/process_rss_peak_os_gb': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
                  'resources/cpu_process_utilization_pct': self.process.cpu_percent(None)}
        if self.nvml is not None:
            try:
                mem = self.nvml.nvmlDeviceGetMemoryInfo(self.gpu)
                sample.update({'resources/gpu_device_vram_used_gb': mem.used / 2**30,
                               'resources/gpu_device_vram_free_gb': mem.free / 2**30})
            except self.nvml.NVMLError:
                pass
            try:
                sample['resources/gpu_temperature_c'] = self.nvml.nvmlDeviceGetTemperature(
                    self.gpu, self.nvml.NVML_TEMPERATURE_GPU)
            except self.nvml.NVMLError:
                pass
            try:
                processes = self.nvml.nvmlDeviceGetComputeRunningProcesses(self.gpu)
                usage = [p.usedGpuMemory for p in processes if p.pid == os.getpid()
                         and p.usedGpuMemory is not None and 0 <= p.usedGpuMemory < 2**63]
                if usage:
                    sample['resources/gpu_process_vram_used_gb'] = sum(usage) / 2**30
            except (self.nvml.NVMLError, AttributeError, NotImplementedError):
                pass
        self.samples.append(sample)
        return sample

    def start_background(self, interval_seconds=0.5):
        if interval_seconds <= 0:
            raise ValueError('background sampling interval must be positive')
        if self._thread is not None:
            raise RuntimeError('background sampler already started')
        def collect():
            while not self._stop.is_set():
                self.sample(force=True)
                self._stop.wait(interval_seconds)
        self._thread = threading.Thread(target=collect, name='ppo-resource-sampler', daemon=True)
        self._thread.start()

    def summary(self):
        with self._lock:
            samples = list(self.samples)
        out = {}
        for key in ('resources/process_rss_gb', 'resources/gpu_device_vram_used_gb',
                    'resources/gpu_process_vram_used_gb'):
            values = [s[key] for s in samples if key in s]
            if values:
                out[f'summary/{key.split("/")[1]}_sampled_peak'] = max(values)
                out[f'summary/{key.split("/")[1]}_sampled_p95'] = float(np.percentile(values, 95))
        return out

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        if self.nvml is not None:
            self.nvml.nvmlShutdown()
            self.nvml = None
