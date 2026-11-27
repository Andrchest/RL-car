import os
from types import SimpleNamespace
import pytest
from algorithms.resources import ResourceSampler


def test_sampler_rate_limit_and_summary():
    pytest.importorskip('psutil')
    sampler = ResourceSampler(interval_seconds=100)
    try:
        first = sampler.sample()
        assert first['resources/process_rss_gb'] > 0
        assert sampler.sample() is None
        assert sampler.summary()['summary/process_rss_gb_sampled_peak'] > 0
    finally:
        sampler.close()


def test_nvml_process_memory_is_not_device_memory(monkeypatch):
    import sys
    class NvmlError(Exception): pass
    fake = SimpleNamespace(NVMLError=NvmlError, NVML_TEMPERATURE_GPU=0,
                           nvmlInit=lambda: None, nvmlShutdown=lambda: None,
                           nvmlDeviceGetHandleByIndex=lambda i: i,
                           nvmlDeviceGetMemoryInfo=lambda h: SimpleNamespace(used=4 * 2**30, free=4 * 2**30),
                           nvmlDeviceGetTemperature=lambda h, sensor: 40,
                           nvmlDeviceGetComputeRunningProcesses=lambda h: [
                               SimpleNamespace(pid=os.getpid(), usedGpuMemory=2**30),
                               SimpleNamespace(pid=os.getpid() + 1, usedGpuMemory=2**30)])
    monkeypatch.setitem(sys.modules, 'pynvml', fake)
    sampler = ResourceSampler()
    try:
        sample = sampler.sample(force=True)
        assert sample['resources/gpu_device_vram_used_gb'] == 4
        assert sample['resources/gpu_process_vram_used_gb'] == 1
        assert sample['resources/process_rss_peak_os_gb'] > 0
        fake.nvmlDeviceGetComputeRunningProcesses = lambda h: (_ for _ in ()).throw(NvmlError())
        assert 'resources/gpu_process_vram_used_gb' not in sampler.sample(force=True)
    finally:
        sampler.close()


def test_background_sampler_collects_and_closes():
    import time
    sampler = ResourceSampler(interval_seconds=100)
    try:
        sampler.start_background(interval_seconds=.01)
        time.sleep(.05)
        assert len(sampler.samples) >= 2
        assert 'summary/process_rss_gb_sampled_peak' in sampler.summary()
    finally:
        sampler.close()
    assert sampler._thread is None


def test_tracking_disabled_accepts_system_metrics(monkeypatch):
    monkeypatch.setenv('MLFLOW_DISABLED', '1')
    from tracking.mlflow_tracker import tracked_run
    with tracked_run(log_system_metrics=True) as tracker:
        assert not tracker.enabled
        tracker.log_metrics({'x': 1}, step=1)
