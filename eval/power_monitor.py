"""
Jetson 功率 / 能耗采样器

用法
----
    with PowerMonitor() as pm:
        # do work
        result = run_benchmark(...)
    metrics = pm.get_metrics()
    # metrics 含 mean_power_W, total_energy_J, samples 等

设计
----
- 默认 spawn 一个 `tegrastats` 子进程，按固定间隔采样（默认 100ms）
- 子进程的 stdout 流式 parse，提取 GPU + CPU + SOC + DRAM 功率
- __exit__ 时停止子进程，计算总能耗 = ∫ power dt
- **云上 mock 模式**：tegrastats 不存在时自动改用 mock，记录每秒采样间隔但功率写常量 25W
  这样云上 4090 也能 smoke test 整条流程，不用上 Jetson 才能 debug

兼容
----
- Jetson AGX Orin 系列（tegrastats 默认存在）
- 也支持 jetson_stats Python 包（可选，作为备选数据源）
- 云端 x86_64（mock 模式）
"""

import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Optional


# tegrastats 输出示例（不同 JetPack 版本格式略有差异）：
#   "RAM 6432/63976MB ... GR3D_FREQ 0% ... VDD_GPU_SOC 1500mW VDD_CPU_CV 800mW VDD_DDR 1200mW SOC_TEMP@45.5C"
# 我们关心的字段：
#   VDD_GPU_SOC  GPU + SOC 模组功率（mW）
#   VDD_CPU_CV   CPU 簇功率（mW）
#   VDD_DDR      DRAM 功率（mW）
# 总功率 = 三者之和 / 1000（W）

# 部分 JetPack 输出格式：`POM_5V_GPU 1500mW/2500mW`（前者瞬时，后者均值）
_PWR_RE = re.compile(
    r"(VDD_GPU_SOC|VDD_CPU_CV|VDD_DDR|VDD_IN|"
    r"POM_5V_GPU|POM_5V_CPU|POM_5V_IN)\s+(\d+)mW",
    re.IGNORECASE,
)
_TEMP_RE = re.compile(r"(SOC|GPU|CPU)_TEMP@?(\d+(?:\.\d+)?)C", re.IGNORECASE)


@dataclass
class PowerSample:
    timestamp: float        # 自 monitor 启动起的秒数
    gpu_soc_mW: int = 0
    cpu_mW: int = 0
    ddr_mW: int = 0
    total_mW: int = 0       # 三者之和或 VDD_IN 直接给（取较大者）
    soc_temp_C: float = 0.0
    gpu_temp_C: float = 0.0
    cpu_temp_C: float = 0.0


@dataclass
class PowerMetrics:
    """监控完成后返回的汇总指标。"""
    n_samples: int = 0
    duration_s: float = 0.0
    mean_power_W: float = 0.0
    p50_power_W: float = 0.0
    p95_power_W: float = 0.0
    max_power_W: float = 0.0
    total_energy_J: float = 0.0
    max_soc_temp_C: float = 0.0
    max_gpu_temp_C: float = 0.0
    thermal_throttled: bool = False
    mode: str = "tegrastats"  # "tegrastats" | "mock" | "jetson-stats"
    samples: list = field(default_factory=list)  # 完整采样


def _parse_tegrastats_line(line: str) -> Optional[PowerSample]:
    """从 tegrastats 输出一行抽取功率。"""
    pwr_dict = {m.group(1).upper(): int(m.group(2)) for m in _PWR_RE.finditer(line)}
    if not pwr_dict:
        return None

    s = PowerSample(timestamp=0.0)
    s.gpu_soc_mW = pwr_dict.get("VDD_GPU_SOC", 0) or pwr_dict.get("POM_5V_GPU", 0)
    s.cpu_mW = pwr_dict.get("VDD_CPU_CV", 0) or pwr_dict.get("POM_5V_CPU", 0)
    s.ddr_mW = pwr_dict.get("VDD_DDR", 0)

    summed = s.gpu_soc_mW + s.cpu_mW + s.ddr_mW
    direct = pwr_dict.get("VDD_IN", 0) or pwr_dict.get("POM_5V_IN", 0)
    s.total_mW = max(summed, direct)

    for m in _TEMP_RE.finditer(line):
        kind, val = m.group(1).upper(), float(m.group(2))
        if kind == "SOC":
            s.soc_temp_C = val
        elif kind == "GPU":
            s.gpu_temp_C = val
        elif kind == "CPU":
            s.cpu_temp_C = val
    return s


class PowerMonitor:
    """Context manager：with PowerMonitor() as pm: ... 后 pm.get_metrics()。"""

    def __init__(
        self,
        interval_ms: int = 100,
        mock: Optional[bool] = None,
        thermal_throttle_threshold_C: float = 85.0,
    ):
        """
        interval_ms : tegrastats 采样间隔（毫秒）
        mock        : True 强制 mock；False 强制真实；None auto（无 tegrastats 时 mock）
        thermal_throttle_threshold_C : SOC/GPU 温度超过此值标记 thermal_throttled=True
        """
        self.interval_ms = interval_ms
        self.thermal_threshold = thermal_throttle_threshold_C
        self._proc: Optional[subprocess.Popen] = None
        self._reader_thread: Optional[threading.Thread] = None
        self._mock_thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._samples: list[PowerSample] = []
        self._t0: float = 0.0
        self._mock_thread_should_run = False

        # auto-detect mock
        if mock is None:
            mock = shutil.which("tegrastats") is None
        self.mock = mock

    def __enter__(self):
        self._t0 = time.time()
        if self.mock:
            self._start_mock()
        else:
            self._start_tegrastats()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._stop.set()
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=2)
            except Exception:
                self._proc.kill()
        if self._reader_thread is not None and self._reader_thread.is_alive():
            self._reader_thread.join(timeout=2)
        if self._mock_thread is not None and self._mock_thread.is_alive():
            self._mock_thread.join(timeout=2)
        return False

    def _start_tegrastats(self):
        """启动真实 tegrastats 子进程。需要 sudo 取决于发行版。"""
        cmd = ["tegrastats", "--interval", str(self.interval_ms)]
        try:
            self._proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, bufsize=1,
            )
        except FileNotFoundError:
            # tegrastats 不存在，fallback mock
            self.mock = True
            self._start_mock()
            return

        self._reader_thread = threading.Thread(target=self._read_tegrastats, daemon=True)
        self._reader_thread.start()

    def _read_tegrastats(self):
        assert self._proc is not None
        for line in self._proc.stdout:  # type: ignore
            if self._stop.is_set():
                break
            sample = _parse_tegrastats_line(line)
            if sample is None:
                continue
            sample.timestamp = time.time() - self._t0
            self._samples.append(sample)

    def _start_mock(self):
        """云上 smoke 模式：写常量功率，确保下游逻辑能跑通。"""
        self._mock_thread_should_run = True
        self._mock_thread = threading.Thread(target=self._mock_loop, daemon=True)
        self._mock_thread.start()

    def _mock_loop(self):
        """每 interval_ms 采一个固定 25W 常量样本。"""
        while not self._stop.is_set():
            sample = PowerSample(
                timestamp=time.time() - self._t0,
                gpu_soc_mW=15000,
                cpu_mW=8000,
                ddr_mW=2000,
                total_mW=25000,
                soc_temp_C=50.0,
                gpu_temp_C=50.0,
                cpu_temp_C=45.0,
            )
            self._samples.append(sample)
            time.sleep(self.interval_ms / 1000.0)

    def get_metrics(self) -> PowerMetrics:
        """汇总采样，计算 mean / p50 / p95 / 总能耗。"""
        m = PowerMetrics(mode="mock" if self.mock else "tegrastats")
        if not self._samples:
            return m

        powers_W = [s.total_mW / 1000.0 for s in self._samples]
        powers_W.sort()
        n = len(powers_W)
        m.n_samples = n
        m.duration_s = self._samples[-1].timestamp - self._samples[0].timestamp
        m.mean_power_W = sum(powers_W) / n
        m.p50_power_W = powers_W[n // 2]
        m.p95_power_W = powers_W[min(n - 1, int(n * 0.95))]
        m.max_power_W = powers_W[-1]
        m.total_energy_J = m.mean_power_W * m.duration_s

        m.max_soc_temp_C = max((s.soc_temp_C for s in self._samples), default=0.0)
        m.max_gpu_temp_C = max((s.gpu_temp_C for s in self._samples), default=0.0)
        m.thermal_throttled = (
            m.max_soc_temp_C >= self.thermal_threshold
            or m.max_gpu_temp_C >= self.thermal_threshold
        )
        # 完整 samples 序列化为 dict（json 可保存）
        m.samples = [s.__dict__ for s in self._samples]
        return m

    def metrics_dict(self) -> dict:
        """返回 dict 便于 dump json（不含 samples 数组，节省空间）。"""
        m = self.get_metrics()
        d = {
            "n_samples": m.n_samples,
            "duration_s": round(m.duration_s, 3),
            "mean_power_W": round(m.mean_power_W, 3),
            "p50_power_W": round(m.p50_power_W, 3),
            "p95_power_W": round(m.p95_power_W, 3),
            "max_power_W": round(m.max_power_W, 3),
            "total_energy_J": round(m.total_energy_J, 3),
            "max_soc_temp_C": round(m.max_soc_temp_C, 1),
            "max_gpu_temp_C": round(m.max_gpu_temp_C, 1),
            "thermal_throttled": m.thermal_throttled,
            "mode": m.mode,
        }
        return d


def cli():
    """CLI：simulate 监控 N 秒，dump json 到 stdout。"""
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--seconds", type=float, default=3.0)
    p.add_argument("--interval_ms", type=int, default=100)
    p.add_argument("--mock", action="store_true")
    args = p.parse_args()

    with PowerMonitor(interval_ms=args.interval_ms, mock=args.mock if args.mock else None) as pm:
        time.sleep(args.seconds)
    print(json.dumps(pm.metrics_dict(), indent=2))


if __name__ == "__main__":
    cli()
