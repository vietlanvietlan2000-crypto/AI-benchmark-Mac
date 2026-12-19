"""Giám sát GPU Apple (chip M) – không cần mật khẩu quản trị.

Nguồn số đo, theo thứ tự ưu tiên:
  1. macmon (mã nguồn mở, giấy phép MIT, install.sh tải về tools/macmon): GPU sử dụng, nhiệt độ, công suất GPU,
     công suất cả chip, bộ nhớ, swap. Chạy `macmon pipe`, mỗi dòng là 1 JSON.
  2. ioreg (có sẵn trong macOS): chỉ có mức sử dụng và bộ nhớ GPU, không có nhiệt độ và công suất.

Khác với card NVIDIA rời: "power" ở đây là riêng phần GPU trong chip, "chip" là cả chip (CPU + GPU + bộ nhớ…). Số đo của
nvidia-smi là cả card (gồm VRAM), nên so với máy NVIDIA thì "chip" gần tương đương hơn.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from . import mac

NO_POWER_W = 0.05  # cả lần đo không vượt mức này nghĩa là máy không cho đọc công suất (vd. máy ảo), không phải GPU dùng 0 W
_active: "GpuMonitor | None" = None  # bộ đo đang chạy: thanh trạng thái lấy số mới nhất từ đây, khỏi mở thêm macmon
_snap: dict[str, Any] = {"t": 0.0, "v": {}}
_snap_lock = threading.Lock()


def macmon_cmd() -> list[str] | None:
    env = os.environ.get("AIBENCH_MACMON")
    if env:
        return json.loads(env) if env.startswith("[") else [env]
    local = mac.TOOLS / "macmon"
    if local.is_file() and os.access(local, os.X_OK):
        return [str(local)]
    exe = shutil.which("macmon") or next((p for p in ("/opt/homebrew/bin/macmon", "/usr/local/bin/macmon") if Path(p).is_file()), None)
    return [exe] if exe else None


def _mb(v: Any) -> float | None:
    return None if v is None else round(float(v) / mac.MB, 1)


def parse(line: str) -> dict[str, float | None] | None:
    """1 dòng JSON của macmon → số đo. None nếu dòng không đúng dạng."""
    try:
        d = json.loads(line)
        util = d.get("gpu_active_ratio")  # macmon bản cũ: gpu_usage = [MHz, tỉ lệ]
        if util is None:
            util = (d.get("gpu_usage") or [0, None])[1]
        mem = d.get("memory") or {}
        vram = d.get("gpu_mem_in_use")
        return {"util": None if util is None else round(float(util) * 100, 1),
                "vram": _mb(vram if vram is not None else mem.get("ram_usage")),
                "temp": (lambda t: round(t, 1) if t else None)((d.get("temp") or {}).get("gpu_temp_avg")),
                "power": None if d.get("gpu_power") is None else round(float(d["gpu_power"]), 3),
                "chip": (lambda p: None if p is None else round(float(p), 3))(d.get("chip_power", d.get("all_power"))),
                "swap": _mb(mem.get("swap_usage")), "ram": _mb(mem.get("ram_usage"))}
    except (ValueError, TypeError, AttributeError, IndexError):
        return None


def _once() -> dict[str, Any]:
    """1 số đo mới nhất cho thanh trạng thái (nhớ tạm 2,5 giây)."""
    if _active and _active.samples and time.perf_counter() - _active.seen < 5:
        return _active.samples[-1]
    with _snap_lock:
        if time.monotonic() - _snap["t"] < 2.5:
            return _snap["v"]
        cmd, v = macmon_cmd(), None
        if cmd:
            try:
                out = subprocess.run([*cmd, "pipe", "-s", "1", "-i", "200"], capture_output=True, text=True, timeout=8).stdout
                v = parse((out.strip().splitlines() or [""])[-1])
            except (OSError, subprocess.SubprocessError):
                pass
        if v is None:
            util, vram = mac.gpu_load()
            v = {"util": util, "vram": vram}
        _snap.update(t=time.monotonic(), v=v)
        return v


def gpu_info() -> dict[str, Any]:
    """Tên GPU, bộ nhớ, công suất hiện tại. {} nếu không phải máy Mac chip Apple."""
    name, total = mac.chip(), mac.ram_total_mb()
    if not name or not total:
        return {}
    cores, now = mac.gpu_cores(), _once()
    return {"name": name + (f" ({cores}-core GPU)" if cores else ""), "vram_total_mb": total,
            "vram_used_mb": round(now["ram"]) if now.get("ram") else mac.ram_used_mb(), "usable_mb": mac.gpu_limit_mb(),
            "driver": "macOS " + mac.macos_version(), "power_w": now.get("power") or None,  # 0 W: máy ảo không cho đọc
             "unified": True,
            "sensors": "macmon" if macmon_cmd() else "ioreg"}


class GpuMonitor:
    """Lấy mẫu GPU liên tục ở luồng nền.

    Mỗi mẫu: {"t": giây từ lúc start, "util": %, "vram": MB bộ nhớ GPU, "temp": °C, "power": W (GPU), "chip": W (cả chip),
    "swap": MB, "ram": MB}
    """

    def __init__(self, interval_ms: int = 500):
        self.interval_ms = interval_ms
        self.samples: list[dict[str, Any]] = []
        self.source = ""
        self.seen = 0.0
        self._proc: subprocess.Popen | None = None
        self._stop = threading.Event()
        self._t0 = 0.0

    @property
    def available(self) -> bool:
        return bool(self.source)

    def start(self) -> None:
        global _active
        self._t0 = time.perf_counter()
        cmd = macmon_cmd()
        if cmd:
            try:
                self._proc = subprocess.Popen([*cmd, "pipe", "-s", "0", "-i", str(self.interval_ms)], stdout=subprocess.PIPE,
                                              stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, text=True)
            except OSError:
                self._proc = None
        if self._proc:
            self.source = "macmon"
            threading.Thread(target=self._read, args=(self._proc,), daemon=True).start()
        elif mac.is_apple_silicon():
            self.source = "ioreg"
            threading.Thread(target=self._poll, daemon=True).start()
        _active = self

    def _add(self, m: dict[str, Any]) -> None:
        self.seen = time.perf_counter()
        self.samples.append({"t": round(self.seen - self._t0, 2), **m})

    def _read(self, proc: subprocess.Popen) -> None:
        assert proc.stdout
        for line in proc.stdout:
            m = parse(line)
            if m:
                self._add(m)
        if not self._stop.is_set() and mac.is_apple_silicon():  # macmon tự dừng giữa chừng (vd. chưa hỗ trợ chip này): đo tiếp bằng ioreg
            self.source = "ioreg"
            self._poll()

    def _poll(self) -> None:
        while not self._stop.is_set():
            util, vram = mac.gpu_load()
            self._add({"util": util, "vram": vram, "temp": None, "power": None, "chip": None, "swap": None, "ram": None})
            self._stop.wait(max(0.2, self.interval_ms / 1000))

    def stop(self) -> None:
        global _active
        self._stop.set()
        if self._proc:
            self._proc.terminate()
            try:
                self._proc.wait(3)
            except subprocess.TimeoutExpired:
                self._proc.kill()
            self._proc = None
        if _active is self:
            _active = None

    def mark(self) -> int:
        """Đánh dấu vị trí hiện tại, dùng với summary() để thống kê riêng 1 giai đoạn."""
        return len(self.samples)

    def _has(self, key: str) -> bool:
        """Máy có đọc được công suất không (máy ảo và chip macmon chưa biết luôn trả 0)."""
        return any((x.get(key) or 0) > NO_POWER_W for x in self.samples)

    def summary(self, since: int = 0) -> dict[str, float | None]:
        """Thống kê các mẫu từ vị trí `since`."""
        s = self.samples[since:]

        def col(k: str) -> list[float]:
            return [x[k] for x in s if x.get(k) is not None]

        def avg(v: list[float]) -> float | None:
            return round(sum(v) / len(v), 1) if v else None

        def mx(v: list[float]) -> float | None:
            return max(v) if v else None

        power = col("power") if self._has("power") else []
        chip = col("chip") if self._has("chip") else []
        swap = col("swap")
        return {
            "util_avg": avg(col("util")),
            "util_max": mx(col("util")),
            "vram_peak_mb": mx(col("vram")),
            "temp_max": mx(col("temp")),
            "power_avg_w": avg(power),
            "power_max_w": mx(power),
            "energy_wh": self.energy_wh(since),
            "chip_avg_w": avg(chip),
            "chip_energy_wh": self.energy_wh(since, "chip"),
            "swap_added_mb": round(max(0.0, max(swap) - swap[0]), 1) if swap else None,
        }

    def energy_wh(self, since: int = 0, key: str = "power") -> float | None:
        """Điện năng đã tiêu thụ (Wh) từ vị trí `since`: cộng dồn công suất × thời gian giữa các mẫu."""
        if not self._has(key):
            return None
        s = [x for x in self.samples[max(0, since - 1):] if x.get(key) is not None]
        if len(s) < 2:
            return None
        joules = sum((b["t"] - a["t"]) * (a[key] + b[key]) / 2 for a, b in zip(s, s[1:]))
        return round(joules / 3600, 4)

    def chart(self, max_points: int = 300) -> dict[str, Any]:
        """Dữ liệu biểu đồ theo định dạng chung của Module.run()."""
        s = list(self.samples)
        s = s[::max(1, len(s) // max_points)]
        return {
            "title": "GPU theo thời gian",
            "x": [x["t"] for x in s],
            "series": [
                {"name": "GPU sử dụng", "unit": "%", "data": [x["util"] for x in s]},
                {"name": "Bộ nhớ GPU", "unit": "MB", "data": [x["vram"] for x in s]},
                *([{"name": "Nhiệt độ", "unit": "°C", "data": [x["temp"] for x in s]}] if any(x["temp"] for x in s) else []),
                *([{"name": "Công suất", "unit": "W", "data": [x["power"] for x in s]}] if self._has("power") else []),
            ],
        }
