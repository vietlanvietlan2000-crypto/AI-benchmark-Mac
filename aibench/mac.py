"""Hỏi macOS: chip, số nhân GPU, bộ nhớ chung, nguồn điện. Chỉ dùng lệnh có sẵn (sysctl, ioreg, vm_stat, pmset), không cần sudo.

Chạy trên hệ điều hành khác (lúc phát triển) thì mọi hàm trả None / rỗng chứ không báo lỗi.
"""
from __future__ import annotations

import platform
import re
import subprocess
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
MB = 1024 * 1024
APP_DIRS = (Path("/Applications"), Path.home() / "Applications")


def run(*cmd: str, timeout: float = 10) -> str:
    """Kết quả in ra của một lệnh; "" nếu không có lệnh đó hoặc lỗi."""
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
        return r.stdout if r.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def sysctl(name: str) -> str:
    return run("sysctl", "-n", name).strip()


def sysctl_int(name: str) -> int | None:
    v = sysctl(name)
    return int(v) if re.fullmatch(r"-?\d+", v) else None


def app(name: str) -> Path | None:
    """Đường dẫn <name>.app trong /Applications hoặc ~/Applications."""
    return next((d / f"{name}.app" for d in APP_DIRS if (d / f"{name}.app").is_dir()), None)


# ----- chip + bộ nhớ (không đổi khi máy đang chạy nên chỉ hỏi 1 lần) -----------------------------------
@lru_cache(maxsize=1)
def is_apple_silicon() -> bool:
    return sysctl_int("hw.optional.arm64") == 1


@lru_cache(maxsize=1)
def chip() -> str:
    """Tên chip, vd. "Apple M6 Pro"."""
    return sysctl("machdep.cpu.brand_string")


@lru_cache(maxsize=1)
def gpu_cores() -> int | None:
    m = re.search(r'"gpu-core-count"\s*=\s*(\d+)', run("ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"))
    return int(m.group(1)) if m else None


@lru_cache(maxsize=1)
def macos_version() -> str:
    return platform.mac_ver()[0]


@lru_cache(maxsize=1)
def ram_total_mb() -> int | None:
    v = sysctl_int("hw.memsize")
    return round(v / MB) if v else None


def gpu_limit_mb() -> int | None:
    """Phần bộ nhớ chung macOS cho GPU dùng. Mặc định khoảng 2/3 RAM (máy tới 36 GB) hoặc 3/4 RAM (máy lớn hơn);
    người dùng có thể tự nâng bằng sysctl iogpu.wired_limit_mb."""
    total = ram_total_mb()
    if not total:
        return None
    custom = sysctl_int("iogpu.wired_limit_mb")
    if custom and custom > 0:
        return min(custom, total)
    return round(total * (2 / 3 if total <= 36 * 1024 else 3 / 4))


def parse_vm_stat(out: str) -> int | None:
    """RAM đang dùng (MB) như Activity Monitor: ứng dụng (anonymous - purgeable) + wired + nén."""
    size = re.search(r"page size of (\d+) bytes", out)
    pages = {k.strip('" ').lower(): int(v) for k, v in re.findall(r'^(.+?):\s+(\d+)\.?\s*$', out, re.M)}
    if not size or "pages wired down" not in pages:
        return None
    used = (pages.get("anonymous pages", pages.get("pages active", 0)) - pages.get("pages purgeable", 0)
            + pages["pages wired down"] + pages.get("pages occupied by compressor", 0))
    return round(max(0, used) * int(size.group(1)) / MB)


def ram_used_mb() -> int | None:
    return parse_vm_stat(run("vm_stat"))


def parse_ioreg(out: str) -> tuple[float | None, float | None]:
    """(GPU sử dụng %, bộ nhớ GPU đang dùng MB) từ `ioreg -c IOAccelerator`."""
    u = re.search(r'"Device Utilization %"\s*=\s*(\d+)', out)
    m = re.search(r'"In use system memory"\s*=\s*(\d+)', out)
    return (float(u.group(1)) if u else None), (round(int(m.group(1)) / MB, 1) if m else None)


def gpu_load() -> tuple[float | None, float | None]:
    return parse_ioreg(run("ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"))


# ----- nguồn điện: MacBook chạy pin hoặc bật Chế độ nguồn điện thấp thì chip bị giảm tốc ------------------
def power_source() -> dict[str, bool]:
    """{"battery": đang chạy bằng pin, "low_power": đang bật Chế độ nguồn điện thấp}."""
    return {"battery": "'Battery Power'" in run("pmset", "-g", "batt"),
            "low_power": bool(re.search(r"^\s*(?:lowpowermode|powermode)\s+1\b", run("pmset", "-g"), re.M))}
