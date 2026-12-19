"""Model đang nạp chạy bằng GPU hay CPU (macOS).

Ollama báo thẳng qua /api/ps: `size` là tổng bộ nhớ model chiếm, `size_vram` là phần nằm trên GPU
(size_vram ≈ size: chạy hết bằng GPU; nhỏ hơn: một phần chạy bằng CPU; 0: chỉ CPU).

LM Studio không báo số này, nên chỉ ghi lại model đang nạp dạng nào (GGUF hay MLX) và độ dài ngữ cảnh.
"""
from __future__ import annotations

import asyncio
import time
from typing import Any

import httpx

from . import runtime as rt

_MB = 1024 * 1024
TTL_S = 5


def _ollama() -> dict[str, Any]:
    from .ollama import OLLAMA_URL, ctx_of

    ps = httpx.get(f"{OLLAMA_URL}/api/ps", timeout=5).json().get("models", [])
    if not ps:
        return {"mode": "idle"}
    m = max(ps, key=lambda x: x.get("size") or 0)
    size, vram = m.get("size") or 0, m.get("size_vram") or 0
    mode = "cpu" if vram <= 0 else "spill" if vram < size * 0.97 else "gpu"
    return {"mode": mode, "backend": "Metal" if vram else "CPU", "model": m.get("name"),
            "ctx": m.get("context_length") or ctx_of(m.get("name", "")), "vram_mb": round(vram / _MB),
            "shared_mb": round((size - vram) / _MB) if mode == "spill" else 0, "ram_mb": round(size / _MB),
            "gpu_pct": round(vram / size * 100) if size else 0, "runtime": "ollama"}


def _lmstudio() -> dict[str, Any]:
    from .lmstudio import LM_URL

    r = httpx.get(f"{LM_URL}/api/v0/models", timeout=5)
    on = [m for m in r.json().get("data", []) if m.get("state") == "loaded" and m.get("type") != "embeddings"]
    if not on:
        return {"mode": "idle"}
    m = on[0]
    return {"mode": "loaded", "backend": str(m.get("compatibility_type") or "").upper() or "LM Studio", "model": m.get("id"),
            "ctx": m.get("loaded_context_length"), "runtime": "lmstudio"}


def detect() -> dict[str, Any]:
    """{"mode": "gpu"|"spill"|"cpu"|"loaded"|"idle"|"unknown", ...} cho model đang nạp (model lớn nhất nếu có nhiều)."""
    try:
        return _ollama() if rt.is_ollama() else _lmstudio()
    except (httpx.HTTPError, ValueError, AttributeError):
        return {"mode": "unknown"}


_cache: dict[str, Any] = {"t": 0.0, "v": {"mode": "unknown"}, "rt": ""}
_lock = asyncio.Lock()


async def engine_status() -> dict[str, Any]:
    """Như detect() nhưng có nhớ tạm, dùng cho /api/status (được hỏi vài giây 1 lần)."""
    async with _lock:
        if time.monotonic() - _cache["t"] > TTL_S or _cache["rt"] != rt.current():
            _cache["v"] = await asyncio.to_thread(detect)
            _cache["t"], _cache["rt"] = time.monotonic(), rt.current()
        return _cache["v"]
