"""Trình cài đặt từng bước. Chạy: python -m aibench setup   (install.sh tự gọi sau khi tải mã nguồn)

  [1/5] Kiểm tra máy          chip Apple, số nhân GPU, bộ nhớ chung, ổ đĩa, công cụ đo GPU (macmon)
  [2/5] Chọn runtime          Ollama hay LM Studio; mặc định chọn bên đã có trên máy
  [3/5] Kiểm tra runtime      thiếu thì hỏi rồi cài, mở server
  [4/5] Gợi ý và tải model    theo phần bộ nhớ macOS cho GPU dùng
  [5/5] Hoàn tất              lối tắt ngoài Desktop, mở ứng dụng
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable

from . import mac
from . import runtime as rt
from .gpu import macmon_cmd
from .lmstudio import LM_URL, lms_path, lmstudio_app
from .ollama import OLLAMA_URL, ollama_exe, start_ollama

ROOT = Path(__file__).resolve().parent.parent
OLLAMA_ZIP = "https://github.com/ollama/ollama/releases/latest/download/Ollama-darwin.zip"
OLLAMA_TEAM = "3MU9H2V9Y9"  # mã nhà phát triển của Infra Technologies (Ollama) trong chữ ký số của Apple
STEPS = 5
COMFORT = 0.7  # model đề xuất chỉ chiếm tới chừng này phần bộ nhớ dành cho GPU, để máy còn chỗ chạy trình duyệt
EN = False
YES = False


def L(vi: str, en: str) -> str:
    return en if EN else vi


def color(code: str, s: str) -> str:
    return f"\033[{code}m{s}\033[0m"


def step(n: int, title: str) -> None:
    print("\n" + color("96;1", f"[{n}/{STEPS}] {'█' * n}{'░' * (STEPS - n)}  {title}"))


def ok(s: str) -> None:
    print("  " + color("92", "✓") + " " + s)


def warn(s: str) -> None:
    print("  " + color("93", "!") + " " + s)


def bad(s: str) -> None:
    print("  " + color("91", "✗") + " " + s)


def info(s: str) -> None:
    print("    " + s)


def ask(question: str, default: str = "") -> str:
    """Hỏi người dùng; Enter (hoặc chế độ --yes, hoặc không có bàn phím) lấy giá trị mặc định."""
    if YES:
        print(f"  ? {question} → {default or '-'}")
        return default
    try:
        return input(color("97;1", f"  ? {question} ")).strip() or default
    except EOFError:
        print()
        return default


def yes(question: str, default: bool = True) -> bool:
    a = ask(question + (" [Y/n]" if default else " [y/N]"), "y" if default else "n").lower()
    return a[:1] in ("y", "c")  # y = yes, c = có


def run_live(cmd: list[str]) -> int:
    """Chạy lệnh và để nó in thẳng tiến độ ra màn hình."""
    try:
        return subprocess.run(cmd).returncode
    except OSError as e:
        bad(str(e))
        return 1


def gb(mb: float) -> str:
    return f"{mb / 1024:.1f}".replace(".", "." if EN else ",")


def up(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=3) as r:
            return r.status == 200
    except (OSError, ValueError):
        return False


def ollama_up() -> bool:
    return up(f"{OLLAMA_URL}/api/version")


def lms_up() -> bool:
    return up(f"{LM_URL}/v1/models")


def wait_for(cond: Callable[[], bool], seconds: int, label: str) -> bool:
    t0 = time.time()
    while time.time() - t0 < seconds:
        if cond():
            print()
            return True
        print(f"\r    {label} {int(time.time() - t0)}s / {seconds}s ", end="", flush=True)
        time.sleep(2)
    print()
    return False


# ----- 1. máy ----------------------------------------------------------------------------------
def check_hardware() -> None:
    step(1, L("Kiểm tra máy", "Checking this Mac"))
    total, limit, cores = mac.ram_total_mb() or 0, mac.gpu_limit_mb() or 0, mac.gpu_cores()
    ok(f"{mac.chip()}" + (f" · GPU {cores} " + L("nhân", "cores") if cores else "") + f" · macOS {mac.macos_version()}")
    ok(L(f"Bộ nhớ chung {gb(total)} GB · GPU dùng được khoảng {gb(limit)} GB",
         f"Unified memory {gb(total)} GB · about {gb(limit)} GB usable by the GPU"))
    free = shutil.disk_usage(Path.home()).free / 2**30
    (ok if free > 20 else warn)(L(f"Ổ đĩa còn trống {free:.0f} GB", f"{free:.0f} GB of free disk space"))
    if platform.machine() != "arm64":
        warn(L("Python đang chạy qua Rosetta (giả lập). Chạy lại install.sh để cài Python cho chip Apple.",
               "Python runs under Rosetta (emulated). Re-run install.sh to get native Python."))
    if macmon_cmd():
        ok(L("macmon đã có: đo được GPU, nhiệt độ và công suất, không cần mật khẩu",
             "macmon found: GPU load, temperature and power can be measured, no password needed"))
    else:
        warn(L("Chưa có macmon: chỉ đo được mức sử dụng và bộ nhớ GPU. Chạy lại install.sh hoặc: brew install macmon",
               "macmon is missing: only GPU load and memory can be measured. Re-run install.sh or: brew install macmon"))
    p = mac.power_source()
    if p["battery"] or p["low_power"]:
        warn(L("Khi benchmark hãy cắm sạc và tắt Chế độ nguồn điện thấp để số đo đúng khả năng của máy.",
               "Plug in the charger and turn off Low Power Mode before benchmarking."))


# ----- 2. runtime ------------------------------------------------------------------------------
def usable(k: str) -> bool:
    return rt.installed(k) or (ollama_up() if k == "ollama" else lms_up())


def choose_runtime(arg: str | None) -> None:
    step(2, L("Chọn phần mềm chạy model", "Choosing the model runtime"))
    have = {k: usable(k) for k in rt.NAMES}
    for k, v in have.items():
        (ok if v else info)(f"{rt.name(k):<9} " + (L("đã có trên máy", "already on this Mac") if v else L("chưa có", "not installed")))
    cur = rt.current()
    if not rt.CONFIG.exists() or not have[cur]:
        cur = next((k for k in (cur, "ollama", "lmstudio") if have[k]), rt.DEFAULT)
    pick = arg if arg in rt.NAMES else None
    if not pick:
        info(L("[1] Ollama    – nhẹ, tự cài được, tải model bằng ollama pull", "[1] Ollama    – lightweight, installed automatically"))
        info(L("[2] LM Studio – có giao diện quản lý model, chạy được cả GGUF và MLX (định dạng riêng của Apple)",
               "[2] LM Studio – app with a model manager, runs both GGUF and MLX (Apple's format)"))
        a = ask(L(f"Chọn (Enter = {rt.name(cur)}):", f"Pick one (Enter = {rt.name(cur)}):"), "1" if cur == "ollama" else "2")
        pick = "lmstudio" if a.strip().lower() in ("2", "lmstudio", "lm studio") else "ollama"
    rt.set_current(pick)
    ok(f"Runtime: {rt.name(pick)}")


# ----- 3. cài + mở runtime ----------------------------------------------------------------------
def install_ollama() -> bool:
    """Tải Ollama.app từ trang phát hành chính thức, kiểm tra chữ ký của Apple rồi chép vào Applications."""
    target = Path("/Applications") if os.access("/Applications", os.W_OK) else Path.home() / "Applications"
    with tempfile.TemporaryDirectory() as tmp:
        z, app = Path(tmp) / "Ollama.zip", Path(tmp) / "x" / "Ollama.app"
        if run_live(["curl", "-fL", "--progress-bar", "-o", str(z), OLLAMA_ZIP]) != 0:
            return False
        if run_live(["ditto", "-xk", str(z), str(app.parent)]) != 0 or not app.is_dir():
            return False
        req = f'=anchor apple generic and certificate leaf[subject.OU] = "{OLLAMA_TEAM}"'
        if subprocess.run(["codesign", "--verify", "--deep", "--strict", "-R", req, str(app)], capture_output=True).returncode != 0:
            bad(L("Chữ ký số của Ollama tải về không đúng, đã bỏ.", "The downloaded Ollama has an unexpected signature; discarded."))
            return False
        target.mkdir(parents=True, exist_ok=True)
        return run_live(["ditto", str(app), str(target / "Ollama.app")]) == 0


def check_ollama() -> bool:
    if not ollama_exe() and not ollama_up():
        bad(L("Ollama chưa được cài.", "Ollama is not installed."))
        if not yes(L("Tải và cài Ollama từ trang chính thức ngay bây giờ?", "Download and install Ollama from its official release now?")):
            return False
        if not install_ollama() or not ollama_exe():
            bad(L("Chưa cài được Ollama. Cài tay tại https://ollama.com/download rồi chạy lại.",
                  "Could not install Ollama. Install it from https://ollama.com/download and run setup again."))
            return False
    if not ollama_up():
        info(L("Đang mở Ollama...", "Starting Ollama..."))
        start_ollama()
        if not wait_for(ollama_up, 20, L("Đang chờ Ollama", "Waiting for Ollama")):
            info(L("Ứng dụng Ollama chưa bật server, đang bật trực tiếp...", "The Ollama app has not started its server; starting it directly..."))
            start_ollama(serve=True)
            wait_for(ollama_up, 40, L("Đang chờ Ollama", "Waiting for Ollama"))
    if ollama_up():
        ok(L("Ollama đang chạy", "Ollama is running"))
        return True
    warn(L("Ollama chưa trả lời. Mở Ollama trong Applications rồi chạy lại.", "Ollama is not responding. Open it from Applications and run setup again."))
    return False


def check_lmstudio() -> bool:
    if not lmstudio_app() and not lms_path() and not lms_up():
        bad(L("LM Studio chưa được cài.", "LM Studio is not installed."))
        brew = shutil.which("brew")
        if brew and yes(L("Cài LM Studio bằng Homebrew ngay bây giờ?", "Install LM Studio with Homebrew now?")):
            run_live([brew, "install", "--cask", "lm-studio"])
        elif not YES:
            info(L("Đang mở trang tải LM Studio. Tải bản Mac, kéo LM Studio vào Applications.",
                   "Opening the LM Studio download page. Get the Mac build and drag it into Applications."))
            subprocess.run(["open", "https://lmstudio.ai/download"])
            ask(L("Cài xong thì nhấn Enter...", "Press Enter once it is installed..."))
        if not lmstudio_app():
            bad(L("Vẫn chưa thấy LM Studio trong Applications. Cài xong rồi chạy lại.", "LM Studio is still not in Applications. Install it and run setup again."))
            return False
    if not lms_path():  # lệnh lms chỉ có sau khi LM Studio chạy lần đầu
        info(L("Đang mở LM Studio lần đầu để nó tạo lệnh lms. Hãy làm xong màn hình chào mừng.",
               "Opening LM Studio once so it creates the lms command. Finish its welcome screen."))
        if lmstudio_app():
            subprocess.run(["open", "-a", str(lmstudio_app())])
        if not wait_for(lambda: lms_path() is not None, 180, L("Đang chờ LM Studio", "Waiting for LM Studio")):
            bad(L("Chưa có lệnh lms. Mở LM Studio rồi chạy lại.", "No lms command yet. Open LM Studio and run setup again."))
            return False
    if not lms_up():
        run_live([lms_path() or "lms", "server", "start"])
        wait_for(lms_up, 40, L("Đang chờ server LM Studio", "Waiting for the LM Studio server"))
    (ok if lms_up() else warn)(L("Server LM Studio ", "LM Studio server ") + (L("đang chạy", "is running") if lms_up() else L("chưa bật", "is off")))
    return True


# ----- 4. model --------------------------------------------------------------------------------
def need_mb(size_gb: float) -> float:
    """Cùng công thức với giao diện: file model +5% +300 MB + ngữ cảnh 8.192 token."""
    return size_gb * 1024 * 1.05 + 300 + size_gb * 2.3 * 8


def fit(size_gb: float, limit_mb: float) -> str:
    need = need_mb(size_gb)
    return "ok" if need <= limit_mb - 1024 else "tight" if need <= limit_mb else "no"


def recommend(catalog: list[dict[str, Any]], limit_mb: float) -> dict[str, Any] | None:
    """Model đọc được ảnh (chạy đủ 3 bài test) lớn nhất mà máy vẫn còn dư bộ nhớ; không có thì model nhỏ nhất."""
    vision = [m for m in catalog if m["vision"]]
    return max((m for m in vision if need_mb(m["size_gb"]) <= limit_mb * COMFORT), key=lambda m: m["size_gb"],
               default=min(vision, key=lambda m: m["size_gb"], default=None))


def installed_models() -> set[str]:
    try:
        if rt.is_ollama():
            with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=10) as r:
                names = {m.get("name", "") for m in json.loads(r.read()).get("models", [])}
            return names | {n.removesuffix(":latest") for n in names}
        out = mac.run(lms_path() or "lms", "ls", "--json", timeout=60)
        return {m.get("modelKey", "") for m in json.loads(out or "[]")}
    except (OSError, ValueError):
        return set()


def suggest_models(ready: bool) -> None:
    step(4, L("Gợi ý model theo cấu hình máy", "Suggested models for this Mac"))
    limit = mac.gpu_limit_mb() or 0
    catalog = json.loads((Path(__file__).parent / "catalog.json").read_text(encoding="utf-8"))[rt.current()]
    have, pick = installed_models() if ready else set(), recommend(catalog, limit)
    label = {"ok": color("92", L("✓ phù hợp", "✓ fits")), "tight": color("93", L("△ vừa sát bộ nhớ", "△ barely fits")),
             "no": color("91", L("✗ quá lớn", "✗ too large"))}
    info(L(f"GPU dùng được khoảng {gb(limit)} GB", f"About {gb(limit)} GB usable by the GPU") + "\n")
    for i, m in enumerate(catalog, 1):
        kind = L("chữ + ảnh", "text + vision") if m["vision"] else L("chỉ chữ  ", "text only    ")
        print(f"   {color('96;1', '★') if m is pick else ' '} {i:2}. {m['key']:24} {m['size_gb']:5.1f} GB  {kind}  {label[fit(m['size_gb'], limit)]}"
              + (L("  (đã có)", "  (installed)") if m["key"] in have else ""))
    print()
    info(L("★ = đề xuất. Model \"chữ + ảnh\" chạy được cả 3 bài test; \"chỉ chữ\" chỉ chạy Benchmark GPU.",
           "★ = recommended. \"text + vision\" models run all 3 tests; \"text only\" runs the GPU benchmark only."))
    if not ready:
        warn(L(f"{rt.name()} chưa sẵn sàng nên bỏ qua bước tải model.", f"{rt.name()} is not ready, so model download is skipped."))
        return
    default = str(catalog.index(pick) + 1) if pick and pick["key"] not in have else ""
    a = ask(L(f"Nhập số model muốn tải, cách nhau dấu phẩy (Enter = {default or 'không tải'}, 0 = bỏ qua):",
              f"Numbers to download, comma-separated (Enter = {default or 'none'}, 0 = skip):"), default)
    chosen = [catalog[int(x) - 1] for x in a.replace(" ", "").split(",") if x.isdigit() and 1 <= int(x) <= len(catalog)]
    chosen = [m for m in chosen if m["key"] not in have]
    big = [m["key"] for m in chosen if fit(m["size_gb"], limit) == "no"]
    if big and not yes(L(f"{', '.join(big)} quá lớn so với máy này. Vẫn tải?", f"{', '.join(big)} is too large for this Mac. Download anyway?"), False):
        chosen = [m for m in chosen if m["key"] not in big]
    if not chosen:
        info(L("Không tải model nào.", "No models to download."))
        return
    total, free = sum(m["size_gb"] for m in chosen), shutil.disk_usage(Path.home()).free / 2**30
    if total + 2 > free:
        bad(L(f"Cần {total:.0f} GB nhưng ổ đĩa chỉ còn {free:.0f} GB.", f"{total:.0f} GB needed but only {free:.0f} GB is free."))
        return
    fmt = "--gguf"
    if not rt.is_ollama():
        info(L("GGUF: cùng định dạng với máy Windows, nên so kết quả được. MLX: định dạng của Apple, thường nhanh hơn trên Mac.",
               "GGUF: same format as on Windows, so results are comparable. MLX: Apple's format, usually faster on a Mac."))
        if ask(L("Tải định dạng nào? [1] GGUF  [2] MLX (Enter = GGUF):", "Which format? [1] GGUF  [2] MLX (Enter = GGUF):"), "1").strip() == "2":
            fmt = "--mlx"
    for i, m in enumerate(chosen, 1):
        print(color("96", f"\n  ↓ [{i}/{len(chosen)}] {m['key']} ({m['size_gb']:.1f} GB)"))
        cmd = [ollama_exe() or "ollama", "pull", m["key"]] if rt.is_ollama() else [lms_path() or "lms", "get", m["key"], fmt, "-y"]
        code = run_live(cmd)
        (ok if code == 0 else bad)(m["key"] + (L(" đã tải xong", " downloaded") if code == 0 else L(" tải lỗi", " failed")))


# ----- 5. hoàn tất ------------------------------------------------------------------------------
def make_shortcut() -> bool:
    """File .command ngoài Desktop: bấm đúp là mở Terminal và chạy app."""
    import shlex

    f = Path.home() / "Desktop" / "AI Bench Mac.command"
    try:
        f.write_text(f"#!/bin/bash\nexec {shlex.quote(str(ROOT / 'run.command'))}\n", encoding="utf-8")
        f.chmod(0o755)
        return True
    except OSError as e:
        bad(str(e))
        return False


def finish() -> None:
    step(5, L("Hoàn tất", "Finishing"))
    if yes(L("Tạo lối tắt \"AI Bench Mac\" ngoài Desktop?", "Create an \"AI Bench Mac\" shortcut on the Desktop?")):
        (ok if make_shortcut() else warn)(L("Lối tắt ngoài Desktop", "Desktop shortcut"))
    ok(L(f"AI Bench Mac đã cài tại: {ROOT}", f"AI Bench Mac is installed in: {ROOT}"))
    info(L("Mở app: bấm đúp lối tắt ngoài Desktop (hoặc run.command); trình duyệt tự mở http://127.0.0.1:8775",
           "To start: double-click the Desktop shortcut (or run.command); the browser opens http://127.0.0.1:8775"))
    if not YES and yes(L("Mở AI Bench Mac ngay bây giờ?", "Start AI Bench Mac now?")):
        subprocess.run(["open", str(ROOT / "run.command")])


def main(assume_yes: bool = False, lang: str | None = None, runtime: str | None = None) -> None:
    global EN, YES
    YES = assume_yes
    if sys.platform != "darwin" or not mac.is_apple_silicon():
        sys.exit("AI Bench Mac chỉ chạy trên máy Mac chip Apple (M1 trở lên) / needs an Apple Silicon Mac.")
    print(color("96;1", "\n  AI BENCH MAC · Tech by Lân") + "  –  setup")
    EN = (lang or ask("Ngôn ngữ / Language: [1] Tiếng Việt  [2] English", "1")).lower() in ("2", "en", "english")
    check_hardware()
    choose_runtime(runtime)
    step(3, L(f"Kiểm tra {rt.name()}", f"Checking {rt.name()}"))
    suggest_models(check_ollama() if rt.is_ollama() else check_lmstudio())
    finish()
