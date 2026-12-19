#!/bin/bash
# AI Bench Mac installer / trinh cai dat (Apple Silicon: M1 tro len, macOS 14 tro len).
#
#   curl -fsSL https://raw.githubusercontent.com/vietlanvietlan2000-crypto/AI-benchmark-Mac/main/install.sh | bash
#
# Khong can sudo, khong can Xcode hay Homebrew. Chay lai lenh nay de cap nhat; ket qua da do duoc giu nguyen.
#
# Bien moi truong tuy chon:
#   AIBENCH_DIR         thu muc cai (mac dinh: ~/AI Bench Mac)
#   AIBENCH_SOURCE      cai tu thu muc nay thay vi tai tu GitHub
#   AIBENCH_NO_SETUP=1  khong mo trinh cai dat tung buoc
set -euo pipefail

main() {
  local REPO="vietlanvietlan2000-crypto/AI-benchmark-Mac" BRANCH="main"
  local MACMON_VER="0.12.3"
  local MACMON_SHA="257eb11b388e0c94a62c70951c38cb083b81290deec6ebc3ea4aa103bd1ea94c"
  local DIR="${AIBENCH_DIR:-$HOME/AI Bench Mac}"

  step() { printf '\n\033[96;1m[%s/4] %s\033[0m\n' "$1" "$2"; }
  good() { printf '  \033[92m✓\033[0m %s\n' "$1"; }
  warn() { printf '  \033[93m!\033[0m %s\n' "$1"; }
  fail() { printf '  \033[91m✗ %s\033[0m\n' "$1" >&2; exit 1; }

  printf '\n\033[96;1m  AI BENCH MAC · Tech by Lân\033[0m  –  installer / trình cài đặt\n'

  step 1 "Kiểm tra máy / Checking this Mac"
  [ "$(uname -s)" = "Darwin" ] || fail "Bản này chỉ dành cho macOS / macOS only."
  # sysctl cho biết chip thật, kể cả khi Terminal đang chạy qua Rosetta (uname -m khi đó trả x86_64)
  [ "$(sysctl -n hw.optional.arm64 2>/dev/null || echo 0)" = "1" ] || fail "Cần Mac chip Apple (M1 trở lên) / Apple Silicon Mac required."
  local OS; OS="$(sw_vers -productVersion)"
  [ "${OS%%.*}" -ge 14 ] || fail "macOS $OS quá cũ, cần macOS 14 trở lên / macOS 14 or later required."
  good "$(sysctl -n machdep.cpu.brand_string) · macOS $OS"

  TMP_DIR="$(mktemp -d)"; trap 'rm -rf "${TMP_DIR:?}"' EXIT

  step 2 "Tải AI Bench Mac / Downloading"
  local SRC
  if [ -n "${AIBENCH_SOURCE:-}" ]; then
    SRC="$AIBENCH_SOURCE"
  else
    curl -fsSL "https://codeload.github.com/$REPO/tar.gz/refs/heads/$BRANCH" -o "$TMP_DIR/src.tgz"
    mkdir "$TMP_DIR/src"; tar -xzf "$TMP_DIR/src.tgz" -C "$TMP_DIR/src" --strip-components 1; SRC="$TMP_DIR/src"
  fi
  [ -f "$SRC/aibench/__main__.py" ] || fail "Mã nguồn tải về không đủ / incomplete download."
  mkdir -p "$DIR"
  if [ ! "$SRC" -ef "$DIR" ]; then
    # Chỉ thay mã nguồn; results/, tools/, runtime.json, cloud.json và hóa đơn của người dùng giữ nguyên
    rm -rf "${DIR:?}/aibench"
    local f
    for f in aibench Invoice_Ana pyproject.toml uv.lock .python-version README.md LICENSE install.sh run.command; do
      ditto "$SRC/$f" "$DIR/$f"
    done
  fi
  chmod +x "$DIR/run.command" "$DIR/install.sh"
  good "$DIR"

  step 3 "Cài công cụ đo GPU (macmon $MACMON_VER) / GPU sensor tool"
  if [ "$("$DIR/tools/macmon" --version 2>/dev/null || true)" = "macmon $MACMON_VER" ]; then
    good "đã có / already installed"
  elif curl -fsSL "https://github.com/vladkens/macmon/releases/download/v$MACMON_VER/macmon-v$MACMON_VER-aarch64-apple-darwin.tar.gz" -o "$TMP_DIR/macmon.tgz" \
       && echo "$MACMON_SHA  $TMP_DIR/macmon.tgz" | shasum -a 256 -c - >/dev/null 2>&1; then
    mkdir -p "$DIR/tools" "$TMP_DIR/macmon"
    tar -xzf "$TMP_DIR/macmon.tgz" -C "$TMP_DIR/macmon"
    cp "$TMP_DIR/macmon/macmon" "$DIR/tools/macmon"; cp "$TMP_DIR/macmon/LICENSE" "$DIR/tools/macmon-LICENSE"
    chmod +x "$DIR/tools/macmon"
    good "không cần mật khẩu quản trị / no admin password needed"
  else
    warn "Không tải được hoặc sai mã kiểm tra: app vẫn chạy nhưng không đo được nhiệt độ, công suất."
    warn "Download failed or checksum mismatch: the app works without temperature and power."
  fi

  step 4 "Cài Python và thư viện / Installing Python and libraries"
  export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"
  if ! command -v uv >/dev/null 2>&1; then
    curl -fsSL https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh >/dev/null
  fi
  command -v uv >/dev/null 2>&1 || fail "Không cài được uv / could not install uv."
  cd "$DIR"
  uv sync --frozen --no-dev
  good "xong / done"

  if [ "${AIBENCH_NO_SETUP:-}" = "1" ]; then
    good "Mở app / start: \"$DIR/run.command\""
    return 0
  fi
  # curl | bash chiếm stdin nên phải đọc câu trả lời từ bàn phím qua /dev/tty
  if (exec </dev/tty) 2>/dev/null; then
    uv run --no-sync python -m aibench setup </dev/tty
  else
    uv run --no-sync python -m aibench setup --yes
  fi
}

main "$@"
