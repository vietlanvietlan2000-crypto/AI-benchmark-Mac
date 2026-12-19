#!/bin/bash
# Bấm đúp để mở AI Bench Mac. Giữ cửa sổ này mở trong khi dùng app.
cd "$(dirname "$0")" || exit 1
export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"
printf '\n  AI Bench Mac - đang khởi động / starting...\n\n'
echo "  [1/3] Kiểm tra môi trường Python / Checking the Python environment..."
if ! uv sync --frozen --no-dev -q; then
  echo "  ✗ Chưa chuẩn bị được môi trường Python. Kiểm tra Internet rồi chạy lại, hoặc chạy lại install.sh."
  echo "    Could not prepare the Python environment. Check the internet connection, or re-run install.sh."
  read -r -p "  Enter... " _
  exit 1
fi
echo "        ✓ xong / done"
uv run --no-sync python -m aibench serve --open || read -r -p "  Enter... " _
