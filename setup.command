#!/bin/bash
set -e
APP_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
cd "$APP_DIR"
PYTHON_BIN=""
for CANDIDATE in python3.15 python3.14 python3.13 python3.12 python3; do
  if command -v "$CANDIDATE" >/dev/null 2>&1 && "$CANDIDATE" -c 'import sys; raise SystemExit(not ((3,12) <= sys.version_info[:2] < (3,16)))' >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v "$CANDIDATE")"
    break
  fi
done
if [ -z "$PYTHON_BIN" ]; then
  echo "Python 3.12~3.15를 설치한 뒤 다시 실행하세요."
  echo "기존 .venv가 있으면 launch.command로 실행할 수 있습니다."
  read -r -p "Enter 키를 누르면 종료합니다. "
  exit 1
fi
"$PYTHON_BIN" "$APP_DIR/scripts/setup_env.py"
echo "설치가 끝났습니다. launch.command를 실행하세요."
read -r -p "Enter 키를 누르면 종료합니다. "
