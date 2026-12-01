#!/bin/bash
set -u
APP_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
cd "$APP_DIR" || exit 1
if [ ! -x "$APP_DIR/.venv/bin/python" ]; then
  echo "전용 실행환경이 없습니다. 먼저 setup.command를 실행하세요."
  read -r -p "Enter 키를 누르면 종료합니다. "
  exit 1
fi
"$APP_DIR/.venv/bin/python" -m pcreducer
STATUS=$?
if [ "$STATUS" -ne 0 ]; then
  echo "프로그램을 시작하지 못했습니다. 위 오류를 확인하세요."
  read -r -p "Enter 키를 누르면 종료합니다. "
fi
exit "$STATUS"
