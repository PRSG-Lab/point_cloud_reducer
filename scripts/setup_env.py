"""Create/update only this application's virtual environment."""
from pathlib import Path
import os
import subprocess
import sys
import venv


def main():
    if not (3, 12) <= sys.version_info[:2] < (3, 16):
        raise SystemExit("Python 3.12~3.15가 필요합니다. 현재: " + sys.version.split()[0])
    root = Path(__file__).resolve().parents[1]
    env = root / ".venv"
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.exists():
        print("프로그램 전용 .venv를 생성합니다.", flush=True)
        venv.EnvBuilder(with_pip=True).create(env)
    check = subprocess.run([str(python), "-c", "import sys; raise SystemExit(not ((3,12) <= sys.version_info[:2] < (3,16)))"])
    if check.returncode:
        raise SystemExit("기존 .venv의 Python 버전이 맞지 않습니다. 해당 환경을 보관한 뒤 지원 버전으로 새로 만드세요.")
    subprocess.run([str(python), "-m", "pip", "install", "--disable-pip-version-check", "-r", str(root / "requirements.txt")], check=True, cwd=root)
    builder = root / "scripts/build_native.py"
    if builder.exists():
        result = subprocess.run([str(python), str(builder)], cwd=root)
        if result.returncode:
            print("\n네이티브 공간 엔진 빌드를 완료하지 못했습니다.")
            print("Python 대체 엔진은 입력 200,000점 이하에서만 사용할 수 있습니다.")
            print("대용량 처리는 C++17 컴파일러 설치 후 scripts/build_native.py를 다시 실행하세요.")
    print("전용 환경 설치 완료. 시스템 Python 패키지는 변경하지 않았습니다.")


if __name__ == "__main__":
    main()
