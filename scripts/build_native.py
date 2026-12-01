"""Build the small C++17 sampling library; no global install or Python headers."""
from pathlib import Path
import os, platform, shutil, subprocess, sys

root=Path(__file__).resolve().parents[1]
out=root/'pcreducer'/'_native'
out.mkdir(exist_ok=True)
source=root/'native'/'spatial.cpp'
if sys.platform=='win32':
    target=out/'spatial.dll'
    if shutil.which('cl'):
        command=['cl','/nologo','/O2','/EHsc','/std:c++17','/utf-8','/LD',str(source),'/Fe:'+str(target),'/Fo:'+str(out/'spatial.obj')]
    else:
        cc=shutil.which('g++') or shutil.which('clang++')
        if not cc: raise SystemExit('C++17 compiler missing. Open Visual Studio x64 Native Tools prompt, or install LLVM/MinGW.')
        command=[cc,'-O3','-std=c++17','-shared',str(source),'-o',str(target)]
else:
    cc=shutil.which('clang++') or shutil.which('g++')
    if not cc: raise SystemExit('C++17 compiler missing. macOS: xcode-select --install')
    target=out/('libspatial.dylib' if sys.platform=='darwin' else 'libspatial.so')
    command=[cc,'-O3','-std=c++17','-fPIC','-dynamiclib' if sys.platform=='darwin' else '-shared',str(source),'-o',str(target)]
subprocess.run(command,check=True,cwd=out)
(out/'build.txt').write_text(f'{platform.platform()}\n{platform.machine()}\n',encoding='utf-8')
print(target)
