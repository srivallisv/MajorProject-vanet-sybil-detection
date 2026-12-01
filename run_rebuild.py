import subprocess
import os

OMNET_DIR = r"C:\VANET\omnetpp-6.0.2"
bash_path = os.path.join(OMNET_DIR, r"tools\win32.x86_64\usr\bin\bash.exe")

env = os.environ.copy()
env['MSYSTEM'] = 'MINGW64'

build_cmd = 'cd /c/VANET/omnetpp-6.0.2 && . ./setenv -q && cd "/c/vanet sybil detection/src" && make clean && make MODE=release -j8'
res = subprocess.run([bash_path, "-l", "-c", build_cmd], env=env, capture_output=True, text=True)
print("STDOUT:", res.stdout[-2000:] if len(res.stdout) > 2000 else res.stdout)
print("STDERR:", res.stderr[-2000:] if len(res.stderr) > 2000 else res.stderr)
print("EXIT CODE:", res.returncode)
