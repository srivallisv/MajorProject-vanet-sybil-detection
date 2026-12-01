import subprocess

gdb_cmds = """run
frame 0
info registers
bt 10
quit
"""
with open('gdb_cmds.txt', 'w') as f:
    f.write(gdb_cmds)

cmd = [
    r'C:\VANET\omnetpp-6.0.2\tools\win32.x86_64\msys2_shell.cmd',
    '-mingw64', '-defterm', '-no-start', '-here',
    '-c', 'source /c/VANET/omnetpp-6.0.2/setenv -q && cd /c/vanet\\ sybil\\ detection/examples/veins && gdb -x ../../gdb_cmds.txt --args opp_run_release -m -n .:../../src/veins --image-path=../../images -l ../../src/veins -u Cmdenv -c UrbanGrid -r 0 --sim-time-limit=10s urban_grid.ini'
]

res = subprocess.run(cmd, capture_output=True, text=True)
print("STDOUT:\n", res.stdout[-3000:])
print("STDERR:\n", res.stderr)

