import subprocess
import shutil
import sys
import os

net_file = r'c:\vanet sybil detection\vanet_dataset\config\urban_grid.net.xml'
out_rou = r'c:\vanet sybil detection\vanet_dataset\config\urban_grid_routes.rou.xml'
veins_rou = r'c:\vanet sybil detection\examples\veins\urban_grid_routes.rou.xml'

cmd = [
    sys.executable,
    r'C:\VANET\sumo-1.20.0\tools\randomTrips.py',
    '-n', net_file,
    '-r', out_rou,
    '-e', '600.0',
    '-p', '0.2',
    '--min-distance', '200.0',
    '--trip-attributes', 'type="type_normal" departLane="best" departSpeed="max"',
    '--validate'
]

print("Running randomTrips to generate over-saturated demand (p=0.2, end=600)...")
res = subprocess.run(cmd, capture_output=True, text=True)
print("Return code:", res.returncode)
if res.returncode != 0:
    print("STDOUT:", res.stdout)
    print("STDERR:", res.stderr)
else:
    # Also copy to examples/veins
    shutil.copyfile(out_rou, veins_rou)
    print(f"Routes successfully written to {out_rou} and copied to {veins_rou}")

