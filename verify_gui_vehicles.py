import sys
import os
sys.path.append(r'C:\VANET\sumo-1.20.0\tools')
os.environ['SUMO_HOME'] = r'C:\VANET\sumo-1.20.0'
import traci
import time

cfg_path = r'c:\vanet sybil detection\vanet_dataset\config\urban_grid.sumo.cfg'
screenshot_path = r'c:\vanet sybil detection\reports\sumo_gui_t30.png'
viewsettings_path = r'c:\vanet sybil detection\vanet_dataset\config\viewsettings.xml'

# Ensure reports directory exists
os.makedirs(r'c:\vanet sybil detection\reports', exist_ok=True)

# Generate viewsettings.xml
viewsettings_content = """<?xml version="1.0" encoding="UTF-8"?>
<viewsettings>
    <scheme name="real world">
        <opengl minScale="1" vehicleExaggeration="4.0"/>
    </scheme>
    <viewport zoom="180" x="500" y="500"/>
    <delay value="0"/>
</viewsettings>
"""
with open(viewsettings_path, 'w', encoding='utf-8') as f:
    f.write(viewsettings_content)

sumo_gui_cmd = [
    r'C:\VANET\sumo-1.20.0\bin\sumo-gui.exe',
    '-c', cfg_path,
    '--gui-settings-file', viewsettings_path,
    '--start',
    '--quit-on-end',
    '--window-size', '1280,800'
]

print("Starting SUMO-GUI via TraCI...")
traci.start(sumo_gui_cmd)

# Step to t = 30.0 s
t = 0.0
while t < 30.0:
    traci.simulationStep()
    t = traci.simulation.getTime()

visible_vehicles = traci.vehicle.getIDList()
print(f"SUMO-GUI reached t = {t:.1f} s")
print(f"Number of running/visible vehicles: {len(visible_vehicles)}")

# Take screenshot
traci.gui.screenshot("View #0", screenshot_path)
traci.simulationStep()
time.sleep(1.0) # give window manager time to save screenshot buffer

# Get sample of vehicle positions
positions = [traci.vehicle.getPosition(vid) for vid in visible_vehicles[:10]]
print(f"Sample vehicle positions (first 10): {positions}")

traci.close()
print(f"Screenshot saved to: {screenshot_path}")
