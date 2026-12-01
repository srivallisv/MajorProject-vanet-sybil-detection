#!/usr/bin/env python3
import os

densities = [50, 100, 150, 200, 250, 300]
sim_dir = "examples/veins"

sumo_cfg_template = """<?xml version="1.0" encoding="UTF-8"?>
<configuration>
  <input>
    <net-file value="urban_grid.net.xml"/>
    <route-files value="urban_grid_routes.rou.xml"/>
    <additional-files value="urban_grid_buildings.add.xml,vtypes.add.xml"/>
  </input>
  <time>
    <begin value="0"/>
    <step-length value="0.1"/>
  </time>
  <processing>
    <max-num-vehicles value="{N}"/>
    <time-to-teleport value="-1"/>
    <ignore-route-errors value="true"/>
    <collision.check-junctions value="true"/>
  </processing>
  <report>
    <verbose value="false"/>
    <no-step-log value="true"/>
  </report>
</configuration>
"""

launchd_template = """<?xml version="1.0"?>
<launch>
    <copy file="urban_grid.net.xml" />
    <copy file="urban_grid_routes.rou.xml" />
    <copy file="urban_grid_buildings.add.xml" />
    <copy file="vtypes.add.xml" />
    <copy file="urban_grid_{N}.sumo.cfg" type="config" />
</launch>
"""

for N in densities:
    cfg_path = os.path.join(sim_dir, f"urban_grid_{N}.sumo.cfg")
    with open(cfg_path, "w") as f:
        f.write(sumo_cfg_template.format(N=N))
    print(f"Wrote {cfg_path}")

    launchd_path = os.path.join(sim_dir, f"urban_grid_{N}.launchd.xml")
    with open(launchd_path, "w") as f:
        f.write(launchd_template.format(N=N))
    print(f"Wrote {launchd_path}")

# Check urban_grid.ini
ini_path = os.path.join(sim_dir, "urban_grid.ini")
with open(ini_path, "r") as f:
    ini_content = f.read()

new_sections = []
for N in densities:
    section_header = f"[Config UrbanGrid_{N}]"
    if section_header not in ini_content:
        new_sections.append(f"""
[Config UrbanGrid_{N}]
seed-set = ${{seed=0}}
*.manager.launchConfig = xmldoc("urban_grid_{N}.launchd.xml")
*.fogNode.datasetPath = "vanet_dataset_N{N}.csv"
""")

if new_sections:
    with open(ini_path, "a") as f:
        f.write("".join(new_sections))
    print(f"Appended {len(new_sections)} density configurations to urban_grid.ini")
else:
    print("All density sections already present in urban_grid.ini")

