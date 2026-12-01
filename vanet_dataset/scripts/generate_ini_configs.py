#!/usr/bin/env python3
"""
generate_ini_configs.py
Generates [Config Seed_<ID>] sections in urban_grid.ini from seed_registry.csv without hand typing.
Parses all generated sections from urban_grid.ini and diffs them against seed_registry.csv.
"""

import sys
import os
import re
import pandas as pd

INI_PATH = r"examples/veins/urban_grid.ini"
REGISTRY_PATH = r"vanet_dataset/config/seed_registry.csv"

def generate_ini(registry_csv=REGISTRY_PATH, ini_path=INI_PATH):
    if not os.path.exists(registry_csv):
        raise FileNotFoundError(f"Registry not found: {registry_csv}")
    if not os.path.exists(ini_path):
        raise FileNotFoundError(f"INI file not found: {ini_path}")

    df_reg = pd.read_csv(registry_csv)

    with open(ini_path, "r", encoding="utf-8") as f:
        ini_content = f.read()

    # Find where the campaign overrides begin
    marker = "# ==============================================================================\n# 32-Seed Campaign Overrides"
    pos = ini_content.find(marker)
    if pos != -1:
        base_content = ini_content[:pos].rstrip()
    else:
        # If marker not found, look for first [Config Seed_
        first_seed = ini_content.find("[Config Seed_")
        if first_seed != -1:
            base_content = ini_content[:first_seed].rstrip()
        else:
            base_content = ini_content.rstrip()

    sections = [
        "",
        "# ==============================================================================",
        f"# 32-Seed Campaign Overrides (Generated from {os.path.basename(registry_csv)})",
        "# ==============================================================================",
        ""
    ]

    for _, row in df_reg.iterrows():
        sid = int(row['seed_id'])
        density = int(row['density'])
        t_seed = int(row['traffic_seed'])
        v_seed = int(row['veins_seed_set'])
        mix = str(row['mix_name'])
        intensity = str(row['intensity_name'])
        atk_frac = float(row['attacker_fraction'])
        m_max = int(row['m_max'])
        wm = float(row['w_multi'])
        wj = float(row['w_jump'])
        wi = float(row['w_irreg'])
        wv = float(row['w_vdf'])
        wf = float(row['w_full'])
        ba = float(row['beta_a'])
        bb = float(row['beta_b'])

        sec = [
            f"[Config Seed_{sid}]",
            f"extends = UrbanGrid_{density}",
            f"seed-set = {v_seed}",
            f"*.manager.seed = {t_seed}",
            f"# Declared: mix={mix} ({wm}/{wj}/{wi}/{wv}/{wf}), intensity={intensity} Beta({ba},{bb}), atk={atk_frac}, m_max={m_max}",
            ""
        ]
        sections.extend(sec)

    new_content = base_content + "\n\n" + "\n".join(sections).lstrip("\n")
    with open(ini_path, "w", encoding="utf-8") as f:
        f.write(new_content)

    print(f"[SUCCESS] Wrote {len(df_reg)} seed configurations to {ini_path}")

def parse_and_diff(registry_csv=REGISTRY_PATH, ini_path=INI_PATH):
    df_reg = pd.read_csv(registry_csv)
    with open(ini_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    parsed = {}
    current_sec = None
    for line in lines:
        line = line.strip()
        sec_m = re.match(r"^\[Config Seed_(\d+)\]", line)
        if sec_m:
            current_sec = int(sec_m.group(1))
            parsed[current_sec] = {}
            continue
        if current_sec is not None:
            if line.startswith("["):
                current_sec = None
                continue
            if line.startswith("extends"):
                m = re.search(r"UrbanGrid_(\d+)", line)
                if m: parsed[current_sec]['density'] = int(m.group(1))
            elif line.startswith("seed-set"):
                m = re.search(r"=\s*(\d+)", line)
                if m: parsed[current_sec]['veins_seed_set'] = int(m.group(1))
            elif line.startswith("*.manager.seed"):
                m = re.search(r"=\s*(\d+)", line)
                if m: parsed[current_sec]['traffic_seed'] = int(m.group(1))
            elif line.startswith("# Declared:"):
                # Parse declared comment
                m = re.search(r"mix=(\w+)\s*\(([^)]+)\),\s*intensity=(\w+)\s*Beta\(([^,]+),([^)]+)\),\s*atk=([^,]+),\s*m_max=(\d+)", line)
                if m:
                    parsed[current_sec]['mix_name'] = m.group(1)
                    parsed[current_sec]['weights'] = m.group(2)
                    parsed[current_sec]['intensity_name'] = m.group(3)
                    parsed[current_sec]['beta_a'] = float(m.group(4))
                    parsed[current_sec]['beta_b'] = float(m.group(5))
                    parsed[current_sec]['attacker_fraction'] = float(m.group(6))
                    parsed[current_sec]['m_max'] = int(m.group(7))

    print(f"\n{'Seed':>4} | {'Density':>7} | {'Mix Name':>15} | {'Intensity':>10} | {'Beta(a,b)':>12} | {'Atk Frac':>8} | {'m_max':>5} | {'Diff'}")
    print("-" * 80)

    all_matched = True
    for _, row in df_reg.iterrows():
        sid = int(row['seed_id'])
        if sid not in parsed:
            print(f"{sid:>4} | MISSING IN INI")
            all_matched = False
            continue
        p = parsed[sid]
        diffs = []
        if p.get('density') != int(row['density']): diffs.append(f"density {p.get('density')}!=reg {row['density']}")
        if p.get('veins_seed_set') != int(row['veins_seed_set']): diffs.append(f"v_seed {p.get('veins_seed_set')}!=reg {row['veins_seed_set']}")
        if p.get('traffic_seed') != int(row['traffic_seed']): diffs.append(f"t_seed {p.get('traffic_seed')}!=reg {row['traffic_seed']}")
        if p.get('beta_a') != float(row['beta_a']): diffs.append(f"beta_a {p.get('beta_a')}!=reg {row['beta_a']}")
        if p.get('beta_b') != float(row['beta_b']): diffs.append(f"beta_b {p.get('beta_b')}!=reg {row['beta_b']}")
        if p.get('attacker_fraction') != float(row['attacker_fraction']): diffs.append(f"atk {p.get('attacker_fraction')}!=reg {row['attacker_fraction']}")
        if p.get('m_max') != int(row['m_max']): diffs.append(f"m_max {p.get('m_max')}!=reg {row['m_max']}")

        status = "MATCH" if not diffs else "MISMATCH: " + "; ".join(diffs)
        if diffs: all_matched = False

        beta_str = f"({row['beta_a']:.1f}, {row['beta_b']:.1f})"
        print(f"{sid:>4} | {row['density']:>7} | {row['mix_name']:>15} | {row['intensity_name']:>10} | {beta_str:>12} | {row['attacker_fraction']:>8.2f} | {row['m_max']:>5} | {status}")

    print("-" * 80)
    if all_matched:
        print("[SUCCESS] All seeds in registry perfectly match parsed urban_grid.ini values!")
    else:
        print("[FAILURE] Some configurations mismatch!")

if __name__ == "__main__":
    reg = sys.argv[1] if len(sys.argv) > 1 else REGISTRY_PATH
    generate_ini(reg, INI_PATH)
    parse_and_diff(reg, INI_PATH)

