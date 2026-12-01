import os
import glob
import shutil

patterns_to_remove = [
    "examples/veins/erlangen*",
    "override_*.ini",
    "examples/veins/override_*.ini",
    "examples/veins/test_override*.ini",
    "examples/veins/test_*.rou.xml",
    "examples/veins/test_*.ini",
    "examples/veins/test_*.csv",
    "examples/veins/stdout_*.log",
    "examples/veins/stdout*.log",
    "examples/veins/raw_logs_run0_initial",
    "stdout*.log",
    "stderr*.log",
    "sumo_*.log",
    "run.log",
    "prompt_dump.txt",
    "gdb_*.txt",
    "examples/veins/vanet_dataset.csv",
    "examples/veins/vanet_override_test.ini"
]

manifest_lines = []
deleted_count = 0
total_bytes = 0

for pat in patterns_to_remove:
    for f in glob.glob(pat):
        if os.path.isfile(f):
            sz = os.path.getsize(f)
            manifest_lines.append(f"{f}\t{sz} bytes")
            total_bytes += sz
            os.remove(f)
            deleted_count += 1
        elif os.path.isdir(f):
            manifest_lines.append(f"{f}\tDIR")
            shutil.rmtree(f)
            deleted_count += 1

# Also clean __pycache__
for root, dirs, files in os.walk('.'):
    for d in dirs:
        if d == '__pycache__':
            full_path = os.path.join(root, d)
            manifest_lines.append(f"{full_path}\tDIR (__pycache__)")
            shutil.rmtree(full_path)
            deleted_count += 1

os.makedirs('reports', exist_ok=True)
manifest_path = "reports/cleanup_manifest_gate_b.txt"
with open(manifest_path, 'w') as out:
    out.write(f"CLEANUP MANIFEST - GATE (b) WORKSPACE SANITIZATION\n")
    out.write(f"Total Entries Removed: {deleted_count}\n")
    out.write(f"Total Bytes Cleaned: {total_bytes} bytes\n")
    out.write("=" * 80 + "\n\n")
    for line in sorted(manifest_lines):
        out.write(line + "\n")

print(f"Cleanup completed. Removed {deleted_count} files/directories ({total_bytes} bytes).")
print(f"Manifest saved to {manifest_path}")

