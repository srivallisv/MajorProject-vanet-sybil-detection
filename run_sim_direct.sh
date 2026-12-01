#!/bin/bash
# run_sim_direct.sh - Run one VANET Sybil simulation seed via OMNeT++ MINGW64 environment
# Usage: bash run_sim_direct.sh <seed> [sim_time_limit] [output_csv]
# Example: bash run_sim_direct.sh 0 140s two_pass_demo_dataset.csv

SEED="${1:-0}"
SIM_TIME="${2:-140s}"
OUTPUT_CSV="${3:-vanet_dataset_seed${SEED}.csv}"

source /c/VANET/omnetpp-6.0.2/setenv -q 2>/dev/null || true

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo ""
echo "=== VANET Sybil Sim — Seed=${SEED}, Time=${SIM_TIME}, CSV=${OUTPUT_CSV} ==="

cd "${SCRIPT_DIR}/examples/veins"

# Write a temporary ini override for this seed's output path
OVERRIDE_INI="/tmp/vanet_override_${SEED}.ini"
cat > "${OVERRIDE_INI}" << EOF
[General]
cmdenv-express-mode = true
cmdenv-status-frequency = 10s
cmdenv-event-banners = false
*.manager.autoShutdown = false
**.vector-recording = false
**.scalar-recording = false
output-vector-file = "\${resultdir}/\${configname}-\${runnumber}-seed${SEED}.vec"
output-scalar-file = "\${resultdir}/\${configname}-\${runnumber}-seed${SEED}.sca"

[Config Seed_${SEED}]
*.fogNode.datasetPath = "$(cygpath -m "${SCRIPT_DIR}/${OUTPUT_CSV}")"
*.fogNode.targetRowsPerClass = 999999
EOF

export SYBIL_SEED="${SEED}"

if [ -f "blacklist_table.csv" ] || [ -f "${SCRIPT_DIR}/blacklist_table.csv" ]; then
    export ENABLE_BLACKLIST=1
fi

python3 ../../bin/veins_run \
    -u Cmdenv \
    -c Seed_${SEED} \
    --seed-set=${SEED} \
    --sim-time-limit=${SIM_TIME} \
    -f "${OVERRIDE_INI}" \
    urban_grid.ini \
    > "stdout_seed${SEED}.log" 2> "stderr_seed${SEED}.log"

EXIT_CODE=$?
if [ $EXIT_CODE -eq 0 ]; then
    echo "=== Seed ${SEED} COMPLETE. Output: ${OUTPUT_CSV} ==="
else
    echo "=== Seed ${SEED} FAILED (exit ${EXIT_CODE}). Check stderr_seed${SEED}.log ==="
    tail -5 "stderr_seed${SEED}.log"
fi
exit $EXIT_CODE
