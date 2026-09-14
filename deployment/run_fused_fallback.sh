#!/usr/bin/env bash
# Usage: bash run_fused_fallback.sh ROLE INPUT_DIR OUTPUT_ROOT MODEL_DIR
set -e
set -o pipefail

if [ "$#" -ne 4 ]; then
  echo "Usage: $0 base_model_base_test|incremental_model_base_test|incremental_model_incremental_test INPUT_DIR OUTPUT_ROOT MODEL_DIR" >&2
  exit 2
fi

ROLE="$1"
INPUT_DIR="$2"
OUTPUT_ROOT="$3"
MODEL_DIR="$4"
RUNTIME_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROFILE="$RUNTIME_ROOT/configs/competition_acceptance_v4.yaml"

case "$ROLE" in
  base_model_base_test)
    STATE=base
    IR_ID=det_ir_opt_v1
    SAR_ID=det_sar_opt_v1
    ;;
  incremental_model_base_test|incremental_model_incremental_test)
    STATE=incremental_candidate
    IR_ID=det_ir_opt_v1_inc_r2_round_1_score_sprint_c2_candidate
    SAR_ID=det_sar_opt_v1_inc_r2_round_1_score_sprint_c0_candidate
    ;;
  *) echo "Unknown role: $ROLE" >&2; exit 2 ;;
esac

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source "${XA_VENV:-/root/xa-202601/venv}/bin/activate"
export PYTHONPATH="$RUNTIME_ROOT:${PYTHONPATH:-}"
NAMESPACE="$(python -c 'import sys,yaml; print(yaml.safe_load(open(sys.argv[1], encoding="utf-8"))["submission_sets"][sys.argv[2]]["output_directory"])' "$PROFILE" "$ROLE")"
OUTPUT_DIR="$OUTPUT_ROOT/$NAMESPACE"
if [ -e "$OUTPUT_DIR" ]; then
  echo "Use a new output root: $OUTPUT_ROOT" >&2
  exit 2
fi

ARGS=(
  --input-dir "$INPUT_DIR" --output-dir "$OUTPUT_DIR"
  --report-json "$OUTPUT_ROOT/$ROLE.json" --sensor AUTO --warmup-routes
  --sensor-model "$MODEL_DIR/sensor_v1.om"
  --scene-model "$MODEL_DIR/scene_v1.om"
  --decision-model "$MODEL_DIR/decision_v1.om"
  --det-ir-model "$MODEL_DIR/$IR_ID.om"
  --det-sar-model "$MODEL_DIR/$SAR_ID.om"
  --acceptance-profile "$PROFILE" --acceptance-state "$STATE" --submission-set "$ROLE"
)
if [ "$STATE" = "incremental_candidate" ]; then
  ARGS+=(
    --det-ir-old-model "$MODEL_DIR/det_ir_opt_v1.om"
    --det-sar-old-model "$MODEL_DIR/det_sar_opt_v1.om"
  )
fi
python -m tools.run_ascend_submission "${ARGS[@]}"
