#!/usr/bin/env bash
# InferX Demo Script
# Demonstrates the full pipeline on microsoft/phi-2 (2.7B, fast to run)
#
# Usage:
#   bash scripts/demo.sh
#   MODEL_ID=TinyLlama/TinyLlama-1.1B-Chat-v1.0 bash scripts/demo.sh

set -e

MODEL_ID="${MODEL_ID:-microsoft/phi-2}"
OUTPUT_DIR="${OUTPUT_DIR:-./inferx-output/demo}"
PROFILE="${PROFILE:-interactive}"

echo "=============================================="
echo "  InferX Demo"
echo "  Model: $MODEL_ID"
echo "  Output: $OUTPUT_DIR"
echo "  Profile: $PROFILE"
echo "=============================================="

# Pre-flight check
echo ""
echo ">>> Running pre-flight check..."
inferx preflight

# Full pipeline (skip deploy for speed in demo)
echo ""
echo ">>> Running optimization pipeline (skip-deploy for demo speed)..."
inferx optimize "$MODEL_ID" \
  --output-dir "$OUTPUT_DIR" \
  --profile-name "$PROFILE" \
  --skip-deploy \
  --skip-strategies tensorrt

echo ""
echo ">>> Pipeline complete!"
echo ""
echo "Output files:"
ls -la "$OUTPUT_DIR/$(echo $MODEL_ID | tr '/' '__')/" 2>/dev/null || true

echo ""
echo ">>> Showing deployment report..."
cat "$OUTPUT_DIR/$(echo $MODEL_ID | tr '/' '__')/reports/deployment_report.md" 2>/dev/null || \
  echo "Report not generated (check output above for errors)"

echo ""
echo "=============================================="
echo "  Next Steps:"
echo "  1. Review the report above"
echo "  2. Deploy: cd $OUTPUT_DIR/.../docker && docker compose up -d"
echo "  3. Monitor: open http://localhost:3000 (Grafana)"
echo "  4. Test: curl -X POST localhost:8080/predict -d '{\"prompt\": \"Hello\"}'"
echo "=============================================="
