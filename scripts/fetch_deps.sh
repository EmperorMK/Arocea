#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

ORT_VER="1.32.0"
ORT_TGZ="third_party/onnxruntime-linux-x64-${ORT_VER}.tgz"
ORT_URL="https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VER}/onnxruntime-linux-x64-${ORT_VER}.tgz"
JSON_URL="https://github.com/nlohmann/json/releases/download/v3.11.3/json.hpp"
HF_BASE="https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main"

mkdir -p third_party models

if [[ ! -f "$ORT_TGZ" ]]; then
  curl -fSL "$ORT_URL" -o "$ORT_TGZ"
fi
if [[ ! -d "third_party/onnxruntime-linux-x64-${ORT_VER}" ]]; then
  tar -xzf "$ORT_TGZ" -C third_party
fi

if [[ ! -f "third_party/json.hpp" ]]; then
  curl -fSL "$JSON_URL" -o "third_party/json.hpp"
fi

if [[ ! -f "models/vocab.txt" ]]; then
  curl -fSL "${HF_BASE}/vocab.txt" -o "models/vocab.txt"
fi
if [[ ! -f "models/model_fp32.onnx" ]]; then
  curl -fSL "${HF_BASE}/onnx/model.onnx" -o "models/model_fp32.onnx"
fi

if [[ ! -f "models/model_int8.onnx" ]]; then
  echo "Generating deterministic QInt8 per-channel model_int8.onnx from model_fp32.onnx..."
  python3 -m venv /tmp/ceraa_quant_venv
  /tmp/ceraa_quant_venv/bin/pip install -q onnx onnxruntime sympy
  /tmp/ceraa_quant_venv/bin/python - <<'PY'
import onnx
from onnxruntime.quantization import quantize_dynamic, QuantType
from onnxruntime.quantization.shape_inference import quant_pre_process
quant_pre_process("models/model_fp32.onnx", "/tmp/ceraa_pre.onnx", skip_symbolic_shape=True)
m = onnx.load("/tmp/ceraa_pre.onnx")
excl = [n.name for n in m.graph.node if n.op_type == "MatMul" and "/output/dense/" in n.name and "attention" not in n.name]
quantize_dynamic("/tmp/ceraa_pre.onnx", "models/model_int8.onnx", weight_type=QuantType.QInt8, per_channel=True, nodes_to_exclude=excl)
PY
  rm -rf /tmp/ceraa_quant_venv /tmp/ceraa_pre.onnx
fi

sha256sum -c models/SHA256SUMS
echo "All dependencies verified."
