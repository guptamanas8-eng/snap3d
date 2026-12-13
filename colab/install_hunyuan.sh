#!/usr/bin/env bash
# Install Tencent Hunyuan3D-2 (shape model) into a Python environment.
# Usage: colab/install_hunyuan.sh <python> <checkout-dir>
# Kept in the repository (not the notebook) so fixes arrive with `git pull`.
set -euo pipefail
PY="$1"
DIR="$2"
[ -d "$DIR/.git" ] || git clone -q --depth 1 https://github.com/Tencent/Hunyuan3D-2 "$DIR"
"$PY" -m pip install -q -r "$DIR/requirements.txt"
"$PY" -m pip install -q -e "$DIR"
# Hunyuan3D-2's checkpoints use the DINOv2 layer names from transformers 4.x.
# transformers 5 renamed them (attention.query -> q_proj, weights_in -> gate_proj/up_proj),
# which makes loading fail with "Missing key(s) in state_dict ... q_proj".
"$PY" -m pip install -q "transformers==4.57.6"
