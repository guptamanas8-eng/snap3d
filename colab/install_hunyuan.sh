#!/usr/bin/env bash
# Install Tencent Hunyuan3D-2 (shape model) into a Python environment.
# Usage: colab/install_hunyuan.sh <python> <checkout-dir>
# Kept in the repository (not the notebook) so fixes arrive with `git pull`.
set -euo pipefail
PY="$1"
DIR="$2"
# pymeshlab (Hunyuan's mesh cleanup) needs libOpenGL.so.0 for its plugins.
(apt-get -qq install -y libopengl0 libegl1 > /dev/null 2>&1) || true
[ -d "$DIR/.git" ] || git clone -q --depth 1 https://github.com/Tencent/Hunyuan3D-2 "$DIR"
"$PY" -m pip install -q -r "$DIR/requirements.txt"
"$PY" -m pip install -q -e "$DIR"
# Hunyuan3D-2's checkpoints use the DINOv2 layer names from transformers 4.x.
# transformers 5 renamed them (attention.query -> q_proj, weights_in -> gate_proj/up_proj),
# which makes loading fail with "Missing key(s) in state_dict ... q_proj".
# That transformers needs huggingface_hub < 1.0, but diffusers 0.40+ needs huggingface_hub >= 1.23
# (else: "cannot import name 'resolve_revision' from 'huggingface_hub'"), so pin the
# newest diffusers that still works with it. One command so pip resolves them together.
"$PY" -m pip install -q "transformers==4.57.6" "diffusers==0.39.0" "huggingface_hub>=0.34,<1.0"
"$PY" -c "import hy3dgen.shapegen" || { echo "Hunyuan3D-2 import check failed"; exit 1; }
