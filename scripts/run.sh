#!/usr/bin/env bash
# Usage: scripts/run.sh            # CPU preview mode (relief generator)
#        SNAP3D_GENERATOR=hunyuan3d scripts/run.sh
#        SNAP3D_GENERATOR=trellis SNAP3D_BLENDER=/path/to/blender scripts/run.sh
set -euo pipefail
cd "$(dirname "$0")/../backend"
exec uvicorn app.main:app --host "${HOST:-0.0.0.0}" --port "${PORT:-8000}"
