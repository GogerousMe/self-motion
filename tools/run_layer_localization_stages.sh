#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PHASE="${1:-1}"
if [ "$#" -gt 0 ]; then shift; fi
case "$PHASE" in
  1)
    python tools/run_layer_localization.py --phase 1 --backend torch --device cuda "$@"
    ;;
  2)
    python tools/run_layer_localization.py --phase 2 --backend torch --device cuda \
      --cases \
      r2_cloud_right7_160x48 r2_cloud_right7_320x96 \
      r2_cloud_static_160x48 r2_cloud_static_320x96 \
      r2_texture_d000_s1_160x48_same_angular_motion \
      r2_texture_d000_s1_320x96_same_angular_motion \
      r2_texture_d000_s2_160x48_same_angular_motion \
      r2_texture_d000_s2_320x96_same_angular_motion \
      r2_texture_d000_s1_320x96_same_pixel_displacement "$@"
    ;;
  3)
    python tools/run_layer_localization.py --phase 3 --backend torch --device cuda "$@"
    ;;
  *)
    echo 'Usage: bash tools/run_layer_localization_stages.sh 1|2|3 [--plan-only] [runner options]' >&2
    exit 2
    ;;
esac
