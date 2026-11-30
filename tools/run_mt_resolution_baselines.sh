#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

for SID in \
  kitti00_f001453_f001530__320x96__f000078__dt104ms__gray_resize__v01 \
  kitti04_f000153_f000232__320x96__f000080__dt104ms__gray_resize__v01
do
  FOLDER="input/stimuli/natural/kitti/${SID}"
  python tools/run_heading_feedback_end_to_end.py \
    --stimulus "${FOLDER}/${SID}.dat" \
    --intrinsics "${FOLDER}/intrinsics.json" \
    --frame-ms 104 --backend torch --device cuda \
    --mt-branches baseline spatial_only --variants off \
    --stimulus-id "${SID}" "$@"
done
