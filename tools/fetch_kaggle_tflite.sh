#!/usr/bin/env bash
# Download every .tflite and tflite.json from the output of a Kaggle kernel (account caerno) into a folder.
#   tools/fetch_kaggle_tflite.sh <kernel-slug> <out-dir>
set -euo pipefail
slug=$1; out=$2; mkdir -p "$out"
T=$(cat ~/.kaggle/access_token)
curl -s -H "Authorization: Bearer $T" "https://www.kaggle.com/api/v1/kernels/output?userName=caerno&kernelSlug=$slug" |
python3 -c "
import json, sys
for f in json.load(sys.stdin).get('files', []):
    n = f.get('fileName', '')
    if n.endswith('.tflite') or n.endswith('tflite.json'):
        print(n, f['url'])" |
while read -r name url; do
    curl -s -L -o "$out/$(basename "$name")" "$url" && echo "$out/$(basename "$name") $(du -h "$out/$(basename "$name")" | cut -f1)"
done
