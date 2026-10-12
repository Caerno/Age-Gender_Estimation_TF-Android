#!/usr/bin/env bash
# Local debug build.
#   tools/build.sh                      - build with whatever is in app/src/main/assets/
#   tools/build.sh a.tflite [b.tflite]  - check each model (tools/check_model.py), copy it into assets, build
# Output: dist/utkface-<date>.apk
# Machine paths (JAVA_HOME, ANDROID_HOME, GRADLE_USER_HOME, PYTHON, CHIPS_DIR) come from the environment
# or from tools/local.env (not in git).
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f tools/local.env ] && source tools/local.env
export JAVA_HOME ANDROID_HOME GRADLE_USER_HOME
PYTHON=${PYTHON:-python3}
for m in "$@"; do
    "$PYTHON" tools/check_model.py "$m" ${CHIPS_DIR:-} 2>&1 | grep -v -E "^WARNING|tensorflow/|cuda|TF-TRT|oneDNN|rebuild|NUMA|^[WI]0000"
    [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "model $m failed the check, build stopped"; exit 1; }
    cp "$m" app/src/main/assets/
done
ls app/src/main/assets/*.tflite >/dev/null 2>&1 || echo "WARNING: no .tflite in assets; the app will build but ask for a model"
echo "sdk.dir=$ANDROID_HOME" > local.properties
./gradlew --no-daemon assembleDebug
mkdir -p dist
out=dist/utkface-$(date +%Y%m%d-%H%M).apk
cp app/build/outputs/apk/debug/app-debug.apk "$out"
echo "done: $(pwd)/$out ($(du -h "$out" | cut -f1))"
