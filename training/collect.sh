#!/usr/bin/env bash
# Run in a GPU allocation. Each worker handles one replayable shard.
set -euo pipefail

: "${TREE:?Set TREE to your patched RoboTwin checkout}"
: "${SIM_PYTHON:?Set SIM_PYTHON to the simulator Python}"
: "${MP_CUROBO_OVERLAY:?Set MP_CUROBO_OVERLAY to the built overlay}"
if [[ $# != 2 || ! $2 =~ ^[a-z0-9_]+$ ]]; then
    echo "Usage: bash training/collect.sh OUTPUT_PARENT TASK" >&2
    exit 2
fi
package=$(cd "$(dirname "$0")/../src/robotwin_pro" && pwd -P)
export MP_ROBOTWIN_FIX_PROFILE="$package/profiles/corrected.v6.json"
export PYTHONDONTWRITEBYTECODE=1
task=$2
[[ -f "$package/precheck/$task/list.json" ]] || { echo "Unknown task $task" >&2; exit 2; }
[[ "$(git -C "$TREE" rev-parse 'HEAD^{tree}')" == e5607fc35615aa9bc5ccc02df0e52445025303e6 ]]
[[ -z "$(git -C "$TREE" status --porcelain)" ]]
[[ "$(git -C "$TREE/XPolicyLab" rev-parse HEAD)" == fa431ecd893ee706883e64fe5fe1464ec8cd928d ]]
mkdir -p "$1"
carry="$(cd "$1" && pwd -P)/$task"
collect="$package/native/collect.py"
job="collect-$(date -u +%Y%m%dT%H%M%SZ)-$$"
"$SIM_PYTHON" "$collect" prepare --carry "$carry" --job "$job" --identity \
    "{\"task\":\"$task\",\"task_config\":\"demo_clean\",\"mode\":\"range\",\"base\":0,\"target\":50,\"max_tries\":200,\"shard_size\":10}"
while true; do
    rc=0
    "$SIM_PYTHON" "$collect" worker --carry "$carry" --rt "$TREE" --task "$task" \
        --task-config demo_clean --job "$job" --worker 0 || rc=$?
    [[ $rc == 4 ]] && break
    [[ $rc == 0 ]] || exit "$rc"
done
"$SIM_PYTHON" "$collect" summarize --carry "$carry" --final
log="$carry/$job-check.log"
"$SIM_PYTHON" "$package/harness/sidecar_check.py" "$carry" --robotwin-root "$TREE" \
    --max-episodes 50 | tee "$log"
grep -E '^SCHECK_SUMMARY .*kept_with_sidecar=50 checked=50 failed=0 ok=1$' "$log"
