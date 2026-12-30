#!/usr/bin/env bash
# One fresh simulator and one local Pi_05 server per task and condition.
set -euo pipefail
umask 077

usage() {
    echo 'Usage: bash examples/run_task.sh [check|smoke|full] [task] [baseline|noise|light|camera|robot|background|layout|language]'
    echo 'See docs/runtime.md for TREE, CKPT, SIM_PYTHON, POLICY_PYTHON, MP_CUROBO_OVERLAY and OPENPI_DATA_HOME.'
}
fail() { printf '%s\n' "$*" >&2; exit 2; }

scope=${1:-check}
task=${2:-stamp_seal}
mode=${3:-baseline}
step=${STEP:-29999}
case "$scope" in
    --help|-h) usage; exit 0 ;;
    check|smoke|full) ;;
    *) usage >&2; exit 2 ;;
esac
(( $# <= 3 )) || fail 'Too many arguments'
[[ $task =~ ^[a-z0-9_]+$ ]] || fail 'Expected a task name'
[[ $step =~ ^(0|[1-9][0-9]*)$ ]] || fail 'Expected STEP to be a decimal checkpoint index'
case "$mode" in
    baseline|noise|light|camera|robot|background|layout|language) ;;
    *) fail 'Unknown condition' ;;
esac
for key in TREE CKPT SIM_PYTHON POLICY_PYTHON MP_CUROBO_OVERLAY OPENPI_DATA_HOME; do
    [[ ${!key:-} == /* ]] || fail "Set $key to an absolute path"
done
[[ -x $SIM_PYTHON && -x $POLICY_PYTHON ]] || fail 'Check interpreter permissions'
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
harness="$root/src/robotwin_pro/harness"
xpl="$TREE/XPolicyLab"
runs=${RUNS:-"$PWD"}
[[ $runs == /* && -d $runs ]] || fail 'RUNS must be an existing absolute directory'
command -v robotwin-pro >/dev/null || fail 'Install robotwin-pro in the control environment'
[[ $(git -C "$TREE" rev-parse 'HEAD^{tree}') == e5607fc35615aa9bc5ccc02df0e52445025303e6 ]] ||
    fail 'Expected the 42-patch RoboTwin tree'
[[ $(git -C "$xpl" rev-parse HEAD) == fa431ecd893ee706883e64fe5fe1464ec8cd928d ]] ||
    fail 'Unexpected XPolicyLab revision'
sha256sum --check <<HASHES
8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6  $OPENPI_DATA_HOME/big_vision/paligemma_tokenizer.model
de2f4a0d53f17bab7ee653ef8ceace207a0a963930097023d6186197fcf673cb  $xpl/setup_policy_server.py
a94f6724afa11809c8381152228afb5c8bfb921e32d3951ec722f97e8997caa2  $xpl/policy/Pi_05/deploy.yml
9eb1530d7f492030b5753799fd53db89f5f2ae005e4ef52acddc4648ddf6c405  $harness/evaldet_server.py
HASHES
sha256sum "$CKPT/$step/params/_METADATA" "$CKPT/$step/assets/RoboTwin_lerobot_v30/norm_stats.json"

# Keep outputs outside every input tree. Never append to an existing run.
python3 -I - "$runs" "$TREE" "$CKPT" "$OPENPI_DATA_HOME" "$MP_CUROBO_OVERLAY" <<'PY'
import sys
from pathlib import Path
out, *inputs = [Path(p).resolve() for p in sys.argv[1:]]
if any(out.is_relative_to(p) for p in inputs):
    raise SystemExit("Set RUNS outside the input directories")
PY
run=$(mktemp -d "$runs/$task-$mode-$scope-XXXXXXXX")
echo "RUN=$run"
export EVALDET_CASE_FILE="$run/case.json" EVALDET_NOISE=explicit
export EVALDET_CKPT_LOG="$run/checkpoint.jsonl" EVALDET_INFER_LOG="$run/server-infer.jsonl"
port=18765
if [[ $scope != check ]]; then
    port=$(python3 -I -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
fi
client=(robotwin-pro pro-rollout --root "$TREE" --task "$task" --device nvidia
        --sim-python "$SIM_PYTHON" --xpl "$xpl" --ckpt-name "$CKPT" --checkpoint-kind "${CKPT_KIND:-own}" --step "$step"
        --host 127.0.0.1 --port "$port" --out "$run/rollout" --on-demand)
if [[ $mode != baseline ]]; then client+=(--perturbation "$mode"); fi
if [[ $scope != full ]]; then client+=(--limit 2); fi
"${client[@]}" --dry-run 2>&1 | tee "$run/preflight.log"
if [[ $scope == check ]]; then exit 0; fi

(
    cd -- "$xpl"
    exec env JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_MEM_FRACTION=0.3 \
        XLA_FLAGS='--xla_gpu_deterministic_ops=true --xla_gpu_autotune_level=0' \
        PYTHONPATH="$TREE" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 \
        "$POLICY_PYTHON" -u "$harness/evaldet_server.py" "$xpl/setup_policy_server.py" \
        --config_path "$xpl/policy/Pi_05/deploy.yml" --overrides port="$port" host=127.0.0.1 \
        bench_name=RoboTwin task_name="$task" ckpt_name="$CKPT" env_cfg_type=aloha_agilex \
        seed=0 policy_name=Pi_05 action_type=joint action_dim=14 checkpoint_num="$step" \
        repo_id=RoboTwin_lerobot_v30 train_config_name=pi05_base_aloha_full_sim_arx-x5_seed_0
) > "$run/server.log" 2>&1 &
server=$!
cleanup() {
    kill "$server" 2>/dev/null || true
    wait "$server" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
ready=0
for ((i=0; i<300; i++)); do
    kill -0 "$server" 2>/dev/null || break
    if [[ -s $EVALDET_CKPT_LOG ]] && python3 -I -c \
        'import socket, sys; s=socket.socket(); s.settimeout(1); sys.exit(s.connect_ex(("127.0.0.1", int(sys.argv[1]))))' "$port"
    then
        ready=1
        break
    fi
    sleep 2
done
if [[ $ready != 1 ]]; then
    tail -n 25 "$run/server.log" >&2
    fail "Policy startup failed. See $run/server.log"
fi
"${client[@]}" 2>&1 | tee "$run/client.log"
python3 -I - "$run/rollout" "$task" "$scope" <<'PY'
import json, sys
from pathlib import Path
out, task, scope = sys.argv[1:]
out = Path(out)
receipt = json.loads((out / "verified.json").read_bytes())
rows = [json.loads(line) for line in (out / "a1" / task / "episodes.jsonl").read_text().splitlines()]
expected = {"smoke": 2, "full": 50}[scope]
if receipt["ok"] is not True or receipt["episodes"] != expected or len(rows) != expected:
    raise SystemExit("Incomplete rollout")
print(task, f'{sum(row["success"] for row in rows)}/{expected}', "unstable", sum(row["status"] == "unstable" for row in rows))
PY
