#!/usr/bin/env bash
# 実験用に ComfyUI（ポッド内 localhost のみ）とブリッジを起動する。
#
# 必須環境変数:
#   PARTICIPANT_ID=P001..P008        ポッドごとに固定（被験者は入力しない）
#   EXPERIMENT_TOKEN=<長い文字列>     ポッドごとに違う値（旧 SAVE_TOKEN も可）
#   WORKFLOW_JSON=<path>             API形式 text-to-audio ワークフローJSON
# 任意:
#   AUDIO_WORKFLOW_JSON=<path>       audio-to-audio 用（実験では通常不要）
#   REPO_DIR=/workspace/myResearch
#   COMFYUI_DIR=/workspace/ComfyUI
#   COMFYUI_PYTHON=/workspace/venv-comfyui/bin/python
#   SYNTHAX_PYTHON=/workspace/venv-synthax/bin/python
#   BRIDGE_PORT=8765                 RunPod で HTTP 公開するポートはこれだけ
#   EXPERIMENT_DATA_DIR=/workspace/experiment
#
# RunPod のポッド設定で公開（Expose HTTP Ports）するのは 8765 のみ。
# ComfyUI の 8188 は公開しない（127.0.0.1 bind のままポッド内専用）。
set -euo pipefail

WORKSPACE="${WORKSPACE:-/workspace}"
REPO_DIR="${REPO_DIR:-$WORKSPACE/myResearch}"
COMFYUI_DIR="${COMFYUI_DIR:-$WORKSPACE/ComfyUI}"
COMFYUI_PYTHON="${COMFYUI_PYTHON:-$WORKSPACE/venv-comfyui/bin/python}"
SYNTHAX_PYTHON="${SYNTHAX_PYTHON:-$WORKSPACE/venv-synthax/bin/python}"
export BRIDGE_HOST="${BRIDGE_HOST:-0.0.0.0}"
export BRIDGE_PORT="${BRIDGE_PORT:-8765}"
export EXPERIMENT_DATA_DIR="${EXPERIMENT_DATA_DIR:-/workspace/experiment}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.35}"
export TF_FORCE_GPU_ALLOW_GROWTH="${TF_FORCE_GPU_ALLOW_GROWTH:-true}"

fail() { echo "ERROR: $*" >&2; exit 1; }

[ -n "${PARTICIPANT_ID:-}" ] || fail "PARTICIPANT_ID が未設定です（例 P001）"
echo "$PARTICIPANT_ID" | grep -Eq '^P[0-9]{3}$' \
  || fail "PARTICIPANT_ID は P001 形式にしてください: $PARTICIPANT_ID"
export PARTICIPANT_ID
if [ -z "${EXPERIMENT_TOKEN:-}" ] && [ -z "${SAVE_TOKEN:-}" ]; then
  [ "${ALLOW_NO_TOKEN:-0}" = "1" ] \
    || fail "EXPERIMENT_TOKEN が未設定です。実験では必ずポッドごとに違う長いトークンを設定してください（開発時のみ ALLOW_NO_TOKEN=1）"
  echo "WARNING: トークン無し開発モード（loopback のみ API 許可）。実験では使わないこと" >&2
fi
[ -n "${WORKFLOW_JSON:-}" ] || fail "WORKFLOW_JSON が未設定です（API形式ワークフローJSONのパス）"
[ -f "$WORKFLOW_JSON" ] || fail "ワークフローJSONがありません: $WORKFLOW_JSON"
[ -f "$REPO_DIR/synths/comfyui_server.py" ] || fail "ブリッジがありません: $REPO_DIR/synths/comfyui_server.py"
[ -x "$COMFYUI_PYTHON" ] || fail "ComfyUI python がありません: $COMFYUI_PYTHON（setup_pod.sh を先に実行）"
[ -x "$SYNTHAX_PYTHON" ] || fail "解析 python がありません: $SYNTHAX_PYTHON（setup_pod.sh を先に実行）"
mkdir -p "$EXPERIMENT_DATA_DIR/$PARTICIPANT_ID" "$WORKSPACE/logs"

echo "== Start ComfyUI on 127.0.0.1:8188 (pod-internal only) =="
(
  cd "$COMFYUI_DIR"
  exec "$COMFYUI_PYTHON" main.py --listen 127.0.0.1 --port 8188
) >"$WORKSPACE/logs/comfyui-$PARTICIPANT_ID.log" 2>&1 &
COMFYUI_PID=$!
trap 'kill "$COMFYUI_PID" 2>/dev/null || true' EXIT INT TERM
echo "ComfyUI pid=$COMFYUI_PID log=$WORKSPACE/logs/comfyui-$PARTICIPANT_ID.log"

for i in $(seq 1 150); do
  if curl -sf "http://127.0.0.1:8188/system_stats" >/dev/null 2>&1; then
    echo "ComfyUI ready"
    break
  fi
  kill -0 "$COMFYUI_PID" 2>/dev/null \
    || fail "ComfyUI が終了しました。ログ確認: $WORKSPACE/logs/comfyui-$PARTICIPANT_ID.log"
  [ "$i" = "150" ] && fail "ComfyUI が300秒以内に起動しませんでした。ログ確認: $WORKSPACE/logs/comfyui-$PARTICIPANT_ID.log"
  sleep 2
done
if curl -sf "http://127.0.0.1:8188/object_info/LF_SaveAudio" | grep -q LF_SaveAudio; then
  echo "LF_SaveAudio node OK"
else
  fail "LF_SaveAudio ノードが ComfyUI にありません（setup_pod.sh の案内参照）"
fi

POD_ID="${RUNPOD_POD_ID:-<pod-id>}"
echo
echo "== Participant URL（この被験者にだけ渡す） =="
echo "https://${POD_ID}-${BRIDGE_PORT}.proxy.runpod.net/?token=<EXPERIMENT_TOKEN>"
echo "  - <pod-id> は RunPod 画面の Pod ID、<EXPERIMENT_TOKEN> はこのポッドの値に置換"
echo "  - RunPod 設定で公開するのは HTTP ${BRIDGE_PORT} のみ（8188 は公開しない）"
echo "  - participant=$PARTICIPANT_ID data_dir=$EXPERIMENT_DATA_DIR/$PARTICIPANT_ID"
echo

echo "== Start bridge on ${BRIDGE_HOST}:${BRIDGE_PORT} =="
cd "$REPO_DIR"
ARGS=(--workflow "$WORKFLOW_JSON" --python "$SYNTHAX_PYTHON" --port "$BRIDGE_PORT")
if [ -n "${AUDIO_WORKFLOW_JSON:-}" ]; then
  ARGS+=(--audio-workflow "$AUDIO_WORKFLOW_JSON")
fi
# ブリッジはフォアグラウンド。Ctrl-C で止めると trap が ComfyUI も止める。
"$SYNTHAX_PYTHON" synths/comfyui_server.py "${ARGS[@]}"
