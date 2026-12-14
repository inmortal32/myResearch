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
#   COMFYUI_DIR=/opt/ComfyUI
#   COMFYUI_PYTHON=/opt/venv-comfyui/bin/python
#   SYNTHAX_PYTHON=/opt/venv-synthax/bin/python
#   STOP_TEMPLATE_COMFYUI=1  テンプレート同梱ComfyUI/認証プロキシを止めてから起動
#   BRIDGE_PORT=8765                 RunPod で HTTP 公開するポートはこれだけ
#   EXPERIMENT_DATA_DIR=/workspace/experiment
#   PARTICIPANT_RUNTIME_DIR=...      被験者ごとの作業フォルダ（既定は下記）
#   EXPERIMENT_JOBS_DIR=...          生成候補・解析結果（既定は作業フォルダ内）
#
# 共有ネットワークボリューム対応:
#   8ポッドが同じ /workspace（モデル・実験データ）を共有しても、
#   書き込み先がぶつからないよう、ComfyUI の output / temp / input / user、
#   生成候補・解析結果（jobs）、ログ、Python の __pycache__ は
#   $WORKSPACE/runtime/<PARTICIPANT_ID>/ 配下に被験者ごとに分ける。
#   venv と ComfyUI 本体は各ポッドの /opt に置く（/workspace は import が遅い）。
#   共有するのはモデルと実験データだけになる。
#   生成・解析の計算は各ポッドの GPU で行うので、共有しても待ちは増えない
#   （起動直後のモデル読み込みだけ、8台同時だと少し遅くなることがある）。
#   同じ PARTICIPANT_ID の二重起動はロックフォルダで止める。
#
# RunPod のポッド設定で公開（Expose HTTP Ports）するのは 8765 のみ。
# ComfyUI の 8188 は公開しない（127.0.0.1 bind のままポッド内専用）。
set -euo pipefail

WORKSPACE="${WORKSPACE:-/workspace}"
REPO_DIR="${REPO_DIR:-$WORKSPACE/myResearch}"
COMFYUI_DIR="${COMFYUI_DIR:-/opt/ComfyUI}"
COMFYUI_PYTHON="${COMFYUI_PYTHON:-/opt/venv-comfyui/bin/python}"
SYNTHAX_PYTHON="${SYNTHAX_PYTHON:-/opt/venv-synthax/bin/python}"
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
# 被験者ごとの作業フォルダ。共有ボリュームでもポッド同士で書き込みが
# ぶつからないよう、ここから下はすべて PARTICIPANT_ID で分ける。
RUNTIME_DIR="${PARTICIPANT_RUNTIME_DIR:-$WORKSPACE/runtime/$PARTICIPANT_ID}"
COMFYUI_OUTPUT_DIR="$RUNTIME_DIR/comfyui-output"
COMFYUI_TEMP_DIR="$RUNTIME_DIR/comfyui-temp"
COMFYUI_INPUT_DIR="$RUNTIME_DIR/comfyui-input"
COMFYUI_USER_DIR="$RUNTIME_DIR/comfyui-user"
export EXPERIMENT_JOBS_DIR="${EXPERIMENT_JOBS_DIR:-$RUNTIME_DIR/jobs}"
# 共有リポジトリ／venv の中に __pycache__ を書かせない（8ポッド同時書き込み回避）。
# 置き場所はコンテナディスク（/tmp）にする: /workspace はネットワークFSで、
# 解析プロセスの import（TensorFlow/JAX の大量モジュール）が毎回遅くなるため。
export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-/tmp/myresearch-pycache-$PARTICIPANT_ID}"
LOG_DIR="$RUNTIME_DIR/logs"
COMFYUI_LOG="$LOG_DIR/comfyui-$(date +%Y%m%d-%H%M%S).log"
mkdir -p "$EXPERIMENT_DATA_DIR/$PARTICIPANT_ID" \
  "$COMFYUI_OUTPUT_DIR" "$COMFYUI_TEMP_DIR" "$COMFYUI_INPUT_DIR" \
  "$COMFYUI_USER_DIR" "$EXPERIMENT_JOBS_DIR" "$PYTHONPYCACHEPREFIX" "$LOG_DIR"

# 同じ PARTICIPANT_ID の二重起動防止。mkdir は共有ボリューム上でも
# 「既にあれば失敗する」ので、ロックとして使える。
LOCK_DIR="$WORKSPACE/runtime/.locks/$PARTICIPANT_ID.lock"
mkdir -p "$WORKSPACE/runtime/.locks"
if ! mkdir "$LOCK_DIR" 2>/dev/null; then
  fail "PARTICIPANT_ID=$PARTICIPANT_ID は既に起動中です（ロック: $LOCK_DIR）。
  別のポッドで同じIDを使っていないか確認してください。
  どのポッドでも起動していないと確認できたら、残ったロックを消して再実行:
    rmdir $LOCK_DIR"
fi
LOCK_OWNED=1
{
  echo "participant=$PARTICIPANT_ID"
  echo "pod=${RUNPOD_POD_ID:-unknown}"
  echo "host=$(hostname)"
  echo "started=$(date -Is)"
} >"$LOCK_DIR/info.txt" 2>/dev/null || true
echo "runtime dir: $RUNTIME_DIR"
echo "jobs dir: $EXPERIMENT_JOBS_DIR"

SYNTHAX_VENV_DIR="$(cd "$(dirname "$SYNTHAX_PYTHON")/.." && pwd)"
NVIDIA_LIB_DIRS="$(find "$SYNTHAX_VENV_DIR" -path '*/site-packages/nvidia/*/lib' -type d 2>/dev/null | tr '\n' ':')"
# 解析側（TensorFlow/JAX）用に synthax venv の CUDA ライブラリを足す。
# ただし ComfyUI（torch）には渡さない: 世代の違う cuBLAS/cuDNN を先に
# 読んで生成が落ちるため（2026-12-14 RTX PRO 4000 で発生）。
# ComfyUI 起動サブシェルでは元の値に戻す（下の起動箇所）。
ORIGINAL_LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="${NVIDIA_LIB_DIRS}${LD_LIBRARY_PATH:-}"
# テンプレート同梱 ComfyUI 検出: 18188 本体 + 8188 認証プロキシを
# /start.sh が監視しており、プロキシだけ止めても復活する。
if curl -s -m 3 http://127.0.0.1:8188/system_stats >/dev/null 2>&1; then
  echo "WARNING: 127.0.0.1:8188 が既に応答しています（テンプレート認証プロキシの可能性）。" >&2
  ps aux | grep -E 'auth_proxy|main.py.*18188' | grep -v grep >&2 || true
  if [ "${STOP_TEMPLATE_COMFYUI:-0}" = "1" ]; then
    echo "STOP_TEMPLATE_COMFYUI=1: テンプレート側プロセスを停止します。" >&2
    for pid in $(pgrep -f 'comfyui-auth-proxy/auth_proxy.py' || true); do
      ppid="$(ps -o ppid= -p "$pid" 2>/dev/null | tr -d ' ' || true)"
      if [ -n "${ppid:-}" ] && [ "$ppid" != "1" ]; then kill "$ppid" 2>/dev/null || true; fi
      kill "$pid" 2>/dev/null || true
    done
    pkill -f 'main.py.*--port 18188' 2>/dev/null || true
    sleep 3
  fi
  if curl -s -m 3 http://127.0.0.1:8188/system_stats >/dev/null 2>&1; then
    fail "8188 がまだ使われています。監視役・認証プロキシ・テンプレートComfyUI（18188）を止めるか、STOP_TEMPLATE_COMFYUI=1 を付けて再実行してください。"
  fi
fi
echo "== Start ComfyUI on 127.0.0.1:8188 (pod-internal only) =="
(
  cd "$COMFYUI_DIR"
  # 解析用に足した LD_LIBRARY_PATH を ComfyUI には渡さない（上記コメント参照）
  if [ -n "$ORIGINAL_LD_LIBRARY_PATH" ]; then
    export LD_LIBRARY_PATH="$ORIGINAL_LD_LIBRARY_PATH"
  else
    unset LD_LIBRARY_PATH
  fi
  exec "$COMFYUI_PYTHON" main.py --listen 127.0.0.1 --port 8188 \
    --output-directory "$COMFYUI_OUTPUT_DIR" \
    --temp-directory "$COMFYUI_TEMP_DIR" \
    --input-directory "$COMFYUI_INPUT_DIR" \
    --user-directory "$COMFYUI_USER_DIR"
) >"$COMFYUI_LOG" 2>&1 &
COMFYUI_PID=$!
cleanup() {
  kill "$COMFYUI_PID" 2>/dev/null || true
  if [ "${LOCK_OWNED:-0}" = "1" ]; then
    rm -f "$LOCK_DIR/info.txt" 2>/dev/null || true
    rmdir "$LOCK_DIR" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM
echo "ComfyUI pid=$COMFYUI_PID log=$COMFYUI_LOG"

for i in $(seq 1 150); do
  if curl -sf "http://127.0.0.1:8188/system_stats" >/dev/null 2>&1; then
    echo "ComfyUI ready"
    break
  fi
  kill -0 "$COMFYUI_PID" 2>/dev/null \
    || fail "ComfyUI が終了しました。ログ確認: $COMFYUI_LOG"
  [ "$i" = "150" ] && fail "ComfyUI が300秒以内に起動しませんでした。ログ確認: $COMFYUI_LOG"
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
