#!/usr/bin/env bash
# RunPod ポッド（RTX 4090 想定）の実験環境セットアップ。
#
# 冪等寄り: 既にある venv / ComfyUI / モデルは再利用し、不足分だけ入れる。
# 実ポッドでは未検証。まず1ポッドで通してから8ポッドに展開すること。
#
# 主な環境変数（すべて任意）:
#   WORKSPACE=/workspace            永続ボリュームのマウント先
#   REPO_DIR=$WORKSPACE/myResearch  このリポジトリの配置先
#   COMFYUI_DIR=$WORKSPACE/ComfyUI  ComfyUI の配置先
#   COMFYUI_PYTHON=...              既存 ComfyUI の python（テンプレート同梱時）
#   WORKFLOW_JSON=...               API形式ワークフローJSON（モデル名の確認に使う）
#   STABLE_AUDIO_MODEL_URL=...      モデルをURLから入れる場合（配置先は下記）
#   TEXT_ENCODER_URL=...            テキストエンコーダをURLから入れる場合
#   LF_NODES_REPO_URL=...           LF_SaveAudio ノードの git URL（分かる場合）
#   SKIP_GPU_CHECK=1                GPU 無し環境でスクリプトだけ試す場合
set -euo pipefail

WORKSPACE="${WORKSPACE:-/workspace}"
REPO_DIR="${REPO_DIR:-$WORKSPACE/myResearch}"
COMFYUI_DIR="${COMFYUI_DIR:-$WORKSPACE/ComfyUI}"
SYNTHAX_VENV="${SYNTHAX_VENV:-$WORKSPACE/venv-synthax}"
COMFYUI_VENV="${COMFYUI_VENV:-$WORKSPACE/venv-comfyui}"
EXPERIMENT_DATA_DIR="${EXPERIMENT_DATA_DIR:-/workspace/experiment}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 生成（ComfyUI/PyTorch）と解析（JAX/TensorFlow）が同一GPUを順番に使うため、
# VRAM の先取りを抑える。ブリッジ側でも解析サブプロセスに同じ既定を入れる。
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.35}"
export TF_FORCE_GPU_ALLOW_GROWTH="${TF_FORCE_GPU_ALLOW_GROWTH:-true}"

echo "== GPU check =="
if [ "${SKIP_GPU_CHECK:-0}" = "1" ]; then
  echo "SKIP_GPU_CHECK=1: nvidia-smi を省略（実ポッドでは省略しないこと）"
elif command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
else
  echo "ERROR: nvidia-smi がありません。GPU付きポッドか確認してください。" >&2
  exit 1
fi

echo "== Python (SynthAX/CREPE analysis venv) =="
# TensorFlow / CREPE の対応を考え 3.11 を優先する（無ければ 3.12 → python3）
PY_BIN=""
for cand in python3.11 python3.12 python3; do
  if command -v "$cand" >/dev/null 2>&1; then PY_BIN="$cand"; break; fi
done
[ -n "$PY_BIN" ] || { echo "ERROR: python3 がありません" >&2; exit 1; }
echo "python: $PY_BIN ($($PY_BIN --version 2>&1))"
if [ ! -x "$SYNTHAX_VENV/bin/python" ]; then
  "$PY_BIN" -m venv "$SYNTHAX_VENV"
fi
"$SYNTHAX_VENV/bin/python" -m pip install --upgrade pip setuptools wheel
"$SYNTHAX_VENV/bin/python" -m pip install -r "$SCRIPT_DIR/requirements-gpu.txt"

echo "== Verify JAX / TensorFlow see the GPU =="
"$SYNTHAX_VENV/bin/python" - <<'PY'
import jax
devices = jax.devices()
print("jax.devices():", devices)
if not any(d.platform == "gpu" for d in devices):
    raise SystemExit("ERROR: JAX が GPU を認識していません（jax[cuda12] / ドライバを確認）")
try:
    import tensorflow as tf
    gpus = tf.config.list_physical_devices("GPU")
    print("tensorflow GPUs:", gpus)
    if not gpus:
        print("WARNING: TensorFlow が GPU を認識していません。CREPE は CPU 実行になります"
              "（2秒音声なので致命的ではないが、解析時間を実測すること）")
except Exception as exc:  # noqa: BLE001 - セットアップ時の診断表示
    print(f"WARNING: TensorFlow の確認に失敗: {exc}")
import crepe, synthax  # noqa: F401
print("crepe / synthax import OK")
PY

echo "== ComfyUI =="
if [ ! -d "$COMFYUI_DIR" ]; then
  git clone --depth 1 https://github.com/comfyanonymous/ComfyUI "$COMFYUI_DIR"
fi
if [ -n "${COMFYUI_PYTHON:-}" ]; then
  echo "既存 ComfyUI python を使用: $COMFYUI_PYTHON"
elif [ -x "$COMFYUI_VENV/bin/python" ]; then
  COMFYUI_PYTHON="$COMFYUI_VENV/bin/python"
  echo "既存 ComfyUI venv を使用: $COMFYUI_PYTHON"
else
  # ComfyUI 用は解析用と venv を分ける（torch と TF/JAX の依存衝突回避）
  "$PY_BIN" -m venv "$COMFYUI_VENV"
  "$COMFYUI_VENV/bin/python" -m pip install --upgrade pip
  # torch の CUDA 版が入ることを確認すること（CPU版だと生成が極端に遅い）
  "$COMFYUI_VENV/bin/python" -m pip install -r "$COMFYUI_DIR/requirements.txt"
  COMFYUI_PYTHON="$COMFYUI_VENV/bin/python"
fi
"$COMFYUI_PYTHON" - <<'PY'
try:
    import torch
    print("torch:", torch.__version__, "cuda available:", torch.cuda.is_available(),
          torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
    if not torch.cuda.is_available():
        print("WARNING: PyTorch が CUDA を認識していません。生成が CPU 実行になります")
except Exception as exc:  # noqa: BLE001
    print(f"WARNING: torch の確認に失敗: {exc}")
PY

echo "== Custom nodes (LF_SaveAudio) =="
# ブリッジは LF_SaveAudio ノードの存在を起動時に確認する。
# 確実なのはローカル環境の ComfyUI/custom_nodes から同じものをコピーすること。
if ls "$COMFYUI_DIR/custom_nodes" 2>/dev/null | grep -qi "lf"; then
  echo "LF 系ノードらしきフォルダあり: $(ls "$COMFYUI_DIR/custom_nodes" | grep -i lf)"
elif [ -n "${LF_NODES_REPO_URL:-}" ]; then
  git clone --depth 1 "$LF_NODES_REPO_URL" "$COMFYUI_DIR/custom_nodes/LF-Nodes"
  if [ -f "$COMFYUI_DIR/custom_nodes/LF-Nodes/requirements.txt" ]; then
    "$COMFYUI_PYTHON" -m pip install -r "$COMFYUI_DIR/custom_nodes/LF-Nodes/requirements.txt"
  fi
else
  echo "WARNING: LF_SaveAudio ノードが見つかりません。次のどちらかで入れてください:"
  echo "  1) ローカルの ComfyUI/custom_nodes から該当フォルダをコピー（推奨・同一版）"
  echo "  2) LF_NODES_REPO_URL=<git URL> を付けて再実行"
fi

echo "== Models (Stable Audio 3 Medium + text encoder) =="
# ワークフローJSONが参照するモデルファイル名を列挙し、実在を確認する。
# ファイル名・配置サブフォルダ（diffusion_models / checkpoints / text_encoders /
# vae 等）はローカル環境と完全に一致させること。URLは推測で入れない。
mkdir -p "$COMFYUI_DIR/models/diffusion_models" "$COMFYUI_DIR/models/text_encoders" \
         "$COMFYUI_DIR/models/checkpoints" "$COMFYUI_DIR/models/vae"
download_if_set() {  # $1=URL $2=配置先ファイル
  if [ -n "$1" ] && [ ! -f "$2" ]; then
    echo "download: $2"
    curl -fL "$1" -o "$2.part" && mv "$2.part" "$2"
  fi
}
# 配置先ファイル名はワークフローの参照名に合わせること（下はプレースホルダ）
download_if_set "${STABLE_AUDIO_MODEL_URL:-}" \
  "$COMFYUI_DIR/models/diffusion_models/${STABLE_AUDIO_MODEL_FILE:-stable-audio-3-medium.safetensors}"
download_if_set "${TEXT_ENCODER_URL:-}" \
  "$COMFYUI_DIR/models/text_encoders/${TEXT_ENCODER_FILE:-text-encoder.safetensors}"
if [ -n "${WORKFLOW_JSON:-}" ] && [ -f "${WORKFLOW_JSON:-}" ]; then
  echo "ワークフローが参照するモデルファイル:"
  grep -oE '"[^"]+\.(safetensors|ckpt|pt|pth|bin)"' "$WORKFLOW_JSON" | sort -u || true
  echo "ワークフローが使うノード種別（カスタムノード不足の確認用）:"
  grep -oE '"class_type": *"[^"]+"' "$WORKFLOW_JSON" | sort -u || true
  missing=0
  for f in $(grep -oE '[^"/]+\.(safetensors|ckpt|pt|pth|bin)' "$WORKFLOW_JSON" | sort -u); do
    if ! find "$COMFYUI_DIR/models" -name "$f" | grep -q .; then
      echo "  MISSING: $f （ComfyUI/models 配下に配置してください）"
      missing=1
    fi
  done
  [ "$missing" = "0" ] && echo "  参照モデルはすべて存在します"
else
  echo "WARNING: WORKFLOW_JSON 未指定。モデル名の照合を省略しました。"
  echo "  ローカルで使っている API形式ワークフローJSONをポッドに置き、"
  echo "  WORKFLOW_JSON=<path> を付けて再実行してください。"
fi

echo "== Experiment data dir =="
mkdir -p "$EXPERIMENT_DATA_DIR"
echo "EXPERIMENT_DATA_DIR=$EXPERIMENT_DATA_DIR"
echo "REPO_DIR=$REPO_DIR （リポジトリが無ければ git clone / アップロードすること）"
[ -f "$REPO_DIR/synths/comfyui_server.py" ] || \
  echo "WARNING: $REPO_DIR/synths/comfyui_server.py がありません"

cat <<EOF

セットアップ完了（未検証項目は README-gpu.md 参照）。次は:
  PARTICIPANT_ID=P001 \\
  EXPERIMENT_TOKEN='<ポッドごとに違う長い文字列>' \\
  WORKFLOW_JSON=<API形式ワークフローJSONのパス> \\
  COMFYUI_PYTHON=$COMFYUI_PYTHON \\
  SYNTHAX_PYTHON=$SYNTHAX_VENV/bin/python \\
  bash start_experiment.sh
EOF
