# RunPod / GPU 運用ガイド（実験システム v2）

対象: 1ポッド=1被験者、最大8ポッド同時（RTX 4090 24GB 想定、Secure Cloud）。
**実ポッド・実 ComfyUI・実 GPU では未検証。** まず1ポッドで最後まで通し、
生成3候補と解析（400ステップ）の所要時間を実測してから8ポッドに展開すること。

## 構成

```
被験者ブラウザ
  │ HTTPS https://<pod-id>-8765.proxy.runpod.net/?token=<EXPERIMENT_TOKEN>
  ▼
RunPod プロキシ → ブリッジ synths/comfyui_server.py（0.0.0.0:8765、全 /api/* トークン認証）
                     ├─ 静的配信: リポジトリ直下のブラウザ用4ファイル（allowlist）
                     ├─ 生成: ComfyUI http://127.0.0.1:8188（ポッド内のみ、公開しない）
                     │        Stable Audio 3 Medium、候補3つを順番に生成
                     ├─ 解析: synths/synthax_harmonic_fit.py（SynthAX/JAX + CREPE/TensorFlow）
                     │        --synthax-steps 400 --fixed-pitch --no-reverb 固定
                     └─ 保存: POST /api/save-all → $EXPERIMENT_DATA_DIR/<PARTICIPANT_ID>/
                              image-A_<日時>_<job>.zip / image-B_...（上書きなし、sha256返却）
```

- 生成と解析はブリッジが直列化する（同時実行は1ジョブのみ）。同一GPUを
  ComfyUI（PyTorch）と解析（JAX/TensorFlow）が順番に使う。
- VRAM目安: 生成 約5〜6.5GB。解析側は `XLA_PYTHON_CLIENT_PREALLOCATE=false`、
  `XLA_PYTHON_CLIENT_MEM_FRACTION=0.35`、`TF_FORCE_GPU_ALLOW_GROWTH=true` で
  先取りを抑える（起動スクリプトとブリッジの解析サブプロセス両方で設定）。
  ComfyUI プロセスは常駐してキャッシュ分を保持するが、24GB に対して余裕がある想定。
  もし OOM したら ComfyUI の `--lowvram` 等を検討する（生成条件・速度への影響は未検証）。
- `synths/comfyui_bridge.py` の `COMFYUI_URL = http://127.0.0.1:8188` は変更しない。
  `synths/synthax_harmonic_fit.py` に Windows パスやデバイス固定は無く、
  JAX/TensorFlow が自動で GPU を使うため、GPU用パッチ版コピーは作っていない。

## ファイル

| ファイル | 用途 |
|---|---|
| `requirements-gpu.txt` | 解析用依存（Windows版と同じピン + `jax[cuda12]` / `tensorflow[and-cuda]`） |
| `setup_pod.sh` | GPU確認、解析venv、ComfyUI、LF_SaveAudio、モデル照合（冪等寄り） |
| `start_experiment.sh` | ComfyUI（127.0.0.1:8188）→ ヘルスチェック → ブリッジ起動、被験者URL表示 |

## 1ポッドでの手順（まずこれで検証）

1. RunPod Secure Cloud で RTX 4090 ポッドを作成。**Expose HTTP Ports は `8765` のみ**
   （8188 を公開しない）。ボリュームは `/workspace` にマウントされる構成にする。
2. リポジトリを `/workspace/myResearch` に配置（git clone またはアップロード）。
   ローカルで使っている **API形式ワークフローJSON** もポッドに置く
   （例 `/workspace/workflow-api.json`）。モデルファイル名・ノード構成は
   ワークフローが正であり、ここでは推測しない。
3. モデル（Stable Audio 3 Medium 本体、テキストエンコーダ、必要なら VAE 等）を
   ローカル ComfyUI の `models/` と**同じサブフォルダ・同じファイル名**で配置する。
   入手元URLが確実な場合のみ `STABLE_AUDIO_MODEL_URL` / `TEXT_ENCODER_URL` で
   ダウンロードできる（配置先ファイル名は `STABLE_AUDIO_MODEL_FILE` /
   `TEXT_ENCODER_FILE` でワークフローの参照名に合わせる）。
   LF_SaveAudio ノードはローカルの `custom_nodes` から同じ版をコピーするのが確実。
4. セットアップ:
   ```bash
   cd /workspace/myResearch   # synths/ にスクリプト一式を置いた構成
   WORKFLOW_JSON=/workspace/workflow-api.json bash synths/setup_pod.sh
   ```
   `nvidia-smi`、`jax.devices()` が GPU を示すこと、TensorFlow の GPU 認識、
   torch の CUDA 認識、参照モデルの MISSING が無いことを確認する。
5. 起動（トークンはポッドごとに違う長い文字列。例: `python3 -c "import secrets; print(secrets.token_urlsafe(32))"`）:
   ```bash
   PARTICIPANT_ID=P001 \
   EXPERIMENT_TOKEN='<このポッド専用の長い文字列>' \
   WORKFLOW_JSON=/workspace/workflow-api.json \
   bash synths/start_experiment.sh
   ```
6. 表示された `https://<pod-id>-8765.proxy.runpod.net/?token=...` を開き、
   生成3候補 → 選択 → 解析 → 編集 → 「すべて保存」まで通す。
   生成・解析の所要時間、VRAM（`nvidia-smi`）、保存zipの中身を記録する。
7. 保存確認: `GET /api/save-status`（ヘッダ `X-Experiment-Token`）で件数・サイズを見る。

## 8ポッドへの展開

- ポッドごとに変えるのは `PARTICIPANT_ID`（P001〜P008）と `EXPERIMENT_TOKEN` のみ。
  トークンは全ポッド共通にしない（1つ漏れても他ポッドに入れないため）。
- Secure Cloud で同一データセンターに8台確保できるかは事前に確認する。
  確保できない場合は複数DCに分かれてもよい（下記ストレージのケースC）。
  システム側はポッド間共有を前提にしていない。
- 各ポッドで setup → start し、被験者URLを1人ずつ渡す。
- コストは起動前に RunPod の現在の料金で再確認すること
  （以前の見積り: 8ポッド約2時間で Secure Cloud 約 $11.0〜14.2、ストレージ別。
  料金・在庫は変わるため鵜呑みにしない）。実験後は速やかに停止/削除する。

## ストレージと回収（どの構成でも動く）

保存先は各ポッドの `$EXPERIMENT_DATA_DIR/<PARTICIPANT_ID>/`（既定
`/workspace/experiment/P001/` 等）。生成候補・解析結果は既定で
`<repo>/synthax_output/comfyui_jobs/<job_id>/`（`EXPERIMENT_JOBS_DIR` で変更可）。
**リポジトリとデータは `/workspace`（ボリューム）配下に置くこと。**
コンテナディスクだけに置くとポッド削除で消える。

| ケース | 構成 | 回収方法 |
|---|---|---|
| A. 共有ネットワークボリューム | 全ポッドが同一DCで同じ Network Volume を `/workspace` にマウント | 実験後、ボリュームを1台の回収用ポッド（またはローカル同期用ポッド）に付けて `/workspace/experiment/` をまとめてダウンロード。ポッドを消してもボリュームは残る |
| B. ポッドごとのボリュームディスク | 各ポッドに個別 Volume Disk | **ポッドを terminate する前に**各ポッドから SSH/scp で回収する。Volume Disk はポッド削除で消える |
| C. 複数DC・共有なし | DCが分かれ共有ボリュームが使えない | Bと同じくポッドごとに回収。`PARTICIPANT_ID` でフォルダが分かれているので混ざらない |

回収例（SSH が使える場合。接続情報は RunPod 画面の表示に従う）:

```bash
scp -r <ssh接続先>:/workspace/experiment/P001 ./experiment/
# 件数と整合性を確認
ls -l experiment/P001 && unzip -t experiment/P001/*.zip
```

ブリッジには zip のダウンロード用エンドポイントは無い（`/api/save-status` は
一覧のみ）。回収は SSH/scp かボリューム経由で行う。

## 終了チェックリスト（ポッドを消す前に必ず）

- [ ] 各被験者フォルダに image-A / image-B の zip が揃っている
      （`/api/save-status` の件数と、回収先の実ファイルの両方で確認）
- [ ] 回収した zip が `unzip -t` を通る／中身（settings.json、生成音、解析JSON、調整音）が揃う
- [ ] 生成候補・解析ログも必要なら `synthax_output/comfyui_jobs/` を回収した
- [ ] 上記を確認してからポッドを terminate する（B/Cケースは消すと戻らない）
- [ ] ネットワークボリューム（Aケース）も不要になったら削除して課金を止める

## 環境変数一覧

| 変数 | 既定 | 意味 |
|---|---|---|
| `PARTICIPANT_ID` | （必須） | P001〜P008。ポッドごとに固定 |
| `EXPERIMENT_TOKEN` | （実験では必須） | 全 `/api/*` の認証トークン。旧 `SAVE_TOKEN` も可 |
| `BRIDGE_HOST` | `0.0.0.0` | ブリッジ bind。ローカル限定は `127.0.0.1` |
| `BRIDGE_PORT` | `8765` | ブリッジのポート（RunPod で公開するのはこれのみ） |
| `BRIDGE_ALLOWED_HOSTS` | （なし） | 追加で許可する Host（カンマ区切り、独自ドメイン用） |
| `EXPERIMENT_DATA_DIR` | `/workspace/experiment` | 保存zipの親フォルダ |
| `EXPERIMENT_JOBS_DIR` | `<repo>/synthax_output/comfyui_jobs` | 生成候補・解析結果の置き場所 |
| `COMFYUI_AUDIO_WORKFLOW` | Windows ローカルパス | audio-to-audio ワークフロー（無ければ audio モード無効） |
| `XLA_PYTHON_CLIENT_PREALLOCATE` | `false` | JAX の VRAM 先取り無効 |
| `XLA_PYTHON_CLIENT_MEM_FRACTION` | `0.35` | JAX の VRAM 使用上限割合 |
| `TF_FORCE_GPU_ALLOW_GROWTH` | `true` | TensorFlow の VRAM 逐次確保 |

## 未検証項目（実ポッドで確認すること）

- `requirements-gpu.txt` の解決可否（特に `tensorflow[and-cuda]` と
  `jax[cuda12]` の CUDA ライブラリ競合、CREPE 0.0.16 と Python バージョン）
- ComfyUI の新規インストール経路（テンプレート同梱 ComfyUI を使う場合は
  `COMFYUI_PYTHON` 指定でそちらを優先。torch が CUDA 版か要確認）
- Stable Audio 3 Medium / テキストエンコーダの正確なファイル名・配置・入手元
  （ワークフローJSONとローカル環境が正。URLは推測で入れていない）
- LF_SaveAudio ノードの入手元（ローカルからコピーが確実）
- 生成3候補・解析400ステップの所要時間と VRAM 実測値
- RunPod プロキシ経由の実ブラウザ動作（AudioWorklet、音声再生、Range 取得）
- 8ポッド同時確保の可否と現在の料金
