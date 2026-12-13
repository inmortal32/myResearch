"""Serve the wavetable synth and run ComfyUI-to-SynthAX jobs.

Local development and RunPod experiment deployment share this bridge:
it binds BRIDGE_HOST (default 0.0.0.0, for the RunPod HTTPS proxy;
set BRIDGE_HOST=127.0.0.1 for local-only use), requires the
EXPERIMENT_TOKEN (legacy SAVE_TOKEN) header on every /api/* endpoint
when a token is configured, and talks to ComfyUI only on
127.0.0.1:8188 inside the same machine/pod.  See CHANGES-bridge.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from datetime import datetime, timezone
from urllib.error import URLError
from urllib.parse import parse_qs, urlsplit

from comfyui_bridge import (
    AUDIO_INPUT_NODE, generate_audio, get_json, load_workflow, set_audio_seed,
    upload_input_audio,
)

ROOT = Path(__file__).resolve().parent.parent
# 既定のジョブ保存先。実際の参照は jobs_dir()（EXPERIMENT_JOBS_DIR で上書き可）
JOBS_DIR = ROOT / "synthax_output" / "comfyui_jobs"
# 実験データの保存先（RunPod では /workspace 配下に置くこと）
MAX_SAVE_BYTES = 64 * 1024 * 1024  # 「すべて保存」zip の上限（64MB）
PARTICIPANT_ID_RE = re.compile(r"^P\d{3}$")
IMAGE_LABEL_RE = re.compile(r"^[AB]$")
JOB_ID_RE = re.compile(r"^[0-9a-f]{32}$")


def experiment_data_dir() -> Path:
    return Path(os.environ.get("EXPERIMENT_DATA_DIR", "/workspace/experiment"))


def participant_id() -> str | None:
    """被験者IDはポッドごとに環境変数で固定する（被験者には入力させない）。"""
    value = os.environ.get("PARTICIPANT_ID", "")
    return value if PARTICIPANT_ID_RE.fullmatch(value) else None


# 実験で固定するベースプロンプト。UI 側でも同じ文を付けるが、
# サーバー側でも「含まれていなければ末尾に付ける」ことで二重適用せずに保証する。
FIXED_BASE_PROMPT = (
    "A single sustained note. A long continuous tone with a stable pitch. "
    "Solo instrument, isolated sound, consistent timbre throughout the recording. "
    "No musical accompaniment. Clean and clear sound."
)
# ローカル開発用デフォルト（Windows）。ポッドでは --audio-workflow か
# COMFYUI_AUDIO_WORKFLOW で上書きし、無ければ audio モードは無効になる。
DEFAULT_AUDIO_WORKFLOW = Path(
    os.environ.get(
        "COMFYUI_AUDIO_WORKFLOW",
        r"C:\Users\sogad\ComfyUI_windows_portable_intel\ComfyUI_windows_portable\Audio2Audio_StableAudio3.json",
    )
)
DEFAULT_INPUT_AUDIO = ROOT / "LoadAudio" / "Poly_Grid_Saw.wav"
STATIC_FILES = {
    "/": ("synthax_wavetable_synth.html", "text/html; charset=utf-8"),
    "/synthax_wavetable_synth.html": ("synthax_wavetable_synth.html", "text/html; charset=utf-8"),
    "/synthax_wavetable_synth.js": ("synthax_wavetable_synth.js", "text/javascript; charset=utf-8"),
    "/synthax_wavetable_processor.js": ("synthax_wavetable_processor.js", "text/javascript; charset=utf-8"),
    "/synthax_browser_synth.css": ("synthax_browser_synth.css", "text/css; charset=utf-8"),
}
def experiment_token() -> str:
    """実験用トークン。EXPERIMENT_TOKEN を優先し、旧 SAVE_TOKEN も受け付ける。"""
    return os.environ.get("EXPERIMENT_TOKEN", "") or os.environ.get("SAVE_TOKEN", "")


def jobs_dir() -> Path:
    """生成候補・解析結果の置き場所（ポッド間で共有される前提はない）。"""
    override = os.environ.get("EXPERIMENT_JOBS_DIR", "")
    return Path(override) if override else ROOT / "synthax_output" / "comfyui_jobs"


def ensure_base_prompt(prompt: str) -> str:
    """固定ベースプロンプトを保証する（既に含まれていれば二重に付けない）。

    UI は「被験者のプロンプト + 空行 + ベースプロンプト」を1文字列で送るため、
    サーバーは含有チェックで冪等にできる。UI を経由しない直接 API 呼び出しでも
    実験条件（単音・持続音）が保たれる。
    """
    if FIXED_BASE_PROMPT in prompt:
        return prompt
    return prompt.rstrip() + "\n\n" + FIXED_BASE_PROMPT


def analysis_command(python: Path, job_dir: Path, candidate: int, analysis_dir: Path) -> list[str]:
    """SynthAX 解析コマンド。実験ではリバーブ解析は常に無効（--no-reverb 固定）。"""
    return [
        str(python),
        str(ROOT / "synths" / "synthax_harmonic_fit.py"),
        str(job_dir / f"candidate-{candidate}.wav"),
        "--output-dir",
        str(analysis_dir),
        "--duration",
        "2",
        "--synthax-steps",
        "400",
        "--fixed-pitch",
        "--no-reverb",
    ]


_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
_RUNPOD_PROXY_HOST_RE = re.compile(r"^[a-z0-9][a-z0-9-]*\.proxy\.runpod\.net$")


def _host_name(host_header: str | None) -> str:
    """Host ヘッダからホスト名だけを取り出す（ポート・角括弧を除く）。"""
    if not host_header:
        return ""
    host = host_header.strip().lower()
    if host.startswith("["):  # [::1]:8765
        return host[1:].split("]", 1)[0]
    return host.rsplit(":", 1)[0] if host.count(":") == 1 else host


def is_loopback_host(host_header: str | None) -> bool:
    return _host_name(host_header) in _LOOPBACK_HOSTS


def is_allowed_host(host_header: str | None) -> bool:
    """許可する Host は loopback / RunPod プロキシ / 環境変数で明示したものだけ。"""
    name = _host_name(host_header)
    if not name:
        return False
    if name in _LOOPBACK_HOSTS or _RUNPOD_PROXY_HOST_RE.fullmatch(name):
        return True
    extra = os.environ.get("BRIDGE_ALLOWED_HOSTS", "")
    return name in {item.strip().lower() for item in extra.split(",") if item.strip()}


JOB_AUDIO_FILES = {
    "candidate-1": Path("candidate-1.wav"),
    "candidate-2": Path("candidate-2.wav"),
    "candidate-3": Path("candidate-3.wav"),
}


def analysis_progress(log_path: Path) -> float:
    """Estimate analysis progress (0-1) from the analysis log."""
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return 0.0
    steps = re.findall(r"SynthAX step (\d+)/(\d+)", text)
    if steps:
        done, total = map(int, steps[-1])
        return min(0.95, 0.15 + 0.8 * done / max(total, 1))
    return 0.15 if "Pitch frames" in text else 0.05


class BridgeServer(ThreadingHTTPServer):
    def __init__(
        self, port: int, workflow: Path | None, python: Path,
        audio_workflow: Path | None = DEFAULT_AUDIO_WORKFLOW,
        input_audio: Path = DEFAULT_INPUT_AUDIO,
        host: str | None = None,
    ):
        # 既定は 0.0.0.0（RunPod プロキシ経由で受けるため）。
        # ローカルだけで使う場合は BRIDGE_HOST=127.0.0.1 にすること。
        bind_host = host or os.environ.get("BRIDGE_HOST", "") or "0.0.0.0"
        super().__init__((bind_host, port), BridgeHandler)
        self.bind_host = bind_host
        if not experiment_token():
            print(
                "WARNING: EXPERIMENT_TOKEN (or SAVE_TOKEN) is not set. "
                "/api/* is restricted to loopback requests for local development only; "
                "set a long per-pod token before any RunPod experiment use.",
                file=sys.stderr, flush=True,
            )
        self.workflow = workflow
        self.python = python
        self.audio_workflow = audio_workflow
        self.input_audio = input_audio
        self.jobs: dict[str, dict] = {}
        self.jobs_lock = threading.Lock()
        self.active_job: str | None = None

    def run_job(self, job_id: str, prompt: str, mode: str = "text") -> None:
        job_dir = jobs_dir() / job_id
        prompt = ensure_base_prompt(prompt)
        outcome = {"status": "error", "error": "Unexpected generation error; see server logs."}
        try:
            job_dir.mkdir(parents=True, exist_ok=False)
            if mode == "audio":
                workflow = load_workflow(self.audio_workflow, mode="audio")
                set_audio_seed(workflow, 0, mode="audio")
                workflow[AUDIO_INPUT_NODE]["inputs"]["audio"] = upload_input_audio(self.input_audio)
            else:
                if self.workflow is None:
                    raise ValueError("Text-to-audio workflow is not configured.")
                workflow = load_workflow(self.workflow)
            seeds: set[int] = set()
            for candidate in range(1, 4):
                seed = secrets.randbits(53)
                while seed in seeds:
                    seed = secrets.randbits(53)
                seeds.add(seed)
                if mode == "audio":
                    set_audio_seed(workflow, seed, mode="audio")
                    generate_audio(workflow, prompt, job_dir / f"candidate-{candidate}.wav", mode="audio")
                else:
                    set_audio_seed(workflow, seed)
                    generate_audio(workflow, prompt, job_dir / f"candidate-{candidate}.wav")
                with self.jobs_lock:
                    self.jobs[job_id]["available"] = candidate
            outcome = {"status": "ready"}
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            outcome = {"status": "error", "error": str(error)}
        finally:
            with self.jobs_lock:
                self.jobs[job_id].update(outcome)
                self.active_job = None

    def analyze_job(self, job_id: str, candidate: int, analysis_id: str, reverb: bool = False) -> None:
        # 実験条件: リバーブ解析は使わない。payload の reverb 指定は無視する。
        del reverb
        job_dir = jobs_dir() / job_id
        analysis_dir = job_dir / "analysis" / analysis_id
        outcome = {"status": "ready", "error": "Unexpected analysis error; see server logs."}
        try:
            analysis_dir.mkdir(parents=True, exist_ok=False)
            command = analysis_command(self.python, job_dir, candidate, analysis_dir)
            log_path = analysis_dir / "analysis.log"
            with log_path.open("w", encoding="utf-8") as log:
                # ComfyUI（生成）と同一 GPU を順番に使うため、JAX/TensorFlow が
                # VRAM を先取りしないようにする（起動スクリプト側の設定が優先）。
                analysis_env = dict(os.environ)
                analysis_env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
                analysis_env.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.35")
                analysis_env.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
                process = subprocess.Popen(
                    command,
                    cwd=ROOT,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=analysis_env,
                )
                deadline = time.monotonic() + 3600
                try:
                    while True:
                        try:
                            process.wait(timeout=1)
                            break
                        except subprocess.TimeoutExpired:
                            if time.monotonic() > deadline:
                                raise
                            with self.jobs_lock:
                                self.jobs[job_id]["progress"] = analysis_progress(log_path)
                except BaseException:
                    process.kill()
                    process.wait()
                    raise
            if process.returncode:
                raise RuntimeError(
                    f"SynthAX analysis failed (exit code {process.returncode}). "
                    f"See {log_path}."
                )
            json_path = analysis_dir / "synthax_harmonic_fit_wavetable_frames_0.01s.json"
            with json_path.open(encoding="utf-8") as file:
                wavetable = json.load(file)
            if not isinstance(wavetable, dict):
                raise ValueError(f"SynthAX produced an invalid JSON file: {json_path}")
            outcome = {
                "status": "complete", "wavetable": wavetable,
                "selected": candidate, "analysis_id": analysis_id, "progress": 1.0,
            }
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            outcome = {"status": "ready", "error": str(error)}
        finally:
            with self.jobs_lock:
                self.jobs[job_id].update(outcome)
                self.active_job = None


class BridgeHandler(BaseHTTPRequestHandler):
    server: BridgeServer

    def log_message(self, format: str, *args: object) -> None:
        # 音声 GET の ?token= をサーバーログに残さない
        message = format % args
        message = re.sub(r"([?&]token=)[^&\s\"]+", r"\1<redacted>", message)
        sys.stderr.write(
            "%s - - [%s] %s\n"
            % (self.client_address[0], self.log_date_time_string(), message)
        )

    def send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(body)

    def valid_host(self) -> bool:
        return is_allowed_host(self.headers.get("Host"))

    def valid_origin(self) -> bool:
        """Origin がある場合は Host と一致する場合だけ許可する。

        ブラウザの同一オリジン POST は RunPod プロキシでも
        Origin: https://<pod>-8765.proxy.runpod.net / Host: 同ホスト になる。
        Origin 無し（curl 等）はトークン認証で守るため許可する
        （カスタムヘッダのトークンはクロスオリジンのフォームでは付けられない）。
        """
        origin = self.headers.get("Origin")
        if origin is None:
            return True
        parsed = urlsplit(origin)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            return False
        if parsed.hostname.lower() != _host_name(self.headers.get("Host")):
            return False
        host_header = self.headers.get("Host", "")
        host_port = host_header.rsplit(":", 1)[1] if host_header.count(":") == 1 and not host_header.startswith("[") else None
        if parsed.port is not None and host_port is not None and str(parsed.port) != host_port:
            return False
        return True

    def authorized(self, allow_query_token: bool = False) -> bool:
        """全 /api/* 共通の認証。

        トークン設定時: X-Experiment-Token（旧 X-Save-Token も可）ヘッダ必須。
        音声 GET だけは <audio src> 用に ?token= も受け付ける。
        トークン未設定時: ローカル開発用に loopback 接続かつ loopback Host のみ許可
        （プロキシ経由は接続元が loopback に見えても Host で弾く）。
        """
        expected = experiment_token()
        if not expected:
            client = self.client_address[0] if self.client_address else ""
            return client in ("127.0.0.1", "::1") and is_loopback_host(self.headers.get("Host"))
        candidates = [
            self.headers.get("X-Experiment-Token", ""),
            self.headers.get("X-Save-Token", ""),
        ]
        if allow_query_token:
            candidates += parse_qs(urlsplit(self.path).query).get("token", [])
        return any(
            candidate and secrets.compare_digest(candidate, expected)
            for candidate in candidates
        )

    def send_job_audio(self, job_id: str, kind: str) -> None:
        with self.server.jobs_lock:
            job = self.server.jobs.get(job_id)
            job = dict(job) if job is not None else None
        if job is None:
            self.send_json(404, {"error": "Job or audio not found."})
            return
        if kind in JOB_AUDIO_FILES:
            candidate = int(kind[-1])
            if candidate > job.get("available", 0):
                self.send_json(409, {"error": "Candidate audio is not ready."})
                return
            relative_path = JOB_AUDIO_FILES[kind]
        elif kind == "generated" and "selected" in job:
            relative_path = JOB_AUDIO_FILES[f"candidate-{job['selected']}"]
        elif kind == "synthax" and "analysis_id" in job:
            relative_path = Path("analysis") / job["analysis_id"] / "synthax_harmonic_fit.wav"
        elif kind in ("generated", "synthax"):
            self.send_json(409, {"error": "Audio is available after analysis completes."})
            return
        else:
            self.send_json(404, {"error": "Job or audio not found."})
            return

        path = jobs_dir() / job_id / relative_path
        try:
            audio = path.open("rb")
        except OSError as error:
            self.send_json(500, {"error": f"Could not open {kind} audio: {error}"})
            return
        with audio:
            try:
                size = os.fstat(audio.fileno()).st_size
            except OSError as error:
                self.send_json(500, {"error": f"Could not read {kind} audio: {error}"})
                return
            if size == 0:
                self.send_json(500, {"error": f"The {kind} audio file is empty."})
                return
            start, end = 0, size - 1
            range_header = self.headers.get("Range")
            if range_header:
                match = re.fullmatch(r"bytes=([0-9]{0,20})-([0-9]{0,20})", range_header)
                if match and (match.group(1) or match.group(2)):
                    if match.group(1):
                        start = int(match.group(1))
                        if match.group(2):
                            end = min(int(match.group(2)), end)
                    else:
                        start = max(size - int(match.group(2)), 0)
                else:
                    start = size
                if start >= size or start > end:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return

            self.send_response(206 if range_header else 200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            if range_header:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            audio.seek(start)
            remaining = end - start + 1
            while remaining:
                chunk = audio.read(min(65536, remaining))
                if not chunk:
                    raise OSError("Audio file was truncated during playback.")
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def valid_save_token(self) -> bool:
        """保存系も全 /api/* 共通認証（authorized）に統一する。"""
        return self.authorized()

    def send_save_status(self) -> None:
        """実験者が保存状況を確認するための一覧（トークン必須時は照合する）。"""
        if not self.valid_save_token():
            self.send_json(403, {"error": "Invalid or missing experiment token."})
            return
        pid = participant_id()
        if pid is None:
            self.send_json(500, {"error": "PARTICIPANT_ID is not set or invalid (expected e.g. P001)."})
            return
        folder = experiment_data_dir() / pid
        files = []
        if folder.is_dir():
            for entry in sorted(folder.glob("*.zip")):
                stat = entry.stat()
                files.append({"name": entry.name, "size": stat.st_size,
                              "modified": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat()})
        self.send_json(200, {"participant_id": pid, "folder": str(folder),
                             "count": len(files), "files": files})

    def handle_save_all(self) -> None:
        """「すべて保存」の zip を被験者フォルダへ原子的に保存する。"""
        if not self.valid_save_token():
            self.send_json(403, {"error": "Invalid or missing experiment token."})
            return
        pid = participant_id()
        if pid is None:
            self.send_json(500, {"error": "PARTICIPANT_ID is not set or invalid (expected e.g. P001)."})
            return
        image = self.headers.get("X-Image-Label", "")
        if not IMAGE_LABEL_RE.fullmatch(image):
            self.send_json(400, {"error": "X-Image-Label must be A or B."})
            return
        job_id = self.headers.get("X-Job-Id", "")
        if job_id and not JOB_ID_RE.fullmatch(job_id):
            self.send_json(400, {"error": "X-Job-Id is invalid."})
            return
        if self.headers.get_content_type() != "application/zip":
            self.send_json(415, {"error": "Content-Type must be application/zip."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0 or length > MAX_SAVE_BYTES:
            self.send_json(413, {"error": "Invalid request length."})
            return
        body = self.rfile.read(length)
        if len(body) != length or not body.startswith(b"PK\x03\x04"):
            self.send_json(400, {"error": "Body is not a zip file."})
            return
        # パスは検証済みの値だけで組み立てるため、フォルダ外へは出られない
        folder = experiment_data_dir() / pid
        folder.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        suffix = job_id[:8] if job_id else uuid.uuid4().hex[:8]
        while True:  # 上書き禁止：同名があれば末尾に乱数を足す
            filename = f"image-{image}_{stamp}_{suffix}.zip"
            if not (folder / filename).exists():
                break
            suffix = uuid.uuid4().hex[:8]
        tmp = folder / f".{filename}.tmp-{uuid.uuid4().hex}"
        try:
            with tmp.open("xb") as fh:
                fh.write(body)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, folder / filename)  # 同一フォルダ内での原子的な置換
        except OSError as error:
            tmp.unlink(missing_ok=True)
            self.send_json(500, {"error": f"Could not save: {error}"})
            return
        self.send_json(200, {"ok": True, "participant_id": pid, "image": image,
                             "path": str(folder / filename), "size": len(body),
                             "sha256": hashlib.sha256(body).hexdigest()})

    def do_GET(self) -> None:
        if not self.valid_host():
            self.send_json(403, {"error": "Invalid host."})
            return
        path = urlsplit(self.path).path
        if path.startswith("/api/"):
            # 音声 GET のみ ?token= を許可（<audio src> はヘッダを付けられないため）。
            # それ以外の API はヘッダ必須（URL にトークンを残さない）。
            is_audio = re.fullmatch(r"/api/jobs/[0-9a-f]{32}/audio/[a-z0-9-]+", path) is not None
            if not self.authorized(allow_query_token=is_audio):
                self.send_json(403, {"error": "Invalid or missing experiment token."})
                return
        if path == "/api/config":
            audio_workflow = self.server.audio_workflow
            self.send_json(200, {
                "text": self.server.workflow is not None,
                "audio": bool(audio_workflow and Path(audio_workflow).is_file()),
                "participant_id": participant_id(),
                "auth_required": bool(experiment_token()),
                "base_prompt_fixed": True,
            })
            return
        if path == "/api/save-status":
            self.send_save_status()
            return
        if path.startswith("/api/jobs/"):
            parts = path.removeprefix("/api/jobs/").split("/")
            if len(parts) == 3 and parts[1] == "audio":
                self.send_job_audio(parts[0], parts[2])
                return
            if len(parts) != 1:
                self.send_json(404, {"error": "Not found."})
                return
            job_id = parts[0]
            with self.server.jobs_lock:
                job = self.server.jobs.get(job_id)
                result = dict(job) if job is not None else None
            self.send_json(200 if result else 404, result or {"error": "Job not found."})
            return
        if path not in STATIC_FILES:
            self.send_error(404)
            return
        filename, content_type = STATIC_FILES[path]
        # ルート直下の4ファイルを直接配信する（_static へのコピー不要）。
        # 旧配置との互換のため、ルートに無ければ _static/ を見る。
        # 配信対象は STATIC_FILES の allowlist のみで、任意パスは読めない。
        body = None
        last_error: OSError | None = None
        for candidate in (ROOT / filename, ROOT / "_static" / filename):
            try:
                body = candidate.read_bytes()
                break
            except OSError as error:
                last_error = error
        if body is None:
            self.send_json(500, {"error": str(last_error)})
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        if not self.valid_host() or not self.valid_origin():
            self.send_json(403, {"error": "Invalid request origin."})
            return
        if urlsplit(self.path).path.startswith("/api/") and not self.authorized():
            self.send_json(403, {"error": "Invalid or missing experiment token."})
            return
        if urlsplit(self.path).path == "/api/save-all":
            self.handle_save_all()
            return
        analysis_match = re.fullmatch(r"/api/jobs/([0-9a-f]{32})/analyze", self.path)
        if self.path != "/api/jobs" and analysis_match is None:
            self.send_json(404, {"error": "Not found."})
            return
        if self.headers.get_content_type() != "application/json":
            self.send_json(415, {"error": "Content-Type must be application/json."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 16384:
                raise ValueError("Invalid request length.")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("Request must be a JSON object.")
            if analysis_match:
                candidate = payload.get("candidate")
                if type(candidate) is not int or candidate not in (1, 2, 3):
                    raise ValueError("Candidate must be 1, 2, or 3.")
                # 旧 UI 互換のため受け取るが、実験では常に無効として無視する。
                reverb = payload.get("reverb", False)
                if type(reverb) is not bool:
                    raise ValueError("Reverb must be a boolean.")
            else:
                prompt = payload.get("prompt")
                if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 4000:
                    raise ValueError("Prompt must contain 1 to 4000 characters.")
                mode = payload.get("mode", "text")
                if mode not in ("text", "audio"):
                    raise ValueError("Mode must be text or audio.")
                if mode == "text" and self.server.workflow is None:
                    raise ValueError("Text-to-audio workflow is not configured.")
        except (ValueError, UnicodeError) as error:
            self.send_json(400, {"error": str(error)})
            return
        with self.server.jobs_lock:
            if self.server.active_job is not None:
                self.send_json(409, {"error": "Another generation or analysis is already running."})
                return
            if analysis_match:
                job_id = analysis_match.group(1)
                job = self.server.jobs.get(job_id)
                if job is None:
                    self.send_json(404, {"error": "Job not found."})
                    return
                if job["status"] not in ("ready", "complete") or job.get("available", 0) < candidate:
                    self.send_json(409, {"error": "Candidate is not ready for analysis."})
                    return
                job["status"] = "analyzing"
                job["progress"] = 0.0
                job.pop("error", None)
                analysis_id = uuid.uuid4().hex
                target = self.server.analyze_job
                args = (job_id, candidate, analysis_id, False)  # reverb は実験では常に無効
            else:
                job_id = uuid.uuid4().hex
                self.server.jobs[job_id] = {"status": "generating", "available": 0}
                target = self.server.run_job
                args = (job_id, prompt) if mode == "text" else (job_id, prompt, mode)
            self.server.active_job = job_id
        threading.Thread(
            target=target,
            args=args,
            daemon=False,
        ).start()
        self.send_json(202, {"id": job_id})


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the local ComfyUI wavetable bridge.")
    parser.add_argument("--workflow", type=Path, required=True,
                        help="API-format text-to-audio or audio-to-audio workflow JSON")
    parser.add_argument("--python", type=Path, required=True, help="SynthAX Python executable")
    parser.add_argument("--audio-workflow", type=Path,
                        help="API-format audio-to-audio workflow JSON")
    parser.add_argument("--text-workflow", type=Path,
                        help="API-format text-to-audio workflow JSON when --workflow is audio-to-audio")
    parser.add_argument("--input-audio", type=Path, default=DEFAULT_INPUT_AUDIO,
                        help="Fixed input WAV for audio-to-audio generation")
    parser.add_argument("--port", type=int,
                        default=int(os.environ.get("BRIDGE_PORT", "8765")))
    parser.add_argument("--host", default=None,
                        help="Bind host (default: BRIDGE_HOST env or 0.0.0.0; "
                             "use 127.0.0.1 for local-only)")
    args = parser.parse_args()
    try:
        try:
            workflow = load_workflow(args.workflow)
        except ValueError as text_error:
            try:
                workflow = load_workflow(args.workflow, mode="audio")
            except ValueError as audio_error:
                raise ValueError(
                    f"Workflow is neither supported text-to-audio ({text_error}) "
                    f"nor audio-to-audio ({audio_error})."
                ) from audio_error
            set_audio_seed(workflow, 0, mode="audio")
            audio_workflow = args.audio_workflow or args.workflow
            text_workflow = args.text_workflow
        else:
            set_audio_seed(workflow, 0)
            if args.text_workflow is not None:
                raise ValueError("--text-workflow is only needed when --workflow is audio-to-audio.")
            text_workflow = args.workflow
            audio_workflow = args.audio_workflow or (
                DEFAULT_AUDIO_WORKFLOW if DEFAULT_AUDIO_WORKFLOW.is_file() else None
            )
        if text_workflow is not None and text_workflow != args.workflow:
            set_audio_seed(load_workflow(text_workflow), 0)
        if args.audio_workflow is not None:
            set_audio_seed(load_workflow(audio_workflow, mode="audio"), 0, mode="audio")
        if audio_workflow is None:
            print("Audio-to-audio workflow not configured; audio mode disabled.",
                  file=sys.stderr, flush=True)
        if not args.python.is_file():
            raise ValueError(f"Python executable not found: {args.python}")
        get_json("/system_stats")
        if "LF_SaveAudio" not in get_json("/object_info/LF_SaveAudio"):
            raise ValueError("The LF_SaveAudio node is not available in ComfyUI.")
        server = BridgeServer(
            args.port, text_workflow.resolve() if text_workflow else None, args.python.resolve(),
            audio_workflow.resolve() if audio_workflow else None, args.input_audio.resolve(),
            host=args.host,
        )
    except (OSError, ValueError, URLError) as error:
        print(f"Could not start local bridge: {error}", file=sys.stderr)
        return 1
    print(f"Bridge listening on {server.bind_host}:{server.server_port} "
          f"(participant={participant_id()}, data_dir={experiment_data_dir()}, "
          f"token={'set' if experiment_token() else 'NOT SET - loopback dev only'})",
          flush=True)
    print(f"Local: http://127.0.0.1:{server.server_port}/  "
          f"RunPod: https://<pod-id>-{server.server_port}.proxy.runpod.net/?token=<EXPERIMENT_TOKEN>",
          flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping local bridge.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
