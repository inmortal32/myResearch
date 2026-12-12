"""Serve the local wavetable synth and run ComfyUI-to-SynthAX jobs."""

from __future__ import annotations

import argparse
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
from urllib.error import URLError
from urllib.parse import urlsplit

from comfyui_bridge import (
    AUDIO_INPUT_NODE, generate_audio, get_json, load_workflow, set_audio_seed,
    upload_input_audio,
)

ROOT = Path(__file__).resolve().parent.parent
JOBS_DIR = ROOT / "synthax_output" / "comfyui_jobs"
DEFAULT_AUDIO_WORKFLOW = Path(
    r"C:\Users\sogad\ComfyUI_windows_portable_intel\ComfyUI_windows_portable\Audio2Audio_StableAudio3.json"
)
DEFAULT_INPUT_AUDIO = ROOT / "LoadAudio" / "Poly_Grid_Saw.wav"
STATIC_FILES = {
    "/": ("synthax_wavetable_synth.html", "text/html; charset=utf-8"),
    "/synthax_wavetable_synth.html": ("synthax_wavetable_synth.html", "text/html; charset=utf-8"),
    "/synthax_wavetable_synth.js": ("synthax_wavetable_synth.js", "text/javascript; charset=utf-8"),
    "/synthax_wavetable_processor.js": ("synthax_wavetable_processor.js", "text/javascript; charset=utf-8"),
    "/synthax_browser_synth.css": ("synthax_browser_synth.css", "text/css; charset=utf-8"),
}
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
        audio_workflow: Path = DEFAULT_AUDIO_WORKFLOW, input_audio: Path = DEFAULT_INPUT_AUDIO,
    ):
        super().__init__(("127.0.0.1", port), BridgeHandler)
        self.workflow = workflow
        self.python = python
        self.audio_workflow = audio_workflow
        self.input_audio = input_audio
        self.jobs: dict[str, dict] = {}
        self.jobs_lock = threading.Lock()
        self.active_job: str | None = None

    def run_job(self, job_id: str, prompt: str, mode: str = "text") -> None:
        job_dir = JOBS_DIR / job_id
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

    def analyze_job(self, job_id: str, candidate: int, analysis_id: str, reverb: bool = True) -> None:
        job_dir = JOBS_DIR / job_id
        analysis_dir = job_dir / "analysis" / analysis_id
        outcome = {"status": "ready", "error": "Unexpected analysis error; see server logs."}
        try:
            analysis_dir.mkdir(parents=True, exist_ok=False)
            command = [
                str(self.python),
                str(ROOT / "synths" / "synthax_harmonic_fit.py"),
                str(job_dir / f"candidate-{candidate}.wav"),
                "--output-dir",
                str(analysis_dir),
                "--duration",
                "2",
                "--synthax-steps",
                "400",
                "--fixed-pitch",
            ]
            command.append("--reverb" if reverb else "--no-reverb")
            log_path = analysis_dir / "analysis.log"
            with log_path.open("w", encoding="utf-8") as log:
                process = subprocess.Popen(
                    command,
                    cwd=ROOT,
                    stdout=log,
                    stderr=subprocess.STDOUT,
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

    def send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def valid_host(self) -> bool:
        return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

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

        path = JOBS_DIR / job_id / relative_path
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

    def do_GET(self) -> None:
        if not self.valid_host():
            self.send_json(403, {"error": "Invalid host."})
            return
        path = urlsplit(self.path).path
        if path == "/api/config":
            self.send_json(200, {"text": self.server.workflow is not None, "audio": True})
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
        try:
            body = (ROOT / "_static" / filename).read_bytes()
        except OSError as error:
            self.send_json(500, {"error": str(error)})
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        origin = f"http://127.0.0.1:{self.server.server_port}"
        if not self.valid_host() or self.headers.get("Origin") != origin:
            self.send_json(403, {"error": "Invalid request origin."})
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
                reverb = payload.get("reverb", True)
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
                args = (job_id, candidate, analysis_id, reverb)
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
    parser.add_argument("--port", type=int, default=8765)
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
            audio_workflow = args.audio_workflow or DEFAULT_AUDIO_WORKFLOW
        if text_workflow is not None and text_workflow != args.workflow:
            set_audio_seed(load_workflow(text_workflow), 0)
        if args.audio_workflow is not None:
            set_audio_seed(load_workflow(audio_workflow, mode="audio"), 0, mode="audio")
        if not args.python.is_file():
            raise ValueError(f"Python executable not found: {args.python}")
        get_json("/system_stats")
        if "LF_SaveAudio" not in get_json("/object_info/LF_SaveAudio"):
            raise ValueError("The LF_SaveAudio node is not available in ComfyUI.")
        server = BridgeServer(
            args.port, text_workflow.resolve() if text_workflow else None, args.python.resolve(),
            audio_workflow.resolve(), args.input_audio.resolve(),
        )
    except (OSError, ValueError, URLError) as error:
        print(f"Could not start local bridge: {error}", file=sys.stderr)
        return 1
    print(f"Open http://127.0.0.1:{server.server_port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping local bridge.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
