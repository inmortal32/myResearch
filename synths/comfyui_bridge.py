"""Local ComfyUI connection and Stable Audio workflow checks."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


COMFYUI_URL = "http://127.0.0.1:8188"
PROMPT_NODE = "52:31"
OUTPUT_NODE = "59"
SAMPLER_NODE = "52:3"
AUDIO_PROMPT_NODE = "4"
AUDIO_INPUT_NODE = "3"
AUDIO_OUTPUT_NODE = "9"
AUDIO_SAMPLER_NODE = "7"


def load_workflow(path: Path, mode: str = "text") -> dict:
    with path.open(encoding="utf-8-sig") as file:
        workflow = json.load(file)
    if not isinstance(workflow, dict):
        raise ValueError("The workflow must be an API-format JSON object.")

    if mode not in ("text", "audio"):
        raise ValueError(f"Unknown workflow mode: {mode}")
    prompt_id = AUDIO_PROMPT_NODE if mode == "audio" else PROMPT_NODE
    output_id = AUDIO_OUTPUT_NODE if mode == "audio" else OUTPUT_NODE
    prompt_type = "CLIPTextEncode" if mode == "audio" else "PrimitiveStringMultiline"
    prompt_field = "text" if mode == "audio" else "value"
    prompt_node = workflow.get(prompt_id)
    if (
        not isinstance(prompt_node, dict)
        or prompt_node.get("class_type") != prompt_type
        or not isinstance(prompt_node.get("inputs"), dict)
        or not isinstance(prompt_node["inputs"].get(prompt_field), str)
    ):
        raise ValueError(f"Expected a text input at workflow node {prompt_id}.")

    output_node = workflow.get(output_id)
    if (
        not isinstance(output_node, dict)
        or output_node.get("class_type") != "LF_SaveAudio"
        or not isinstance(output_node.get("inputs"), dict)
        or not isinstance(output_node["inputs"].get("audio"), list)
        or len(output_node["inputs"]["audio"]) != 2
    ):
        raise ValueError(f"Expected a connected LF_SaveAudio node at {output_id}.")
    if mode == "audio":
        audio_node = workflow.get(AUDIO_INPUT_NODE)
        audio_to_audio = workflow.get("6")
        if (
            not isinstance(audio_node, dict)
            or audio_node.get("class_type") != "LoadAudio"
            or not isinstance(audio_node.get("inputs"), dict)
            or not isinstance(audio_node["inputs"].get("audio"), str)
            or not isinstance(audio_to_audio, dict)
            or audio_to_audio.get("class_type") != "StableAudio3AudioToAudio"
            or not isinstance(audio_to_audio.get("inputs"), dict)
            or audio_to_audio["inputs"].get("audio") != [AUDIO_INPUT_NODE, 0]
            or audio_to_audio["inputs"].get("positive") != [AUDIO_PROMPT_NODE, 0]
        ):
            raise ValueError("Expected connected LoadAudio and positive prompt inputs at node 6.")
    return workflow


def get_json(path: str, timeout: float = 5) -> dict:
    with urlopen(f"{COMFYUI_URL}{path}", timeout=timeout) as response:
        result = json.load(response)
    if not isinstance(result, dict):
        raise ValueError(f"ComfyUI returned an unexpected response for {path}.")
    return result


def set_audio_seed(workflow: dict, seed: int, mode: str = "text") -> None:
    if mode not in ("text", "audio"):
        raise ValueError(f"Unknown workflow mode: {mode}")
    sampler_id = AUDIO_SAMPLER_NODE if mode == "audio" else SAMPLER_NODE
    node = workflow.get(sampler_id)
    if (
        not isinstance(node, dict)
        or node.get("class_type") != "KSampler"
        or not isinstance(node.get("inputs"), dict)
        or type(node["inputs"].get("seed")) is not int
    ):
        raise ValueError(f"Expected a direct KSampler seed at workflow node {sampler_id}.")
    node["inputs"]["seed"] = seed


def upload_input_audio(path: Path) -> str:
    audio = path.read_bytes()
    if len(audio) < 12 or audio[:4] != b"RIFF" or audio[8:12] != b"WAVE":
        raise ValueError(f"Input audio is not a WAV file: {path}")
    digest = hashlib.sha256(audio).hexdigest()
    filename = f"synthax_input_{digest}.wav"
    boundary = "synthax-" + digest[:32]
    body = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="image"; '
        f'filename="{filename}"\r\nContent-Type: audio/wav\r\n\r\n'
    ).encode("ascii") + audio + (
        f'\r\n--{boundary}\r\nContent-Disposition: form-data; name="type"\r\n\r\ninput'
        f'\r\n--{boundary}--\r\n'
    ).encode("ascii")
    request = Request(
        f"{COMFYUI_URL}/upload/image", data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=60) as response:
            result = json.load(response)
    except HTTPError as error:
        details = error.read().decode("utf-8", errors="replace")
        raise ValueError(f"ComfyUI rejected the input audio upload: {details}") from error
    if (
        not isinstance(result, dict)
        or result.get("type") != "input"
        or result.get("subfolder") not in ("", None)
        or result.get("name") != filename
    ):
        raise ValueError("ComfyUI returned invalid input audio upload information.")
    return filename


def generate_audio(workflow: dict, prompt: str, output: Path, mode: str = "text") -> str:
    if not prompt.strip():
        raise ValueError("The prompt must not be empty.")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")

    if mode not in ("text", "audio"):
        raise ValueError(f"Unknown workflow mode: {mode}")
    prompt_id = AUDIO_PROMPT_NODE if mode == "audio" else PROMPT_NODE
    output_id = AUDIO_OUTPUT_NODE if mode == "audio" else OUTPUT_NODE
    workflow[prompt_id]["inputs"]["text" if mode == "audio" else "value"] = prompt
    request = Request(
        f"{COMFYUI_URL}/prompt",
        data=json.dumps({"prompt": workflow}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=30) as response:
            submission = json.load(response)
    except HTTPError as error:
        details = error.read().decode("utf-8", errors="replace")
        raise ValueError(f"ComfyUI rejected the workflow: {details}") from error
    prompt_id = submission.get("prompt_id")
    if not isinstance(prompt_id, str) or not prompt_id:
        raise ValueError("ComfyUI did not return a prompt ID.")
    print(f"Generation queued: {prompt_id}", flush=True)

    deadline = time.monotonic() + 1800
    consecutive_timeouts = 0
    while time.monotonic() < deadline:
        try:
            history = get_json(f"/history/{prompt_id}", timeout=30)
        except (TimeoutError, URLError) as error:
            if isinstance(error, URLError) and not isinstance(error.reason, TimeoutError):
                raise
            consecutive_timeouts += 1
            if consecutive_timeouts >= 3:
                raise TimeoutError(
                    f"ComfyUI repeatedly timed out while checking job {prompt_id}."
                ) from error
            print(f"ComfyUI status request timed out; retrying job {prompt_id}.", flush=True)
            time.sleep(2)
            continue
        consecutive_timeouts = 0
        entry = history.get(prompt_id)
        if entry is not None:
            if not isinstance(entry, dict):
                raise ValueError("ComfyUI returned invalid job history.")
            status = entry.get("status", {})
            if isinstance(status, dict) and status.get("status_str") == "error":
                raise ValueError(f"ComfyUI generation failed: {status.get('messages')}")
            outputs = entry.get("outputs", {})
            node_output = outputs.get(output_id, {}) if isinstance(outputs, dict) else {}
            audio = node_output.get("audio") if isinstance(node_output, dict) else None
            if not isinstance(audio, list) or len(audio) != 1 or not isinstance(audio[0], dict):
                raise ValueError("ComfyUI did not return exactly one WAV output.")
            result = audio[0]
            filename = result.get("filename")
            subfolder = result.get("subfolder")
            storage_type = result.get("type")
            if (
                not isinstance(filename, str)
                or not filename.lower().endswith(".wav")
                or not isinstance(subfolder, str)
                or storage_type != "output"
            ):
                raise ValueError("ComfyUI returned invalid WAV output information.")
            query = urlencode({
                "filename": filename,
                "subfolder": subfolder,
                "type": storage_type,
            })
            with urlopen(f"{COMFYUI_URL}/view?{query}", timeout=60) as response:
                audio_data = response.read()
            if len(audio_data) < 12 or audio_data[:4] != b"RIFF" or audio_data[8:12] != b"WAVE":
                raise ValueError("ComfyUI returned data that is not a WAV file.")
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("xb") as file:
                file.write(audio_data)
            return prompt_id
        time.sleep(2)
    raise TimeoutError(f"ComfyUI generation timed out (prompt ID: {prompt_id}).")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check the local ComfyUI API and the Stable Audio workflow."
    )
    parser.add_argument("workflow", type=Path, help="API-format workflow JSON")
    parser.add_argument("--prompt", help="Generate a WAV from this prompt")
    parser.add_argument("--output", type=Path, help="Destination WAV path")
    args = parser.parse_args()

    try:
        if (args.prompt is None) != (args.output is None):
            raise ValueError("--prompt and --output must be supplied together.")
        workflow = load_workflow(args.workflow)
        print(f"Workflow OK: prompt node {PROMPT_NODE}, WAV output node {OUTPUT_NODE}")
        stats = get_json("/system_stats")
        system = stats.get("system")
        if not isinstance(system, dict):
            raise ValueError("ComfyUI did not return system information.")
        node_info = get_json("/object_info/LF_SaveAudio")
        if "LF_SaveAudio" not in node_info:
            raise ValueError("The LF_SaveAudio custom node is not available in ComfyUI.")
        print(f"ComfyUI OK: {COMFYUI_URL} (version {system.get('comfyui_version', 'unknown')})")
        print("WAV output node is available.")
        if args.prompt is not None:
            generate_audio(workflow, args.prompt, args.output)
            print(f"Generated WAV: {args.output}")
    except (OSError, ValueError, HTTPError, URLError) as error:
        print(f"Connection check failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
