"""Record Terminal-Bench tasks via private Modal RPC. Run from the repo root."""
import json
import os
import secrets
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import modal

app = modal.App("agentsysperf-qwen-record")
image = modal.Image.debian_slim(python_version="3.12").uv_pip_install("vllm==0.15.1")
# Short name -> (Hugging Face checkpoint, single GPU, vLLM tool parser).
PRESETS = {
    "qwen2.5-coder-7b": ("Qwen/Qwen2.5-Coder-7B-Instruct", "L40S", "hermes"),
    "qwen2.5-coder-14b": ("Qwen/Qwen2.5-Coder-14B-Instruct", "L40S", "hermes"),
    "qwen2.5-coder-32b": ("Qwen/Qwen2.5-Coder-32B-Instruct", "A100-80GB", "hermes"),
    "qwen3-coder-30b-fp8": ("Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8", "L40S", "qwen3_xml"),
    "qwen3-coder-30b": ("Qwen/Qwen3-Coder-30B-A3B-Instruct", "A100-80GB", "qwen3_xml"),
    "gpt-oss-20b": ("openai/gpt-oss-20b", "L40S", "openai"),
    "gpt-oss-120b": ("openai/gpt-oss-120b", "H100", "openai"),
}
DEFAULT_MODEL = "qwen2.5-coder-7b"


def resolve_model(model, gpu, tool_call_parser):
    if model in PRESETS:
        checkpoint, default_gpu, default_parser = PRESETS[model]
    elif "/" in model and tool_call_parser:
        checkpoint, default_gpu, default_parser = model, "L40S", tool_call_parser
    else:
        raise ValueError(f"Choose one of {', '.join(PRESETS)} or supply org/model with --tool-call-parser.")
    # Keep existing fixtures and LiteLLM's OpenAI provider routing compatible.
    alias = "qwen-local" if model == DEFAULT_MODEL else model.split("/")[-1]
    return checkpoint, gpu or default_gpu, tool_call_parser or default_parser, alias


@app.cls(
    image=image, gpu="L40S", max_containers=1, scaledown_window=120,
    startup_timeout=1200, timeout=600,
    volumes={"/root/.cache/huggingface": modal.Volume.from_name(
        "agentsysperf-qwen-cache", create_if_missing=True
    )},
)
class Qwen:
    checkpoint: str = modal.parameter()
    parser: str = modal.parameter()
    alias: str = modal.parameter()

    @modal.enter()
    def start(self):
        import httpx

        self.client = httpx.Client(base_url="http://127.0.0.1:8000", timeout=540)
        self.process = subprocess.Popen([
            "vllm", "serve", self.checkpoint,
            "--host", "127.0.0.1", "--served-model-name", self.alias,
            "--max-model-len", "32768", "--max-num-seqs", "1",
            "--enable-auto-tool-choice", "--tool-call-parser", self.parser,
            "--enforce-eager",
        ])
        while self.process.poll() is None:
            try:
                if self.client.get("/health", timeout=3).is_success:
                    return
            except httpx.TransportError:
                pass
            time.sleep(2)
        raise RuntimeError("vLLM exited during startup. Check the Modal logs.")

    @modal.method()
    def complete(self, body: dict):
        response = self.client.post("/v1/chat/completions", json=body)
        if not response.is_success:
            raise RuntimeError(f"vLLM {response.status_code}: {response.text[:500]}")
        return response.json()


def bridge(complete, key):
    """Adapt the recorder's local HTTP request to an authenticated Modal call."""
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/v1/chat/completions":
                return self.send_error(404)
            if self.headers.get("Authorization") != f"Bearer {key}":
                return self.send_error(403)
            try:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                data = json.dumps(complete(body)).encode()
            except Exception as exc:
                self.server.failure = exc
                print(f"Inference failed: {exc}", flush=True)
                return self.send_error(400)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.failure = None
    return server


@app.local_entrypoint()
def record(
    task: str = "", tasks: str = "", num_tasks: int | None = None, full: bool = False,
    fixture: str = "recordings/qwen.jsonl", turns: int = 200,
    model: str = DEFAULT_MODEL, gpu: str = "", tool_call_parser: str = "",
):
    """Choose --tasks a,b, --task a, --num-tasks N or --full. Default: first five."""
    python = Path(".venv/bin/python").absolute()
    path = Path(fixture).expanduser().resolve()
    if not python.is_file():
        raise RuntimeError("Run from the repository root with .venv installed.")
    if sum((bool(task), bool(tasks), num_tasks is not None, full)) > 1:
        raise ValueError("Choose only one of --task, --tasks, --num-tasks or --full.")
    names = [name.strip().split("/")[-1] for name in (task or tasks).split(",")] if task or tasks else []
    if "" in names or len(set(names)) != len(names):
        raise ValueError("Use distinct, nonempty task names.")
    if (num_tasks is not None and num_tasks < 1) or turns < 1:
        raise ValueError("Use a positive task count and turn limit.")
    checkpoint, gpu, parser, alias = resolve_model(model, gpu, tool_call_parser)
    subprocess.run(["docker", "info", "--format", "{{.ServerVersion}}"], check=True)
    key = secrets.token_hex(32)
    print(f"Serving {checkpoint} on {gpu} with tool parser {parser}", flush=True)
    worker = Qwen.with_options(gpu=gpu)(checkpoint=checkpoint, parser=parser, alias=alias)
    with bridge(worker.complete.remote, key) as server:
        base = f"http://127.0.0.1:{server.server_port}/v1"
        env = dict(os.environ, OPENAI_API_KEY=key, OPENAI_BASE_URL=base,
                   OPENAI_API_BASE=base, LITELLM_LOCAL_MODEL_COST_MAP="True")
        config = dict(model=f"openai/{alias}", tasks=names or None,
                      num_tasks=num_tasks, full=full, max_turns=turns,
                      upstream=base, fixture=str(path))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            # Modal and the local benchmark may be installed in different interpreters.
            subprocess.run([str(python), "-m", "examples.qwen_batch", json.dumps(config)],
                           env=env, check=True)
        finally:
            server.shutdown()
        if server.failure:
            raise RuntimeError("Inference failed. Check the manifest for complete tasks.") from server.failure
