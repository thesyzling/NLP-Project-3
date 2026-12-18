"""Projects II/III: explicit, local-only inference; no training or downloads."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def new_run(root, config, inputs):
    """Separate each experiment; never mix old predictions with new settings."""
    folder = root / "results" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder / "config.json", config)
    write_json(folder / "inputs.json", {
        str(p): fingerprint(p) for p in inputs
    })
    return folder


class LocalOllama:
    def __init__(self, config):
        import requests
        self.config = config
        self.url = config["ollama_url"].rstrip("/")
        parsed = urlparse(self.url)
        if parsed.scheme != "http" or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("Only a local HTTP Ollama endpoint is allowed.")
        self.session = requests.Session()
        self.session.trust_env = False  # Do not forward local text to a configured proxy.

    def ensure_running(self):
        """Reuse the local server, or start the installed Ollama and wait for its API."""
        import os
        import shutil
        import subprocess
        import time
        import requests

        def version():
            try:
                response = self.session.get(self.url + "/api/version", timeout=2)
            except (requests.ConnectionError, requests.Timeout):
                return None
            response.raise_for_status()
            return response.json()["version"]

        current = version()
        if current:
            print("Connected to local Ollama", current, flush=True)
            return current
        executable = shutil.which("ollama")
        if not executable and os.name == "nt":
            candidate = Path(os.environ["LOCALAPPDATA"]) / "Programs/Ollama/ollama.exe"
            if candidate.is_file():
                executable = str(candidate)
        if not executable:
            raise RuntimeError("Ollama is missing. Install Ollama before the live demo.")
        print("Starting local Ollama...", flush=True)
        log = Path(__file__).resolve().parent / ".runtime/ollama.log"
        log.parent.mkdir(exist_ok=True)
        with log.open("ab") as output:
            process = subprocess.Popen(
                [executable, "serve"], env={**os.environ, "OLLAMA_HOST": self.url},
                stdin=subprocess.DEVNULL, stdout=output, stderr=output,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline:
            time.sleep(.5)
            current = version()
            if current:
                print("Local Ollama is ready", current, flush=True)
                return current
            if process.poll() is not None:
                break
        raise RuntimeError("Ollama could not start. See project_3/.runtime/ollama.log.")

    def prepare_live_model(self, expected_quant):
        self.ensure_running()
        tag = self.config["model"]
        response = self.session.get(self.url + "/api/tags", timeout=10)
        response.raise_for_status()
        if tag not in {item["name"] for item in response.json()["models"]}:
            raise RuntimeError(f"Local model {tag} is missing. Check 'ollama list' before recording.")
        quant = self.model_info()["details"]["quantization_level"]
        if quant != expected_quant:
            raise ValueError(f"Expected {expected_quant} for {tag}, found {quant}.")
        print("Local model", tag, "|", quant, flush=True)

    def model_info(self):
        response = self.session.post(self.url + "/api/show", json={
            "model": self.config["model"]
        }, timeout=30)
        response.raise_for_status()
        return response.json()

    def chat(self, messages, temperature, seed, output_tokens):
        response = self.session.post(self.url + "/api/chat", json={
            "model": self.config["model"], "messages": messages,
            "stream": False, "think": False, "keep_alive": "1m",
            "options": {"temperature": temperature, "seed": seed,
                        "num_ctx": self.config["num_ctx"], "num_predict": output_tokens,
                        "top_k": self.config["top_k"], "top_p": self.config["top_p"],
                        "min_p": self.config["min_p"],
                        "repeat_penalty": self.config["repeat_penalty"]},
        }, timeout=(10, self.config.get("timeout_seconds", 300)))
        response.raise_for_status()
        result = response.json()
        if result.get("error"):
            raise RuntimeError(result["error"])
        if not result.get("done") or not result.get("message", {}).get("content", "").strip():
            raise RuntimeError("Empty or incomplete Ollama response.")
        return result


class ContextBudget:
    """Count the local model's chat template, generation reserve and safety margin."""
    def __init__(self, root, config):
        from transformers import AutoTokenizer
        path = (root / config["tokenizer_path"]).resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"Local tokenizer not found: {path}; no download attempted.")
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(path), local_files_only=True, trust_remote_code=False
        )
        self.config = config

    def count(self, messages):
        return len(self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
        ))

    def fits(self, messages, output_tokens):
        return (self.count(messages) + output_tokens + self.config["safety_tokens"]
                <= self.config["num_ctx"])
