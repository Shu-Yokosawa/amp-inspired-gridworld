"""Host-only OpenAI adapter. The worker handles HTTPS, never executes model output."""
import http.client
import json
import os
from pathlib import Path
import subprocess
import sys

MAX_RESPONSE_BYTES = 65536
MAX_COMPLETION_TOKENS = 512
MAX_TIMEOUT_SECONDS = 120
SYSTEM = (
    "Recover a simulated gridworld delivery using the latest observation. "
    "The box is already held. Output only ASCII commands, one per line: "
    "move(x, y) to one orthogonally adjacent free cell inside the board, "
    "and exactly one drop() at the goal as the last command. "
    "Do not use pick(), prose, code fences or any other Python. Maximum 20 commands. "
    "x and y are zero-based. Consult the obstacles and failure in the observation."
)


class PlannerError(RuntimeError):
    """A sanitized model failure safe to record in experiment logs."""


class OpenAIPlanner:
    def __init__(self, model: str, timeout: float = 20.0) -> None:
        if not model or not 0 < timeout <= MAX_TIMEOUT_SECONDS:
            raise ValueError("model and a timeout in (0, 120] seconds are required")
        self.model = model
        self.timeout = timeout

    def __call__(self, observation: dict) -> bytes:
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise PlannerError("missing_api_key")
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": json.dumps(observation, sort_keys=True)},
            ],
            "max_completion_tokens": MAX_COMPLETION_TOKENS,
        }
        try:
            worker = subprocess.run(
                [sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--worker"],
                input=json.dumps(payload).encode("ascii"),
                capture_output=True,
                env={"OPENAI_API_KEY": key},
                timeout=self.timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            raise PlannerError("timeout") from None
        except OSError:
            raise PlannerError("worker_unavailable") from None
        if worker.returncode != 0:
            reasons = {2: "provider_http_error", 3: "invalid_provider_response",
                       4: "network_error"}
            raise PlannerError(reasons.get(worker.returncode, "worker_failed"))
        return worker.stdout


def _worker(payload: bytes, key: str) -> bytes:
    # Fixed TLS endpoint: no redirects, provider-controlled destinations or retries.
    connection = http.client.HTTPSConnection("api.openai.com", timeout=MAX_TIMEOUT_SECONDS)
    try:
        connection.request("POST", "/v1/chat/completions", body=payload, headers={
            "Authorization": f"Bearer {key}", "Content-Type": "application/json",
        })
        response = connection.getresponse()
        if response.status != 200:
            raise PlannerError("http")
        body = response.read(MAX_RESPONSE_BYTES + 1)
    except (OSError, http.client.HTTPException):
        raise PlannerError("network") from None
    finally:
        connection.close()

    try:
        if len(body) > MAX_RESPONSE_BYTES:
            raise ValueError
        choice = json.loads(body)["choices"][0]
        if choice["finish_reason"] != "stop":
            raise ValueError
        message = choice["message"]
        content = message["content"]
        if message.get("refusal") or not isinstance(content, str) or not content.strip():
            raise ValueError
        return content.encode("utf-8")
    except (KeyError, TypeError, IndexError, ValueError, RecursionError):
        raise PlannerError("response") from None


if __name__ == "__main__":
    if sys.argv[1:] != ["--worker"] or not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit(1)
    try:
        sys.stdout.buffer.write(_worker(sys.stdin.buffer.read(), os.environ["OPENAI_API_KEY"]))
    except PlannerError as error:
        raise SystemExit({"http": 2, "response": 3, "network": 4}[str(error)]) from None
