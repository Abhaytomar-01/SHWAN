"""Small replaceable Ollama HTTP client; no memory/database access."""

import json
import urllib.error
import urllib.request
from urllib.parse import urlsplit
from assistant.model_settings import get_chat_model
from assistant.model_router import current_chat_model, managed_request, routing_enabled, prepare_chat


class OllamaClient:
    def __init__(self, base_url="http://127.0.0.1:11434", model=None, timeout=120):
        if not isinstance(base_url, str):
            raise ValueError("Ollama base URL must be a string.")
        parsed_url = urlsplit(base_url)
        if (
            parsed_url.scheme != "http"
            or parsed_url.hostname not in ("127.0.0.1", "localhost", "::1")
            or parsed_url.username is not None
            or parsed_url.password is not None
            or parsed_url.path not in ("", "/")
            or parsed_url.query
            or parsed_url.fragment
        ):
            raise ValueError("SHWAN currently permits Ollama on localhost only.")
        if model is None:
            model = get_chat_model()
        if not isinstance(model, str) or not model.strip():
            raise ValueError("A model name is required.")
        if type(timeout) not in (int, float) or timeout <= 0:
            raise ValueError("timeout must be positive.")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def request(self, endpoint, payload):
        if endpoint == "/api/chat" and routing_enabled():
            payload = dict(payload)
            payload["model"] = current_chat_model(payload["model"])
            payload["keep_alive"] = "2m"
            payload = prepare_chat(payload)
            return managed_request(self.base_url, payload["model"],
                                   lambda: self._request_raw(endpoint, payload))
        return self._request_raw(endpoint, payload)

    def _request_raw(self, endpoint, payload):
        if endpoint not in ("/api/chat",):
            raise ValueError("Unsupported Ollama endpoint.")
        data = json.dumps(payload, allow_nan=False).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}{endpoint}", data=data,
            headers={"Content-Type": "application/json"}, method="POST"
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read().decode("utf-8")
            result = json.loads(raw)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"Ollama HTTP error {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Cannot connect to local Ollama: {exc}") from exc
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError("Ollama returned an invalid response.") from exc
        if not isinstance(result, dict):
            raise RuntimeError("Ollama returned an unexpected response shape.")
        return result

    def chat_json(self, messages):
        result = self.request("/api/chat", {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.2}
        })
        message = result.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("Ollama response did not contain message content.")
        return content

    def chat_text(self, messages):
        result = self.request("/api/chat", {
            "model": self.model, "messages": messages, "stream": False,
            "options": {"temperature": 0.4}
        })
        message = result.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            raise RuntimeError("Ollama response did not contain message content.")
        return content.strip()
