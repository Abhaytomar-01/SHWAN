"""Sequential local Ollama model routing and lifecycle management."""
from contextlib import contextmanager
from contextvars import ContextVar
import json
import os
import re
import threading
import time
import urllib.request

_turn_model = ContextVar("shwan_turn_model", default=None)
_turn_category = ContextVar("shwan_turn_category", default=None)
_override = None
_lock = threading.RLock()
_last_model = None
_recent_failures = {}
FAILURE_WINDOW_SECONDS = 300


def _category(text):
    q = text.casefold()
    if re.search(r"\b(code|python|debug|implement|refactor|programming)\b", q):
        return "code"
    if re.search(r"\b(open|launch|create|write|set|schedule|remind|plan)\b", q):
        return "task"
    return "conversation"


def record_turn_outcome(success):
    """Adapt within this process only; explicit model choices remain in control."""
    selected, category = _turn_model.get(), _turn_category.get()
    if not selected or selected[0] != "fast" or not category:
        return
    with _lock:
        if success:
            _recent_failures.pop(category, None)
        else:
            count, when = _recent_failures.get(category, (0, 0))
            now = time.monotonic()
            _recent_failures[category] = (count + 1 if now - when < FAILURE_WINDOW_SECONDS else 1, now)


def routing_enabled():
    default = "off" if os.environ.get("SHWAN_CHAT_MODEL") else "on"
    return os.environ.get("SHWAN_ROUTING", default).casefold() not in ("off", "0", "false")


def model_roles():
    roles = {
        "fast": os.environ.get("SHWAN_FAST_MODEL", "").strip() or "llama3.2:3b",
        "heavy": os.environ.get("SHWAN_HEAVY_MODEL", "").strip() or
                 os.environ.get("SHWAN_GEMMA_MODEL", "").strip() or "gemma4:12b",
        "reasoning": os.environ.get("SHWAN_REASONING_MODEL", "").strip() or "qwen3:8b",
    }
    code = os.environ.get("SHWAN_CODE_MODEL", "").strip()
    if code:
        roles["code"] = code
    return {role: model.strip() for role, model in roles.items() if model.strip()}


def available_ram_gb():
    """Return approximate free/available RAM in GiB on macOS/POSIX, or None."""
    import subprocess
    try:
        out = subprocess.check_output(["vm_stat"], text=True, timeout=2)
        page_size = 4096
        size_match = re.search(r"page size of (\d+) bytes", out)
        if size_match:
            page_size = int(size_match.group(1))
        pages = 0
        for label in ("Pages free", "Pages inactive", "Pages speculative"):
            m = re.search(rf"{label}:\s+(\d+)\.", out)
            if m:
                pages += int(m.group(1))
        if pages > 0:
            return round((pages * page_size) / (1024 ** 3), 2)
    except Exception:
        pass
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        avail_pages = os.sysconf("SC_AVPHYS_PAGES")
        return round((page_size * avail_pages) / (1024 ** 3), 2)
    except (ValueError, OSError, AttributeError):
        return None


def external_provider_allowed(provider, *, includes_private_context=False):
    """External providers are strictly disabled unless explicitly configured.

    Private context is never sent externally without separate explicit consent.
    """
    if os.environ.get("SHWAN_ALLOW_EXTERNAL_MODELS", "off").casefold() not in ("on", "1", "true"):
        return False
    allowed = {
        item.strip().casefold()
        for item in os.environ.get("SHWAN_EXTERNAL_PROVIDERS", "").split(",")
        if item.strip()
    }
    if not provider or provider.strip().casefold() not in allowed:
        return False
    if includes_private_context:
        return os.environ.get("SHWAN_ALLOW_EXTERNAL_PRIVATE_CONTEXT", "off").casefold() in (
            "on", "1", "true"
        )
    return True


def cloud_voice_allowed():
    """No cloud voice fallback is permitted."""
    return False


def select_model(
    text,
    *,
    context_chars=0,
    complexity=None,
    available_models=None,
    min_heavy_ram_gb=None,
    free_ram_gb=None,
):
    """Resource-aware local model selection returning routing metadata dict."""
    from security.audit import record_security_event

    roles = model_roles()
    threshold = float(
        min_heavy_ram_gb
        if min_heavy_ram_gb is not None
        else os.environ.get("SHWAN_MIN_HEAVY_RAM_GB", "4.0")
    )
    free_ram = available_ram_gb() if free_ram_gb is None else free_ram_gb

    if _override is not None and _override in roles:
        preferred = _override
        reason = "manual_override"
    elif complexity in ("code",):
        preferred = "code" if "code" in roles else "heavy"
        reason = "complexity_code"
    elif complexity in ("complex", "reasoning"):
        preferred = "reasoning" if "reasoning" in roles else "heavy"
        reason = "complexity_reasoning"
    elif complexity == "simple":
        preferred = "fast"
        reason = "complexity_simple"
    else:
        preferred = choose_role(text)
        reason = "heuristic"

    # Respect context length: large contexts favour heavy when RAM allows.
    if _override is None and preferred == "fast" and context_chars >= 12000 and "heavy" in roles:
        preferred = "heavy"
        reason = "large_context"

    # Resource guard: downgrade heavy/reasoning/code if RAM is constrained.
    downgraded = False
    if (
        _override is None
        and preferred in ("heavy", "reasoning", "code")
        and free_ram is not None
        and free_ram < threshold
        and "fast" in roles
    ):
        preferred = "fast"
        reason = "low_ram_fallback"
        downgraded = True

    # Graceful fallback when configured model is not pulled/available locally.
    fallback_order = [preferred] + [r for r in ("heavy", "fast", "reasoning", "code") if r != preferred]
    chosen_role = preferred
    chosen_model = roles.get(preferred) or next(iter(roles.values()))
    if available_models is not None:
        avail_canon = {_canonical(m) for m in available_models}
        found = None
        for r in fallback_order:
            candidate = roles.get(r)
            if candidate and _canonical(candidate) in avail_canon:
                found = (r, candidate)
                break
        if found is None:
            raise RuntimeError("No configured local Ollama model is available.")
        if found[0] != preferred:
            reason = "model_unavailable_fallback"
        chosen_role, chosen_model = found

    record_security_event(
        "model_route_selected",
        operation="model_routing",
        decision=chosen_role,
        reason_code=reason,
        source="local_router",
    )
    return {
        "role": chosen_role,
        "model": chosen_model,
        "local": True,
        "reason": reason,
        "available_ram_gb": free_ram,
        "downgraded_for_ram": downgraded,
    }


def choose_role(text):
    """A cheap heuristic; it does not load a model just to classify a turn."""
    q = text.casefold()
    if (re.search(r"\b(debug|debugging|refactor|implement|write code|fix (?:the |this )?code|"
                  r"build (?:a |an )?(?:app|program)|write (?:a |an )?(?:python|javascript|"
                  r"typescript|rust)|unit tests?)\b", q)):
        return "code" if "code" in model_roles() else "heavy"
    if (len(q.split()) >= 65 or
        re.search(r"\b(analy[sz]e|analysis|reason through|think deeply|"
                  r"architecture|research|multi.step|prove|calculate|"
                  r"step.by.step|plan a|plan the)\b", q) or
        re.search(r"\b(first|then)\b.*\b(then|finally|after that)\b", q)):
        return "heavy"
    return "fast"


def model_command(text):
    """Handle explicit model selection commands without invoking a model."""
    global _override
    q = text.strip().casefold()
    if q == "/model" or q == "/model status":
        state = "disabled" if not routing_enabled() else ("automatic" if _override is None else _override)
        return "Model routing is " + state + (
            ". " + ", ".join(f"{k}: {v}" for k, v in model_roles().items()) + "."
        )
    unload = re.fullmatch(r"/model unload (fast|heavy|gemma|reasoning|qwen|code|all)", q)
    if not unload:
        unload = re.fullmatch(r"unload (?:the )?(fast|heavy|gemma|reasoning|qwen|code) model[.!]?", q)
    if unload:
        role = {"gemma": "heavy", "qwen": "reasoning"}.get(unload.group(1), unload.group(1))
        roles = model_roles()
        if role != "all" and role not in roles:
            return f"The {role} model is not configured."
        names = set(roles.values()) if role == "all" else {roles[role]}
        with _lock:
            for name in _running("http://127.0.0.1:11434"):
                if _canonical(name) in {_canonical(n) for n in names}:
                    _unload("http://127.0.0.1:11434", name)
        return f"Requested unloading of the {role} model."
    match = re.fullmatch(r"/model(?:\s+use)?\s+(auto|fast|heavy|gemma|reasoning|qwen|code)", q)
    if not match:
        match = re.fullmatch(r"(?:use|switch to) (?:the )?(fast|heavy|gemma|reasoning|qwen|code|automatic) model[.!]?", q)
    if match:
        if not routing_enabled():
            return "Model routing is disabled for this session."
        role = {"gemma": "heavy", "qwen": "reasoning"}.get(match.group(1), match.group(1))
        role = "auto" if role == "automatic" else role
        if role != "auto" and role not in model_roles():
            return f"The {role} model is not configured."
        _override = None if role == "auto" else role
        return "Automatic model routing enabled." if _override is None else f"Using the {role} model."
    return None


@contextmanager
def model_turn(text):
    if not routing_enabled():
        yield
        return
    roles = model_roles()
    category = _category(text)
    role = _override or choose_role(text)
    with _lock:
        count, when = _recent_failures.get(category, (0, 0))
        if _override is None and role == "fast" and count >= 2 and time.monotonic() - when < FAILURE_WINDOW_SECONDS:
            role = "heavy"
    token = _turn_model.set((role, roles[role]))
    category_token = _turn_category.set(category)
    try:
        yield
    finally:
        _turn_category.reset(category_token)
        _turn_model.reset(token)


def current_chat_model(default):
    selected = _turn_model.get() if routing_enabled() else None
    return selected[1] if selected else default


def prepare_chat(payload):
    """Keep Qwen's optional thinking output off unless explicitly requested."""
    payload = dict(payload)
    if payload.get("model", "").rsplit("/", 1)[-1].casefold().startswith("qwen3"):
        payload["think"] = os.environ.get("SHWAN_QWEN_THINK", "off").casefold() in (
            "on", "1", "true"
        )
    return payload


def escalate_to_heavy():
    selected = _turn_model.get()
    roles = model_roles()
    if not selected or selected[0] != "fast" or "heavy" not in roles:
        return False
    _turn_model.set(("heavy", roles["heavy"]))
    return True


def _canonical(name):
    last = name.rsplit("/", 1)[-1]
    return name if ":" in last else name + ":latest"


def _control(base_url, endpoint, payload=None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        base_url.rstrip("/") + endpoint, data=data,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def _running(base_url):
    data = _control(base_url, "/api/ps")
    return [item.get("model") or item.get("name") for item in data.get("models", [])
            if item.get("model") or item.get("name")]


def _unload(base_url, name):
    _control(base_url, "/api/generate", {
        "model": name, "keep_alive": 0, "stream": False,
    })
    deadline = time.monotonic() + 30
    while any(_canonical(m) == _canonical(name) for m in _running(base_url)):
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Ollama did not unload {name}; next model was not started.")
        time.sleep(0.2)


def managed_request(base_url, model, send):
    """Serialize SHWAN requests and unload other configured models first."""
    global _last_model
    if not routing_enabled():
        return send()
    configured = {_canonical(m) for m in model_roles().values()}
    configured.add(_canonical(os.environ.get("SHWAN_EMBED_MODEL", "nomic-embed-text")))
    configured.add(_canonical(model))
    with _lock:
        for loaded in _running(base_url):
            if _canonical(loaded) in configured and _canonical(loaded) != _canonical(model):
                print(f"[SHWAN unloading model: {loaded}]")
                _unload(base_url, loaded)
        if _last_model != model:
            print(f"[SHWAN using model: {model}]")
            _last_model = model
        return send()
