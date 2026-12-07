"""Anthropic client, key loading and token accounting shared by the agent, sub-agents and evaluation."""
import json, os, re, threading
from pathlib import Path

ORCHESTRATOR_MODEL = os.environ.get("COPILOT_MODEL", "claude-sonnet-5-5")
WORKER_MODEL = os.environ.get("COPILOT_WORKER_MODEL", "claude-sonnet-5-5")
JUDGE_MODEL = os.environ.get("COPILOT_JUDGE_MODEL", "claude-opus-5-5")   # a different model grades the work

_client = None
_lock = threading.Lock()
USAGE = {}  # model -> {"in": tokens, "out": tokens, "calls": n}


def _load_key():
    if os.environ.get("ANTHROPIC_API_KEY"):
        return os.environ["ANTHROPIC_API_KEY"]
    for p in [os.environ.get("ANTHROPIC_KEY_FILE"), Path.home() / ".anthropic_key", Path("anthropic_key.txt")]:
        if p and Path(p).exists():
            return Path(p).read_text().strip()
    raise RuntimeError("No Anthropic API key: set ANTHROPIC_API_KEY or ANTHROPIC_KEY_FILE")


def client():
    global _client
    if _client is None:
        import anthropic
        _client = anthropic.Anthropic(api_key=_load_key(), max_retries=4)
    return _client


def record(model, usage):
    with _lock:
        u = USAGE.setdefault(model, {"in": 0, "out": 0, "calls": 0})
        u["in"] += getattr(usage, "input_tokens", 0) or 0
        u["out"] += getattr(usage, "output_tokens", 0) or 0
        u["calls"] += 1


def reset_usage():
    USAGE.clear()


def create(model, **kw):
    msg = client().messages.create(model=model, **kw)
    record(model, msg.usage)
    return msg


def text_of(msg):
    return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")


def ask_json(model, system, content, max_tokens=1500):
    """One call that must return a JSON object; retries once if the reply doesn't parse."""
    messages = [{"role": "user", "content": content}]
    for attempt in range(2):
        msg = create(model, system=system, max_tokens=max_tokens, messages=messages)
        txt = text_of(msg)
        m = re.search(r"\{.*\}", txt, re.S)
        if m:
            try:
                return json.loads(m.group(0), strict=False)
            except json.JSONDecodeError:
                pass
        messages = messages + [{"role": "assistant", "content": txt or "(empty)"},
                               {"role": "user", "content": "Reply with only the JSON object, nothing else."}]
    raise ValueError("model did not return JSON")
