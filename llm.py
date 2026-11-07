"""Pluggable LLM providers.

Every provider exposes the same tiny interface the agents use:

    client.messages.create(model=..., max_tokens=..., system=..., messages=[{"role": "user", "content": ...}])
    -> object with .content = [block with .type == "text" and .text]

so agents.py does not care which provider is behind it.

Providers (LLM_PROVIDER in .env):
- gemini    : Google Gemini API (free tier available, key from https://aistudio.google.com/apikey)
- anthropic : Claude API (paid, key from https://platform.claude.com)

Backups (BACKUP_PROVIDERS, tried in order when every Gemini model is out of quota, overloaded or failing):
- grok       : xAI Grok (paid credits, https://console.x.ai)                    XAI_API_KEY, XAI_CHAT_MODEL
- groq       : Groq (free tier, https://console.groq.com)                       GROQ_API_KEY, GROQ_MODEL
- cerebras   : Cerebras (free tier, https://cloud.cerebras.ai)                  CEREBRAS_API_KEY, CEREBRAS_MODEL
- mistral    : Mistral (free Experiment plan, https://console.mistral.ai)       MISTRAL_API_KEY, MISTRAL_MODEL
- github     : GitHub Models (free, https://github.com/marketplace/models)      GITHUB_MODELS_TOKEN, GITHUB_MODEL
- openrouter : OpenRouter ":free" models (https://openrouter.ai)                OPENROUTER_API_KEY, OPENROUTER_MODEL
All speak the OpenAI chat-completions format. A backup without a key is skipped.

A provider that fails (quota, rate limit, outage) "rests" for AI_REST_SECONDS (or its own "retry after"):
calls skip it instantly instead of spending a request that will fail. When every provider rests,
`ChainClient.available()` is False and the bot skips the meeting instead of holding a doomed one.
"""
import threading
import re
import time
from types import SimpleNamespace

import requests

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"


def _reply(text: str, model: str = None):
    return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], model=model)


class GeminiClient:
    """Minimal Gemini REST client (no SDK needed). The API key goes in a header, never in the URL."""

    def __init__(self, api_key: str, timeout: int = 90, max_retries: int = 1, fallbacks=()):
        if not api_key:
            raise SystemExit("GEMINI_API_KEY is missing in .env (free key: https://aistudio.google.com/apikey)")
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max_retries
        self.fallbacks = [m for m in fallbacks if m]
        self.messages = self  # so agents can call client.messages.create(...)

    def _headers(self):
        return {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}

    def create(self, model, max_tokens, system, messages):
        """Try `model`, then each fallback model, when a model is overloaded, out of quota or too slow."""
        chain = list(dict.fromkeys([model, *self.fallbacks]))
        errors = []
        for m in chain:
            try:
                return self._create_one(m, max_tokens, system, messages)
            except _Unavailable as exc:
                errors.append(f"{m}: {exc}")
        raise RuntimeError("all Gemini models unavailable -> " + " | ".join(errors))

    def _create_one(self, model, max_tokens, system, messages):
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user" if m["role"] == "user" else "model", "parts": [{"text": m["content"]}]}
                         for m in messages],
            "generationConfig": {
                # Gemini "thinking" models spend output tokens on reasoning before the answer,
                # so give generous room or the JSON gets cut off.
                "maxOutputTokens": max(max_tokens * 4, 8192),
                "responseMimeType": "application/json",
                "temperature": 0.4,
            },
        }
        url = f"{GEMINI_BASE}/models/{model}:generateContent"
        for attempt in range(self.max_retries + 1):
            try:
                r = requests.post(url, json=body, headers=self._headers(), timeout=self.timeout)
            except requests.Timeout:
                raise _Unavailable(f"no answer within {self.timeout}s")
            if r.status_code in (500, 503) and attempt < self.max_retries:
                time.sleep(5)  # brief overload: one short retry, then move on to a fallback model
                continue
            break
        if r.status_code in (429, 500, 503):  # overloaded or out of quota: worth trying another model
            raise _Unavailable(f"HTTP {r.status_code}: {_error_text(r)[:150]}")
        if r.status_code == 404:  # model retired or not offered to this key
            raise _Unavailable(f"HTTP 404: {_error_text(r)[:150]}")
        if r.status_code != 200:
            raise RuntimeError(f"Gemini HTTP {r.status_code}: {_error_text(r)}")
        data = r.json()
        cands = data.get("candidates") or []
        if not cands:
            raise RuntimeError(f"Gemini returned no answer: {data.get('promptFeedback') or data}")
        cand = cands[0]
        text = "".join(p.get("text", "") for p in (cand.get("content") or {}).get("parts", []) if not p.get("thought"))
        if not text:
            raise _Unavailable(f"empty answer (finishReason={cand.get('finishReason')})")
        return _reply(text, model)

    def list_models(self):
        out, token = [], None
        while True:
            params = {"pageSize": 100, **({"pageToken": token} if token else {})}
            r = requests.get(f"{GEMINI_BASE}/models", params=params, headers=self._headers(), timeout=30)
            if r.status_code != 200:
                raise RuntimeError(f"Gemini HTTP {r.status_code}: {_error_text(r)}")
            data = r.json()
            out += [m["name"].removeprefix("models/") for m in data.get("models", [])
                    if "generateContent" in m.get("supportedGenerationMethods", [])]
            token = data.get("nextPageToken")
            if not token:
                return out


class OpenAICompatClient:
    """Chat-completions client for OpenAI-compatible APIs (Grok, Groq, Cerebras, Mistral, GitHub Models,
    OpenRouter). The key goes in a header.

    `model` may be a comma-separated list: each model has its own rate limit on free tiers, so when one
    is rate limited the next is tried. A short "try again in Ns" (<= MAX_WAIT seconds) is waited out once."""

    MAX_WAIT = 20

    def __init__(self, name: str, base_url: str, api_key: str, model: str, timeout: int = 90, post=None, sleep=None):
        self.name, self.base_url, self.api_key = name, base_url.rstrip("/"), api_key
        self.models = [m.strip() for m in str(model).split(",") if m.strip()]
        self.model = self.models[0] if self.models else ""
        self.timeout = timeout
        self._post = post or requests.post
        self._sleep = sleep or time.sleep
        self.no_json_mode = set()
        self.messages = self

    LONG_WAIT = 60  # when every model is rate limited, wait this long at most for the first one to free up

    def create(self, model, max_tokens, system, messages):
        """`model` (a Gemini name) is ignored: this backup uses its own configured model(s)."""
        errors, soonest = [], None
        for m in self.models:
            try:
                return self._create_one(m, max_tokens, system, messages)
            except _Unavailable as exc:
                errors.append(str(exc))
                ra = getattr(exc, "retry_after", None)
                if ra is not None and (soonest is None or ra < soonest[1]):
                    soonest = (m, ra)
        if soonest and soonest[1] <= self.LONG_WAIT:  # all busy: free-tier limits reset each minute
            self._sleep(soonest[1] + 0.5)
            try:
                return self._create_one(soonest[0], max_tokens, system, messages)
            except _Unavailable as exc:
                errors.append(str(exc))
        raise _Unavailable(" | ".join(errors) or f"{self.name}: no model configured")

    @staticmethod
    def _retry_after(r):
        try:
            if r.headers.get("retry-after"):
                return float(r.headers["retry-after"])
        except (AttributeError, TypeError, ValueError):
            pass
        m = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", r.text or "")
        return (int(m.group(1) or 0) * 60 + float(m.group(2))) if m else None

    def _create_one(self, model, max_tokens, system, messages):
        body = {"model": model, "temperature": 0.4, "max_tokens": max(max_tokens * 3, 4096),
                "messages": [{"role": "system", "content": system}] +
                            [{"role": m["role"], "content": m["content"]} for m in messages]}
        waited = False
        for attempt in range(3):
            if model in self.no_json_mode:
                body.pop("response_format", None)
            else:
                body["response_format"] = {"type": "json_object"}
            try:
                r = self._post(f"{self.base_url}/chat/completions", json=body, timeout=self.timeout,
                               headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"})
            except requests.RequestException as exc:  # never echo the request (it carries the key)
                raise _Unavailable(f"{self.name} unreachable ({type(exc).__name__})")
            if r.status_code == 400 and model not in self.no_json_mode and "response_format" in r.text:
                self.no_json_mode.add(model)  # no JSON mode on this model: plain text (prompts demand JSON anyway)
                continue
            if r.status_code == 429 and not waited:
                wait = self._retry_after(r)
                if wait is not None and wait <= self.MAX_WAIT:
                    waited = True
                    self._sleep(wait + 0.5)
                    continue
            break
        if r.status_code in (401, 403):
            raise _Unavailable(f"{self.name} rejected the API key (HTTP {r.status_code})")
        if r.status_code == 429:
            exc = _Unavailable(f"{self.name} {model} rate limited: {_error_text(r)[:120]}")
            exc.retry_after = self._retry_after(r)
            raise exc
        if r.status_code in (404, 500, 502, 503, 504):
            raise _Unavailable(f"{self.name} HTTP {r.status_code}: {_error_text(r)[:150]}")
        if r.status_code != 200:
            raise _Unavailable(f"{self.name} HTTP {r.status_code}: {_error_text(r)[:150]}")
        try:
            choice = (r.json().get("choices") or [{}])[0]
        except (ValueError, AttributeError):  # a 200 that is not an AI answer (service moved, placeholder page)
            raise _Unavailable(f"{self.name} answered with something that is not an AI reply: {r.text[:60]!r}")
        text = ((choice.get("message") or {}).get("content") or "").strip()
        if not text:
            raise _Unavailable(f"{self.name} returned an empty answer")
        return _reply(text, f"{self.name}:{model}")

    def list_models(self):
        r = requests.get(f"{self.base_url}/models", timeout=30, headers={"Authorization": f"Bearer {self.api_key}"})
        if r.status_code != 200:
            raise RuntimeError(f"{self.name} HTTP {r.status_code}: {_error_text(r)}")
        return [m.get("id") for m in r.json().get("data", [])]


# provider -> unix time until which it is skipped. Shared by every ChainClient, so when the analysts' chain
# finds Groq exhausted, the Judge's chain skips it too (backups are keyed by name: one key, one quota).
_RESTING = {}
_REST_LOCK = threading.Lock()


def reset_resting():
    with _REST_LOCK:
        _RESTING.clear()


class AllResting(RuntimeError):
    """Every AI provider failed recently and is resting: nothing was sent."""


class ChainClient:
    """Primary client first; when it fails (quota, overload, outage), each backup provider in turn.
    A provider that failed rests for `rest_seconds` (or its "retry after", if longer) and is skipped meanwhile."""

    def __init__(self, primary, backups, rest_seconds=180, clock=None):
        self.primary, self.backups = primary, list(backups)
        self.rest_seconds = rest_seconds
        self._clock = clock or time.time
        self.messages = self

    def _key(self, client):
        # Gemini chains differ per model list (analysts vs Judge: separate quotas), backups share one key
        return getattr(client, "name", None) and f"backup:{client.name}" or f"primary:{id(client)}"

    def _clients(self):
        return [self.primary, *self.backups]

    def resting_until(self):
        """None if some provider can be tried now, else the time the first one wakes up."""
        now = self._clock()
        with _REST_LOCK:
            until = [_RESTING.get(self._key(c), 0) for c in self._clients()]
        return None if any(u <= now for u in until) else min(until)

    def available(self):
        return self.resting_until() is None

    def create(self, model, max_tokens, system, messages):
        errors, tried = [], 0
        for client in self._clients():
            key = self._key(client)
            with _REST_LOCK:
                if _RESTING.get(key, 0) > self._clock():
                    continue
            tried += 1
            try:
                return client.create(model=model, max_tokens=max_tokens, system=system, messages=messages)
            except Exception as exc:
                errors.append(str(exc)[:220])
                rest = max(self.rest_seconds, getattr(exc, "retry_after", None) or 0)
                with _REST_LOCK:
                    _RESTING[key] = self._clock() + rest
        if not tried:
            wake = self.resting_until()
            raise AllResting("every AI provider is resting after quota/rate-limit errors"
                             + (f" (next try {time.strftime('%H:%M', time.localtime(wake))})" if wake else ""))
        raise RuntimeError("every AI provider failed -> " + " || ".join(errors))

    def list_models(self):
        return self.primary.list_models() if hasattr(self.primary, "list_models") else []


def backup_clients(cfg):
    """Configured backups in BACKUP_PROVIDERS order; providers without a key are skipped."""
    known = {
        "grok": lambda: cfg.xai_api_key and OpenAICompatClient("grok", "https://api.x.ai/v1", cfg.xai_api_key, cfg.xai_chat_model),
        "groq": lambda: cfg.groq_api_key and OpenAICompatClient("groq", "https://api.groq.com/openai/v1", cfg.groq_api_key, cfg.groq_model),
        "cerebras": lambda: cfg.cerebras_api_key and OpenAICompatClient(
            "cerebras", "https://api.cerebras.ai/v1", cfg.cerebras_api_key, cfg.cerebras_model),
        "mistral": lambda: cfg.mistral_api_key and OpenAICompatClient(
            "mistral", "https://api.mistral.ai/v1", cfg.mistral_api_key, cfg.mistral_model),
        "github": lambda: cfg.github_models_token and OpenAICompatClient(
            "github", "https://models.github.ai/inference", cfg.github_models_token, cfg.github_model),
        "openrouter": lambda: cfg.openrouter_api_key and OpenAICompatClient(
            "openrouter", "https://openrouter.ai/api/v1", cfg.openrouter_api_key, cfg.openrouter_model),
    }
    out = []
    for name in cfg.backup_providers:
        maker = known.get(name)
        client = maker() if maker else None
        if client:
            out.append(client)
    return out


class _Unavailable(Exception):
    """This model can't answer right now (overloaded, quota, timeout, retired): try the next one."""


def _error_text(r):
    try:
        return r.json()["error"]["message"][:400]
    except Exception:
        return r.text[:400]


def make_client(cfg, fallbacks=None):
    provider = cfg.llm_provider
    if provider == "gemini":
        gemini = GeminiClient(cfg.gemini_api_key, fallbacks=cfg.fallback_models if fallbacks is None else fallbacks)
        backups = backup_clients(cfg)
        return ChainClient(gemini, backups, rest_seconds=getattr(cfg, "ai_rest_seconds", 180))
    if provider == "anthropic":
        import anthropic
        return anthropic.Anthropic(api_key=cfg.anthropic_api_key or None)
    raise SystemExit("LLM_PROVIDER must be gemini or anthropic")


def check_llm(cfg):
    """Quick connection test: lists usable models and runs one tiny JSON call per configured model."""
    backups = backup_clients(cfg) if cfg.llm_provider == "gemini" else []
    print(f"Provider: {cfg.llm_provider} | analyst model: {cfg.analyst_model} | judge model: {cfg.judge_model}"
          f" | fallbacks: {', '.join(cfg.fallback_models) or 'none'}"
          f" | backups: {', '.join(f'{b.name} ({b.model})' for b in backups) or 'none (add a key, see .env.example)'}")
    for b in backups:  # test each backup directly, so a bad key shows up now and not during a meeting
        try:
            msg = b.create(model=None, max_tokens=50, system='Reply with JSON {"ok": true}.',
                           messages=[{"role": "user", "content": "ping"}])
            print(f"OK   backup {b.name}:{b.model}: {msg.content[0].text.strip()[:80]}")
        except Exception as exc:
            print(f"FAIL backup {b.name}:{b.model}: {exc}")
    client = make_client(cfg)
    if hasattr(client, "list_models"):
        try:
            names = client.list_models()
            print(f"Models your key can use ({len(names)}):")
            for n in names:
                print("  ", n)
        except Exception as exc:
            print("Could not list models:", exc)
    ok = True
    for model in dict.fromkeys([cfg.analyst_model, cfg.judge_model]):
        try:
            msg = client.messages.create(model=model, max_tokens=50, system='Reply with JSON {"ok": true}.',
                                         messages=[{"role": "user", "content": "ping"}])
            print(f"OK   {model}: {msg.content[0].text.strip()[:80]}")
        except Exception as exc:
            ok = False
            print(f"FAIL {model}: {exc}")
    return ok
