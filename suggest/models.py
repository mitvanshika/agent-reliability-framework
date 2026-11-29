"""
Models for the fix suggester's THINKING step only: a chain of providers, used in order.
When one says its daily quota is used up, the rest of the run continues on the next.

    client = chain_client()          # Groq (GROQ_API_KEY), then Gemini (GEMINI_API_KEY) if set
    client.chat.completions.create(model=..., messages=..., tools=..., ...)
    client.used                      # which provider/model answered each call

Why switching is fine here and NOWHERE ELSE: this step only proposes ideas, and every idea is
then tested the same way, so which model had the idea doesn't change the result. The TEST
(re-running the system and judging it) never switches model: a test compares with the baseline,
and a different model there would change two things at once. Each suggestion records the
model(s) that wrote it.

Different providers only. Rotating several accounts of the same provider to get around its
limits is against its terms, so the chain holds one entry per provider.
"""

import json
import os
import time
from types import SimpleNamespace

import requests

PROVIDERS = [
    {"name": "groq", "key": "GROQ_API_KEY", "model": "openai/gpt-oss-120b"},
    {"name": "gemini", "key": "GEMINI_API_KEY", "model": "gemini-2.5-flash",
     "url": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"},
]


class QuotaUsedUp(Exception):
    """Every provider in the chain is out of quota for today."""


def is_quota_error(e):
    """A provider's daily (or monthly) quota is used up: switch provider. Per-minute limits are not this."""
    import rate_limit
    text = str(e)
    if rate_limit.is_daily_limit_error(e):
        return True
    return ("RESOURCE_EXHAUSTED" in text or "quota" in text.lower()) and "per minute" not in text.lower() \
        and "PerMinute" not in text


def _ns(x):
    """JSON -> objects with attributes, like the SDK responses (resp.choices[0].message.tool_calls)."""
    if isinstance(x, dict):
        return SimpleNamespace(**{k: _ns(v) for k, v in x.items()})
    if isinstance(x, list):
        return [_ns(v) for v in x]
    return x


class OpenAICompatible:
    """A minimal client for any provider with an OpenAI-style chat endpoint (Gemini has one).
    Plain HTTPS with the key in a header; nothing is logged."""

    def __init__(self, url, api_key, timeout=120):
        self.url, self.key, self.timeout = url, api_key, timeout
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kw):
        body = {k: v for k, v in kw.items() if v is not None}
        for attempt in range(3):
            r = requests.post(self.url, json=body, timeout=self.timeout,
                              headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"})
            if r.status_code == 429 and not is_quota_error(Exception(r.text)) and attempt < 2:
                time.sleep(20 * (attempt + 1))          # per-minute limit: wait and retry
                continue
            if r.status_code == 400 and body.get("tool_choice") == "required":
                body["tool_choice"] = "auto"            # not every provider accepts "required"
                continue
            if r.status_code >= 400:
                raise RuntimeError(f"Error code: {r.status_code} - {r.text[:500]}")
            return _ns(r.json())
        raise RuntimeError(f"Error code: {r.status_code} - {r.text[:500]}")


def _groq():
    import groq

    import rate_limit
    return groq.Groq(http_client=rate_limit.http_client("groq"), max_retries=0)


class ChainClient:
    """Same interface as one client; moves to the next provider when the current one's quota is used up.
    The conversation (OpenAI format) carries over, so a problem can finish on the next provider."""

    def __init__(self, links):
        if not links:
            raise QuotaUsedUp("no model available: set GROQ_API_KEY (and optionally GEMINI_API_KEY) in .env")
        self.links, self.i, self.used = links, 0, []
        self.chat = SimpleNamespace(completions=self)

    @property
    def current(self):
        return self.links[self.i]

    def create(self, **kw):
        while True:
            link = self.links[self.i]
            try:
                resp = link["client"].chat.completions.create(**{**kw, "model": link["model"]})
                self.used.append(f"{link['name']}:{link['model']}")
                return resp
            except Exception as e:  # noqa: BLE001
                if not is_quota_error(e):
                    raise
                if self.i + 1 >= len(self.links):
                    raise QuotaUsedUp(f"every model's quota is used up for today (last: {link['name']}): {str(e)[:200]}")
                self.i += 1
                print(f"    {link['name']} is out of quota for today: switching to {self.links[self.i]['name']} "
                      f"({self.links[self.i]['model']})", flush=True)


def chain_client(env=None):
    env = os.environ if env is None else env
    links = []
    for p in PROVIDERS:
        key = (env.get(p["key"]) or "").strip()
        if not key:
            continue
        client = _groq() if p["name"] == "groq" else OpenAICompatible(p["url"], key)
        links.append({"name": p["name"], "model": p["model"], "client": client})
    return ChainClient(links)


def describe(env=None):
    env = os.environ if env is None else env
    return [f"{p['name']} ({p['model']})" for p in PROVIDERS if (env.get(p["key"]) or "").strip()]


if __name__ == "__main__":
    print(json.dumps(describe(), indent=1))
