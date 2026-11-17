"""Client for the local OpenAI-compatible GPT endpoint, with a persistent response cache.

The API key is read from CAUSAL_AGENT_API_KEY and never written anywhere. Requests are
cached in SQLite by (model, effort, messages, extra), so re-running a step costs nothing.
Concurrency is capped (default 16) and HTTP 429/5xx are retried with backoff.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE_URL = os.environ.get("CAUSAL_AGENT_BASE_URL", "http://127.0.0.1:38317/v1")
DEFAULT_MODEL = "gpt-6.1-sol"
_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # loopback/LAN: bypass the proxy


class LLM:
    def __init__(self, cache_path: str, model: str = DEFAULT_MODEL, max_workers: int = 16):
        # cost accounting (CADO_CACHE_ONLY=1): never call the endpoint; tally the usage stored with cached answers
        self.cache_only = os.environ.get("CADO_CACHE_ONLY") == "1"
        self.key = os.environ.get("CAUSAL_AGENT_API_KEY")
        if not self.key and not self.cache_only:
            raise RuntimeError("CAUSAL_AGENT_API_KEY is not set")
        self.model, self.max_workers = model, max_workers
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        self.db = sqlite3.connect(cache_path, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, v TEXT, t REAL)")
        self.lock = threading.Lock()
        self.stats = {"calls": 0, "cached": 0, "failed": 0, "prompt_tokens": 0, "completion_tokens": 0}

    def _key(self, messages, effort, extra):
        blob = json.dumps([self.model, effort, messages, extra], sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode()).hexdigest()

    def chat(self, messages, effort: str = "low", extra: dict | None = None, retries: int = 10) -> str | None:
        k = self._key(messages, effort, extra)
        with self.lock:
            row = self.db.execute("SELECT v FROM cache WHERE k=?", (k,)).fetchone()
        if row:
            self.stats["cached"] += 1
            v = json.loads(row[0])
            if self.cache_only:
                u = v.get("usage") or {}
                with self.lock:
                    for key, x in (("cached_prompt_tokens", u.get("prompt_tokens")),
                                   ("cached_completion_tokens", u.get("completion_tokens")),
                                   ("cached_reasoning_tokens",
                                    (u.get("completion_tokens_details") or {}).get("reasoning_tokens")),
                                   ("cached_latency_s", v.get("latency_s")), ("cached_no_usage", 0 if u else 1)):
                        self.stats[key] = self.stats.get(key, 0) + (x or 0)
            return v["content"]
        if self.cache_only:
            with self.lock:
                self.stats["missing"] = self.stats.get("missing", 0) + 1
            return None
        body = {"model": self.model, "messages": messages, "reasoning_effort": effort, **(extra or {})}
        req = urllib.request.Request(BASE_URL + "/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json", "Authorization": "Bearer " + self.key})
        attempt, waited_for_quota = 0, 0.0
        while attempt < retries:
            try:
                t_req = time.time()
                d = json.load(_opener.open(req, timeout=600))
                latency = round(time.time() - t_req, 2)
                content = d["choices"][0]["message"].get("content") or ""
                u = d.get("usage") or {}
                with self.lock:
                    self.stats["_consecutive_quota"] = 0
                    self.stats["calls"] += 1
                    self.stats["prompt_tokens"] += u.get("prompt_tokens") or 0
                    self.stats["completion_tokens"] += u.get("completion_tokens") or 0
                    self.db.execute("INSERT OR REPLACE INTO cache VALUES (?,?,?)",
                                    (k, json.dumps({"content": content, "usage": u, "latency_s": latency,
                                                    "effort": effort}), time.time()))
                    self.db.commit()
                return content
            except urllib.error.HTTPError as e:
                if e.code == 429:
                    body = {}
                    try:
                        body = json.loads(e.read().decode() or "{}").get("error", {})
                    except (ValueError, AttributeError):
                        pass
                    if body.get("type") == "usage_limit_reached" and waited_for_quota < 12 * 3600:
                        # The endpoint is a proxy over several accounts: one account's limit (or upstream
                        # load) often clears on retry, so retry soon and back off only if it persists.
                        quota_errors = self.stats.get("_consecutive_quota", 0) + 1
                        with self.lock:
                            self.stats["_consecutive_quota"] = quota_errors
                            self.stats["quota_waits"] = self.stats.get("quota_waits", 0) + 1
                        pause = min(600.0, 30.0 * 2 ** min(quota_errors - 1, 5)) * (0.75 + 0.5 * random.random())
                        if quota_errors in (1, 5, 10) or quota_errors % 50 == 0:
                            print(f"[llm] usage limit reported ({quota_errors} in a row); retrying in {pause:.0f} s",
                                  flush=True)
                        time.sleep(pause)
                        waited_for_quota += pause
                        continue
                elif e.code not in (500, 502, 503, 504):
                    break
            except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError):
                pass
            time.sleep(min(120, 2 ** attempt) + random.random())
            attempt += 1
        with self.lock:
            self.stats["failed"] += 1
        return None

    def map(self, items, fn_messages, effort: str = "low", extra: dict | None = None):
        """Run chat() over items concurrently; fn_messages(item) -> messages. Returns outputs in order."""
        with ThreadPoolExecutor(self.max_workers) as ex:
            return list(ex.map(lambda it: self.chat(fn_messages(it), effort, extra), items))


def parse_json(text: str | None):
    """Extract the first JSON object or array from a model reply."""
    if not text:
        return None
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else t
        t = t.rsplit("```", 1)[0]
    for opener, closer in (("{", "}"), ("[", "]")):
        i, j = t.find(opener), t.rfind(closer)
        if i != -1 and j > i:
            try:
                return json.loads(t[i:j + 1])
            except json.JSONDecodeError:
                continue
    return None
