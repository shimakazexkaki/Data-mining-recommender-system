"""llm_client: the one way every script in this project calls an LLM.

Works with any server that speaks the OpenAI /chat/completions format:
  Ollama on your own computer  --base-url http://localhost:11434/v1                                (no key)
  OpenAI                       --base-url https://api.openai.com/v1                                  key in OPENAI_API_KEY
  Google Gemini                --base-url https://generativelanguage.googleapis.com/v1beta/openai    key in GEMINI_API_KEY
  vLLM, OpenRouter, Groq       their own /v1 address
Every call uses temperature 0 and a fixed seed and asks for a JSON answer, so methods differ only in their prompt.
Rate limits and server errors are retried with growing waits. If a server rejects one of the optional parameters
(some do not accept seed or response_format), that parameter is dropped and the call is repeated, instead of failing.
reasoning_effort (OpenAI reasoning models such as gpt-6-luna; "none" = answer without thinking) is sent only when it is
given, and it is never dropped: if the server refuses it, the call fails, because a model that quietly thinks would
change both the answers and the bill.
The API key is read from an environment variable and never written anywhere.
"""
import os
import random
import time

import requests

RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 529}


class LLMError(Exception):
    pass


class ChatClient:
    def __init__(self, base_url, model, api_key_env=None, timeout=300, json_mode=True, max_retries=6, seed=2026,
                 reasoning_effort=None):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.headers = {"Content-Type": "application/json"}
        if api_key_env:
            key = os.environ.get(api_key_env)
            if not key:
                raise LLMError(f"environment variable {api_key_env} is empty: put your API key there first")
            self.headers["Authorization"] = f"Bearer {key}"
        self.timeout, self.max_retries = timeout, max_retries
        self.opts = {"temperature": 0, "seed": seed}
        if json_mode:
            self.opts["response_format"] = {"type": "json_object"}
        if reasoning_effort:  # not in _adapt's list on purpose: a refusal must stop the run
            self.opts["reasoning_effort"] = reasoning_effort
        self.max_tokens_key = "max_tokens"
        self.dropped = []  # parameters the server refused, reported at the end of a run

    def _adapt(self, err):
        """Called on HTTP 400: if the error names a parameter we can live without, drop it and retry."""
        e = err.lower()
        if self.max_tokens_key == "max_tokens" and "max_completion_tokens" in e:
            self.max_tokens_key = "max_completion_tokens"
            self.dropped.append("max_tokens (renamed max_completion_tokens)")
            return True
        for p in ("response_format", "seed", "temperature"):
            if p in e and p in self.opts:
                self.opts.pop(p)
                self.dropped.append(p)
                return True
        return False

    def chat(self, messages, max_tokens=400):
        err, status = None, None
        for attempt in range(self.max_retries + 1):
            body = {"model": self.model, "messages": messages, self.max_tokens_key: max_tokens, **self.opts}
            t0 = time.time()
            try:
                r = requests.post(self.url, headers=self.headers, json=body, timeout=self.timeout)
                status = r.status_code
            except requests.RequestException as e:
                status, err = None, f"{type(e).__name__}: {e}"
            else:
                if status == 200:
                    d = r.json()
                    ch = d["choices"][0]
                    return {"text": ch["message"].get("content") or "", "usage": d.get("usage"),
                            "latency_s": round(time.time() - t0, 2), "model_reported": d.get("model"),
                            "finish_reason": ch.get("finish_reason")}
                err = r.text[:500]
                if status == 400 and self._adapt(err):
                    continue
                if status in (401, 403):
                    raise LLMError(f"HTTP {status}: the API key was refused. {err}")
                if status == 404:
                    raise LLMError(f"HTTP 404: wrong --base-url, or the model is not available "
                                   f"(for Ollama run: ollama pull {self.model}). {err}")
                if status not in RETRY_STATUS:
                    raise LLMError(f"HTTP {status}: {err}")
            if attempt == self.max_retries:
                break
            time.sleep(min(60, 2 ** attempt) + random.random())
        raise LLMError(f"gave up after {self.max_retries + 1} tries; last error: {status} {err}")
