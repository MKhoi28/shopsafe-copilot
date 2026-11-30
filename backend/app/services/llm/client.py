"""One OpenAI-compatible chat client (Groq, local Ollama, HF router...). Raises LLMError with a `kind` the chain understands."""
import httpx

from app.services.llm.errors import LLMError  # noqa: F401  (re-exported)


class OpenAICompatClient:
    def __init__(self, name: str, base_url: str, api_key: str, model: str, *, reasoning_effort: str | None = None,
                 max_tokens: int = 1200, http: httpx.AsyncClient | None = None) -> None:
        self.name, self.model = name, model
        self.base_url = base_url.rstrip("/")
        self.api_key, self.reasoning_effort, self.max_tokens = api_key, reasoning_effort, max_tokens
        self._http = http or httpx.AsyncClient()
        self._json_mode = True                # switched off for good if the provider rejects response_format

    def _body(self, system: str, user: str) -> dict:
        body: dict = {
            "model": self.model, "temperature": 0.3, "max_tokens": self.max_tokens,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        if self._json_mode:
            body["response_format"] = {"type": "json_object"}
        if self.reasoning_effort and "gpt-oss" in self.model:
            body["reasoning_effort"] = self.reasoning_effort
        return body

    async def chat(self, system: str, user: str, timeout: float) -> str:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        resp = None
        for _ in range(2):                    # 2nd pass only after dropping response_format
            try:
                resp = await self._http.post(f"{self.base_url}/chat/completions", headers=headers,
                                             json=self._body(system, user), timeout=timeout)
            except httpx.TimeoutException as exc:
                raise LLMError("timeout", str(exc)) from exc
            except httpx.HTTPError as exc:
                raise LLMError("network", str(exc)) from exc
            if resp.status_code == 400 and self._json_mode and "response_format" in resp.text:
                self._json_mode = False
                continue
            break

        code = resp.status_code
        if code == 429:
            ra = resp.headers.get("retry-after")
            raise LLMError("rate_limit", resp.text[:200], float(ra) if ra and ra.replace(".", "", 1).isdigit() else None)
        if code in (401, 403):
            raise LLMError("auth", resp.text[:200])
        if code >= 500:
            raise LLMError("server", f"HTTP {code}")
        if code != 200:
            raise LLMError("bad_request", f"HTTP {code}: {resp.text[:200]}")
        try:
            text = resp.json()["choices"][0]["message"]["content"] or ""
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMError("bad_output", "unexpected response shape") from exc
        if not text.strip():
            raise LLMError("bad_output", "empty content (token budget spent on reasoning?)")
        return text

    async def aclose(self) -> None:
        await self._http.aclose()
