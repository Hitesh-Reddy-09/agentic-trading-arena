from __future__ import annotations

import asyncio
import hashlib
import time
from dataclasses import dataclass, field
from typing import Any, Protocol
from uuid import uuid4

from pydantic import BaseModel

from trading_swarm.domain.models import TeamState, TeamStatus


@dataclass
class LLMRequest:
    team: TeamState
    tick_id: int
    agent_role: str
    model: str
    messages: list[dict[str, str]]
    max_tokens: int = 1024
    temperature: float = 0.2
    response_format: dict[str, Any] | None = None


@dataclass
class LLMResponse:
    content: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: int = 0
    used_fallback: bool = False
    provider: str = "openrouter"


@dataclass
class LLMCallRecord:
    id: str = field(default_factory=lambda: str(uuid4()))
    team_id: str = ""
    tick_id: int = 0
    agent_role: str = ""
    provider: str = "openrouter"
    requested_model: str = ""
    actual_model: str = ""
    used_fallback: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: int = 0
    status: str = "OK"
    payload_hash: str = ""


class LLMBackendError(RuntimeError):
    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class LLMBudgetExceededError(RuntimeError):
    """Raised when a team exceeds its configured OpenRouter USD cap and no free fallback exists."""


class LLMBackend(Protocol):
    async def complete(self, request: LLMRequest) -> LLMResponse: ...


class OpenRouterHTTPBackend:
    """Real OpenRouter Chat Completions backend."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://openrouter.ai/api/v1",
        app_name: str = "trading-swarm-arena",
        timeout_seconds: float = 30.0,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.app_name = app_name
        self.timeout_seconds = timeout_seconds

    async def complete(self, request: LLMRequest) -> LLMResponse:
        if not self.api_key:
            raise LLMBackendError("OPENROUTER_API_KEY is not configured", status_code=401)
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "X-Title": self.app_name,
        }
        body: dict[str, Any] = {
            "model": request.model,
            "messages": request.messages,
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
        }
        if request.response_format:
            body["response_format"] = request.response_format

        start = time.monotonic()
        try:
            import httpx  # type: ignore[import-not-found]
        except ImportError as exc:
            raise LLMBackendError("Install `httpx` to call the live OpenRouter API") from exc
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            resp = await client.post(
                f"{self.base_url}/chat/completions", headers=headers, json=body
            )
        latency_ms = int((time.monotonic() - start) * 1000)

        if resp.status_code >= 400:
            raise LLMBackendError(
                f"OpenRouter HTTP {resp.status_code}: {resp.text[:240]}",
                status_code=resp.status_code,
            )

        return _build_openrouter_response(resp.json(), request.model, latency_ms)


def _extract_message_content(data: dict[str, Any], provider: str) -> str:
    choices = data.get("choices") or []
    if not choices:
        raise LLMBackendError(f"{provider} returned no choices", status_code=502)
    message = choices[0].get("message") or {}
    content = message.get("content")
    if isinstance(content, list):
        parts = [
            str(part.get("text", ""))
            for part in content
            if isinstance(part, dict) and part.get("text")
        ]
        content = "\n".join(parts)
    if not isinstance(content, str) or not content.strip():
        finish = choices[0].get("finish_reason")
        raise LLMBackendError(
            f"{provider} returned empty content (finish_reason={finish})",
            status_code=502,
        )
    return content


def _extract_json_text(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def _build_openrouter_response(data: dict[str, Any], request_model: str, latency_ms: int) -> LLMResponse:
    usage = data.get("usage") or {}
    content = _extract_message_content(data, "OpenRouter")
    return LLMResponse(
        content=content,
        model=data.get("model", request_model),
        prompt_tokens=int(usage.get("prompt_tokens", 0)),
        completion_tokens=int(usage.get("completion_tokens", 0)),
        cost_usd=float(usage.get("cost", 0.0) or 0.0),
        latency_ms=latency_ms,
        provider="openrouter",
    )


class GroqHTTPBackend:
    """Groq free-tier OpenAI-compatible Chat Completions fallback backend."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://api.groq.com/openai/v1",
        timeout_seconds: float = 30.0,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    async def complete(self, request: LLMRequest) -> LLMResponse:
        if not self.api_key:
            raise LLMBackendError("GROQ_API_KEY is not configured", status_code=401)
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        body: dict[str, Any] = {
            "model": request.model,
            "messages": request.messages,
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
        }
        if request.response_format:
            body["response_format"] = request.response_format

        start = time.monotonic()
        try:
            import httpx  # type: ignore[import-not-found]
        except ImportError as exc:
            raise LLMBackendError("Install `httpx` to call the live Groq API") from exc
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            resp = await client.post(
                f"{self.base_url}/chat/completions", headers=headers, json=body
            )
        latency_ms = int((time.monotonic() - start) * 1000)

        if resp.status_code >= 400:
            raise LLMBackendError(
                f"Groq HTTP {resp.status_code}: {resp.text[:240]}",
                status_code=resp.status_code,
            )

        data = resp.json()
        usage = data.get("usage") or {}
        content = _extract_message_content(data, "Groq")
        return LLMResponse(
            content=content,
            model=data.get("model", request.model),
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            cost_usd=0.0,  # Free tier
            latency_ms=latency_ms,
            provider="groq",
        )


def fence_untrusted_data(label: str, raw_text: str) -> str:
    """Wrap external market/news text to mitigate prompt injection."""
    return f"<UNTRUSTED_DATA source=\"{label}\">\n{raw_text}\n</UNTRUSTED_DATA>"


class OpenRouterGateway:
    """Rate-limited, budget-enforced OpenRouter gateway with Groq free-tier fallback."""

    def __init__(
        self,
        *,
        backend: LLMBackend,
        fallback_backend: LLMBackend | None = None,
        groq_fallback_models: list[str] | None = None,
        max_global_concurrency: int = 16,
        max_team_concurrency: int = 4,
    ) -> None:
        self.backend = backend
        self.fallback_backend = fallback_backend
        self.groq_fallback_models = groq_fallback_models or [
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
        ]
        self._global_sem = asyncio.Semaphore(max_global_concurrency)
        self._max_team_concurrency = max_team_concurrency
        self._team_sems: dict[str, asyncio.Semaphore] = {}
        self.audit_log: list[LLMCallRecord] = []

    def _team_sem(self, team_id: str) -> asyncio.Semaphore:
        if team_id not in self._team_sems:
            self._team_sems[team_id] = asyncio.Semaphore(self._max_team_concurrency)
        return self._team_sems[team_id]

    async def complete(self, request: LLMRequest) -> LLMResponse:
        team = request.team
        policy = team.config.llm_policy
        payload_hash = hashlib.sha256(str(request.messages).encode()).hexdigest()[:16]
        budget_exhausted = team.llm_spend_usd >= policy.max_cost_usd_total

        if budget_exhausted and self.fallback_backend is None:
            team.status = TeamStatus.HOLD_ONLY
            raise LLMBudgetExceededError(
                f"Team {team.config.team_id} reached USD cap ${policy.max_cost_usd_total:.2f}"
            )

        attempts: list[tuple[str, LLMBackend, str, bool]] = []
        if not budget_exhausted:
            openrouter_models = [request.model] + [
                m for m in policy.fallback_chain if m != request.model
            ]
            for idx, model in enumerate(openrouter_models):
                attempts.append(("openrouter", self.backend, model, idx > 0))

        # Append Groq free-tier fallback models when OpenRouter hits limits or budget cap
        if self.fallback_backend is not None:
            for model in self.groq_fallback_models:
                attempts.append(("groq", self.fallback_backend, model, True))

        last_err: Exception | None = None
        async with self._global_sem, self._team_sem(team.config.team_id):
            for provider_name, target_backend, model, used_fallback in attempts:
                attempt_req = LLMRequest(
                    team=team,
                    tick_id=request.tick_id,
                    agent_role=request.agent_role,
                    model=model,
                    messages=request.messages,
                    max_tokens=request.max_tokens,
                    temperature=request.temperature,
                    response_format=request.response_format,
                )
                try:
                    resp = await target_backend.complete(attempt_req)
                    resp.used_fallback = used_fallback
                    resp.provider = provider_name
                    team.llm_spend_usd += resp.cost_usd
                    team.llm_tokens_used += resp.prompt_tokens + resp.completion_tokens
                    if used_fallback:
                        team.used_fallback_count += 1
                    if (
                        team.llm_spend_usd >= policy.max_cost_usd_total
                        and self.fallback_backend is None
                    ):
                        team.status = TeamStatus.HOLD_ONLY

                    self.audit_log.append(
                        LLMCallRecord(
                            team_id=team.config.team_id,
                            tick_id=request.tick_id,
                            agent_role=request.agent_role,
                            provider=provider_name,
                            requested_model=request.model,
                            actual_model=resp.model,
                            used_fallback=used_fallback,
                            prompt_tokens=resp.prompt_tokens,
                            completion_tokens=resp.completion_tokens,
                            cost_usd=resp.cost_usd,
                            latency_ms=resp.latency_ms,
                            status="OK",
                            payload_hash=payload_hash,
                        )
                    )
                    return resp
                except (LLMBackendError, TimeoutError, asyncio.TimeoutError) as exc:
                    last_err = exc
                    self.audit_log.append(
                        LLMCallRecord(
                            team_id=team.config.team_id,
                            tick_id=request.tick_id,
                            agent_role=request.agent_role,
                            provider=provider_name,
                            requested_model=request.model,
                            actual_model=model,
                            used_fallback=used_fallback,
                            status="ERROR",
                            payload_hash=payload_hash,
                        )
                    )

        raise LLMBackendError(f"All models (including fallback) failed for {request.agent_role}: {last_err}")

    async def complete_structured(
        self,
        *,
        request: LLMRequest,
        schema: type[BaseModel],
        max_repairs: int = 2,
    ) -> BaseModel:
        """Validate LLM JSON response against Pydantic schema with bounded auto-repair."""
        messages = list(request.messages)
        last_err: Exception | None = None
        for _ in range(max_repairs + 1):
            resp = await self.complete(
                LLMRequest(
                    team=request.team,
                    tick_id=request.tick_id,
                    agent_role=request.agent_role,
                    model=request.model,
                    messages=messages,
                    max_tokens=request.max_tokens,
                    temperature=request.temperature,
                    response_format={"type": "json_object"},
                )
            )
            raw_content = resp.content if isinstance(resp.content, str) else ""
            if not raw_content.strip():
                last_err = ValueError("Model returned empty content")
                messages.append(
                    {
                        "role": "user",
                        "content": "Your previous reply was empty. Reply with a valid JSON object only.",
                    }
                )
                continue
            try:
                cleaned = _extract_json_text(raw_content)
                return schema.model_validate_json(cleaned)
            except Exception as exc:
                last_err = exc
                messages.append({"role": "assistant", "content": raw_content})
                messages.append(
                    {
                        "role": "user",
                        "content": f"Schema validation failed: {exc}. Reply with valid JSON only.",
                    }
                )
        raise ValueError(f"Structured output failed after {max_repairs} repairs: {last_err}")
