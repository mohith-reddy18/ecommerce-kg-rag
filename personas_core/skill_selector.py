"""Hardened two-step progressive skill discovery using LangChain ChatGroq tool calls."""

from __future__ import annotations

import json
import logging
import random
import re
import time
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field, field_validator

from nl2sql.langchain_groq import LangChainGroqRunner
from personas_core.registry import PersonaConfig, PersonaRegistry, get_default_persona_registry

logger = logging.getLogger(__name__)


def _emit_log(level: int, event: str, **fields: Any) -> None:
    """Lazy import avoids circular import when personas_core is imported before api package."""
    from api.observability import log_event

    log_event(logger, level, event, **fields)

MAX_TOOL_ROUNDS = 2
MAX_TOTAL_TOOL_CALLS = 4
DEFAULT_SKILL_TIMEOUT_SECONDS = 12.0
DEFAULT_SKILL_TRANSIENT_RETRIES = 2
_SAFE_SKILL_SLUG_RE = re.compile(r"^[a-z][a-z0-9_]{1,47}$")


class EmptyArgsInput(BaseModel):
    """Strict empty argument schema for parameterless tools."""

    model_config = ConfigDict(extra="forbid")


class SkillNameInput(BaseModel):
    """Strict argument schema validating requested skill identifiers."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    skill_name: str = Field(..., min_length=2, max_length=48)

    @field_validator("skill_name")
    @classmethod
    def _validate_slug(cls, v: str) -> str:
        lowered = v.lower()
        if not _SAFE_SKILL_SLUG_RE.match(lowered):
            raise ValueError("skill_name must contain only lowercase letters, digits, and underscores.")
        return lowered


@dataclass(frozen=True)
class SkillSelectionResult:
    """Outcome of role-scoped tool-calling skill discovery."""

    loaded_skills: list[str] = field(default_factory=list)
    loaded_instructions: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    fallback_used: bool = False
    failure_reason: str | None = None
    duration_ms: float = 0.0


def _is_permanent_provider_error(exc: Exception) -> bool:
    """Identify non-retryable auth/permission/4xx errors without leaking internals."""
    status = getattr(exc, "status_code", None)
    if isinstance(status, int) and 400 <= status < 500 and status != 429:
        return True
    name = type(exc).__name__.lower()
    return any(
        marker in name
        for marker in ("authentication", "permission", "notfound", "badrequest", "unprocessable")
    )


def _is_transient_provider_error(exc: Exception) -> bool:
    if _is_permanent_provider_error(exc):
        return False
    status = getattr(exc, "status_code", None)
    if status == 429 or (isinstance(status, int) and status >= 500):
        return True
    name = type(exc).__name__.lower()
    return any(
        marker in name
        for marker in ("timeout", "connection", "ratelimit", "internalserver", "apistatus")
    )


def build_role_skill_tools(
    registry: PersonaRegistry,
    persona_id: str,
) -> tuple[list[Any], dict[str, Any]]:
    """Build strictly role-scoped LangChain tools with strict Pydantic input schemas."""

    @tool(args_schema=EmptyArgsInput)
    def list_role_skills() -> str:
        """List the names and short descriptions of skills available to the active role."""
        items = registry.get_role_skills_index(persona_id)
        return json.dumps(items, ensure_ascii=False)

    @tool(args_schema=SkillNameInput)
    def load_skill(skill_name: str) -> str:
        """Load full instructions for one specific skill assigned to the active role."""
        skill = registry.load_role_skill(persona_id, skill_name)
        if skill is None:
            return json.dumps(
                {
                    "error": f"Skill '{skill_name}' is not available for the active role."
                }
            )
        return json.dumps(
            {
                "name": skill.name,
                "description": skill.description,
                "instructions": skill.instructions,
            },
            ensure_ascii=False,
        )

    tool_map = {
        "list_role_skills": list_role_skills,
        "load_skill": load_skill,
    }
    return [list_role_skills, load_skill], tool_map


class RoleSkillSelector:
    """Selects and loads only needed role skills via bind_tools with zero skills in the initial prompt."""

    def __init__(
        self,
        *,
        registry: PersonaRegistry | None = None,
        runner: LangChainGroqRunner | None = None,
        chat_model: Any | None = None,
        max_rounds: int = MAX_TOOL_ROUNDS,
        max_tool_calls: int = MAX_TOTAL_TOOL_CALLS,
        timeout_seconds: float = DEFAULT_SKILL_TIMEOUT_SECONDS,
        transient_retries: int = DEFAULT_SKILL_TRANSIENT_RETRIES,
    ) -> None:
        self._registry = registry
        self._runner = runner
        self._chat_model = chat_model
        self._max_rounds = max(1, int(max_rounds))
        self._max_tool_calls = max(1, int(max_tool_calls))
        self._timeout_seconds = max(0.5, float(timeout_seconds))
        self._transient_retries = max(0, int(transient_retries))

    def _get_registry(self) -> PersonaRegistry:
        if self._registry is None:
            self._registry = get_default_persona_registry()
        return self._registry

    def _get_chat_model(self) -> Any:
        if self._chat_model is not None:
            return self._chat_model
        if self._runner is None:
            self._runner = LangChainGroqRunner()
        return self._runner._build_chat_model(temperature=0.0)

    def _invoke_with_bounded_retry(
        self,
        llm_with_tools: Any,
        messages: list[BaseMessage],
        deadline: float,
    ) -> Any:
        """Invoke Groq tool-bound model with jittered exponential backoff for transient errors only."""
        last_exc: Exception | None = None
        for attempt in range(self._transient_retries + 1):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Skill selection wall-clock budget exceeded.")
            try:
                return llm_with_tools.invoke(messages)
            except Exception as exc:
                last_exc = exc
                if not _is_transient_provider_error(exc) or attempt >= self._transient_retries:
                    raise
                backoff = min(0.4 * (2 ** attempt), 2.5)
                jitter = random.uniform(0.0, 0.25)
                sleep_for = min(backoff + jitter, max(0.0, deadline - time.monotonic()))
                if sleep_for <= 0:
                    raise
                time.sleep(sleep_for)
        assert last_exc is not None
        raise last_exc

    def select_skills(
        self,
        *,
        persona: PersonaConfig,
        question: str,
    ) -> SkillSelectionResult:
        """Pass ONLY role name + short description up front; discover and load needed skills via tools."""
        t0 = time.monotonic()
        cleaned = (question or "").strip()
        if not cleaned or not persona.skills:
            return SkillSelectionResult()

        registry = self._get_registry()
        tools, tool_map = build_role_skill_tools(registry, persona.id)
        deadline = t0 + self._timeout_seconds

        # Initial prompt intentionally carries ONLY role name + short description (no skill list/bodies).
        messages: list[BaseMessage] = [
            SystemMessage(
                content=(
                    f"Active role: {persona.name} — {persona.description}\n"
                    "Decide whether specialized guidance would help answer the user's question. "
                    "If so, call `list_role_skills` first to inspect available skill names and short "
                    "descriptions, then call `load_skill(skill_name)` only for the skill(s) you "
                    "actually need. Do not answer the question yourself; once needed skills are "
                    "loaded (or if none are needed), reply briefly with 'Done.'"
                )
            ),
            HumanMessage(content=cleaned),
        ]

        loaded_order: list[str] = []
        loaded_blocks: list[str] = []
        tool_calls_log: list[dict[str, Any]] = []
        total_executed = 0

        try:
            llm_with_tools = self._get_chat_model().bind_tools(tools)
            for _round in range(self._max_rounds):
                if time.monotonic() >= deadline or total_executed >= self._max_tool_calls:
                    break

                ai_msg = self._invoke_with_bounded_retry(llm_with_tools, messages, deadline)
                messages.append(ai_msg)

                calls = getattr(ai_msg, "tool_calls", None) or []
                if not isinstance(calls, list) or not calls:
                    break

                for tc in calls:
                    if total_executed >= self._max_tool_calls or time.monotonic() >= deadline:
                        break
                    total_executed += 1

                    if not isinstance(tc, dict):
                        tool_calls_log.append(
                            {"tool": "malformed", "args": {}, "status": "invalid_payload"}
                        )
                        continue

                    t_name = str(tc.get("name") or "")
                    t_args = tc.get("args") if isinstance(tc.get("args"), dict) else {}
                    t_id = str(tc.get("id") or f"call-{total_executed}")
                    tool_fn = tool_map.get(t_name)

                    if tool_fn is None:
                        output_str = json.dumps({"error": f"Unknown tool '{t_name}'."})
                        tool_calls_log.append(
                            {"tool": t_name, "args": {}, "status": "unknown_tool"}
                        )
                    else:
                        try:
                            output_str = str(tool_fn.invoke(t_args))
                            status = "ok"
                        except Exception as exc:
                            output_str = json.dumps(
                                {"error": f"Invalid arguments or tool error: {type(exc).__name__}"}
                            )
                            status = "invalid_args"

                        if t_name == "load_skill" and status == "ok":
                            try:
                                parsed = json.loads(output_str)
                                if isinstance(parsed, dict) and "instructions" in parsed:
                                    sk_name = str(parsed["name"])
                                    if sk_name not in loaded_order:
                                        loaded_order.append(sk_name)
                                        loaded_blocks.append(
                                            f"- {sk_name}: {str(parsed['instructions']).strip()}"
                                        )
                                else:
                                    status = "denied"
                            except json.JSONDecodeError:
                                status = "error"

                        # Only log sanitized safe argument keys (never raw arbitrary values).
                        safe_args = (
                            {"skill_name": str(t_args.get("skill_name", ""))[:48]}
                            if t_name == "load_skill"
                            else {}
                        )
                        tool_calls_log.append({"tool": t_name, "args": safe_args, "status": status})

                    messages.append(ToolMessage(content=output_str, tool_call_id=t_id))

            duration_ms = round((time.monotonic() - t0) * 1000.0, 2)
            _emit_log(
                logging.INFO,
                "skill_selection.completed",
                persona=persona.id,
                loaded_count=len(loaded_order),
                tool_call_count=len(tool_calls_log),
                duration_ms=duration_ms,
                fallback=False,
            )
            return SkillSelectionResult(
                loaded_skills=loaded_order,
                loaded_instructions="\n".join(loaded_blocks),
                tool_calls=tool_calls_log,
                fallback_used=False,
                duration_ms=duration_ms,
            )
        except Exception as exc:
            duration_ms = round((time.monotonic() - t0) * 1000.0, 2)
            reason = type(exc).__name__
            _emit_log(
                logging.WARNING,
                "skill_selection.fallback",
                persona=persona.id,
                reason=reason,
                loaded_count=len(loaded_order),
                tool_call_count=len(tool_calls_log),
                duration_ms=duration_ms,
            )
            return SkillSelectionResult(
                loaded_skills=loaded_order,
                loaded_instructions="\n".join(loaded_blocks),
                tool_calls=tool_calls_log,
                fallback_used=True,
                failure_reason=reason,
                duration_ms=duration_ms,
            )
