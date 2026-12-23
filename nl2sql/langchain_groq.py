"""LangChain ChatGroq and ChatPromptTemplate helpers with Groq retry and 429 cooldown handling."""

from __future__ import annotations

import json
import threading
import time
from typing import Any, TypeVar

from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    GroqError,
    InternalServerError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
    UnprocessableEntityError,
)
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from pydantic import BaseModel

from semantic_gen.groq_client import (
    DEFAULT_BACKOFF_BASE_SECONDS,
    DEFAULT_GROQ_MODEL,
    DEFAULT_MAX_WAIT_SECONDS,
    DEFAULT_RATE_LIMIT_BUFFER_SECONDS,
    GroqConfigError,
    GroqGenerationError,
    GroqRateLimitError,
    GroqSemanticClient,
    extract_rate_limit_wait_seconds,
    get_groq_api_key,
    get_groq_model,
)

_TModel = TypeVar("_TModel", bound=BaseModel)


def history_to_langchain_messages(
    conversation_history: list[dict[str, str]] | None,
    *,
    max_messages: int = 6,
    max_chars_per_message: int = 300,
) -> list[BaseMessage]:
    """Convert role/content dict history into LangChain HumanMessage/AIMessage objects."""
    if not conversation_history:
        return []
    messages: list[BaseMessage] = []
    for item in conversation_history[-max_messages:]:
        role = str(item.get("role", "user")).strip().lower()
        content = str(item.get("content", "")).strip()
        if not content:
            continue
        clipped = content[:max_chars_per_message]
        if role == "assistant":
            messages.append(AIMessage(content=clipped))
        else:
            messages.append(HumanMessage(content=clipped))
    return messages


def langchain_messages_to_dicts(messages: list[BaseMessage]) -> list[dict[str, str]]:
    """Convert LangChain BaseMessage objects to OpenAI/Groq role/content dictionaries."""
    result: list[dict[str, str]] = []
    for msg in messages:
        if isinstance(msg, SystemMessage):
            role = "system"
        elif isinstance(msg, AIMessage):
            role = "assistant"
        else:
            role = "user"
        result.append({"role": role, "content": str(msg.content)})
    return result


class LangChainGroqRunner:
    """Runs ChatPromptTemplate + ChatGroq structured output while preserving GroqSemanticClient policies."""

    def __init__(
        self,
        *,
        model: str | None = None,
        timeout: float = 45.0,
        max_retries: int = 5,
        rate_limit_buffer: float = DEFAULT_RATE_LIMIT_BUFFER_SECONDS,
        groq_client: GroqSemanticClient | None = None,
        chat_model: Any | None = None,
    ) -> None:
        self._legacy_client = groq_client
        self._injected_chat_model = chat_model
        self._model_lock = threading.Lock()
        self._chat_models: dict[float, Any] = {}
        if groq_client is not None:
            self.model = groq_client.model
            self.timeout = groq_client.timeout
            self.max_retries = groq_client.max_retries
            self.rate_limit_buffer = groq_client.rate_limit_buffer
        else:
            self.model = (model or "").strip() or get_groq_model()
            self.timeout = timeout
            self.max_retries = max_retries
            self.rate_limit_buffer = rate_limit_buffer

    def _should_use_legacy_client(self) -> bool:
        """Use an injected GroqSemanticClient when it wraps a test/mock SDK."""
        if self._injected_chat_model is not None:
            return False
        return self._legacy_client is not None

    def _build_chat_model(self, temperature: float) -> Any:
        if self._injected_chat_model is not None:
            return self._injected_chat_model
        key = float(temperature)
        with self._model_lock:
            cached = self._chat_models.get(key)
            if cached is not None:
                return cached
            api_key = get_groq_api_key()
            client = ChatGroq(
                model=self.model,
                api_key=api_key,
                temperature=temperature,
                timeout=self.timeout,
                max_retries=0,
            )
            self._chat_models[key] = client
            return client

    def _compute_wait(self, exc: Exception, attempt: int) -> tuple[float, float | None]:
        suggested = extract_rate_limit_wait_seconds(exc)
        if suggested is not None:
            wait_seconds = min(suggested + self.rate_limit_buffer, DEFAULT_MAX_WAIT_SECONDS)
            return max(wait_seconds, 1.0), suggested
        backoff = min(DEFAULT_BACKOFF_BASE_SECONDS * (2 ** (attempt - 1)), DEFAULT_MAX_WAIT_SECONDS)
        return backoff, None

    def invoke_structured(
        self,
        *,
        prompt: ChatPromptTemplate,
        prompt_inputs: dict[str, Any],
        schema: type[_TModel],
        temperature: float = 0.0,
        context_label: str = "LangChain ChatGroq structured call",
    ) -> _TModel:
        """Invoke a prompt with ChatGroq Pydantic structured output and bounded retries."""
        formatted_messages = prompt.format_messages(**prompt_inputs)

        if self._should_use_legacy_client():
            assert self._legacy_client is not None
            dict_messages = langchain_messages_to_dicts(formatted_messages)
            return self._legacy_client.chat_json(
                messages=dict_messages,
                temperature=temperature,
                context_label=context_label,
                validator=lambda payload: schema.model_validate(payload),
            )

        chat_model = self._build_chat_model(temperature=temperature)
        structured_llm = chat_model.with_structured_output(schema, method="json_mode")

        last_error: Exception | None = None
        last_was_rate_limit = False

        for attempt in range(1, self.max_retries + 1):
            try:
                result = structured_llm.invoke(formatted_messages)
                if isinstance(result, schema):
                    return result
                if isinstance(result, dict):
                    return schema.model_validate(result)
                raise GroqGenerationError(
                    f"Unexpected structured output type for {context_label}: {type(result).__name__}"
                )
            except AuthenticationError as exc:
                raise GroqConfigError(
                    "Groq authentication failed. Please verify your GROQ_API_KEY value."
                ) from exc
            except (NotFoundError, PermissionDeniedError, BadRequestError, UnprocessableEntityError) as exc:
                status_code = getattr(exc, "status_code", "4xx")
                raise GroqConfigError(
                    f"Permanent Groq request error for model '{self.model}' ({context_label}, "
                    f"HTTP {status_code}). Update GROQ_MODEL (default: '{DEFAULT_GROQ_MODEL}') if needed."
                ) from exc
            except RateLimitError as exc:
                last_error = exc
                last_was_rate_limit = True
                wait_seconds, suggested = self._compute_wait(exc, attempt)
                if suggested is not None and suggested > DEFAULT_MAX_WAIT_SECONDS:
                    raise GroqRateLimitError(
                        f"Groq rate limit requires waiting {suggested:.1f}s "
                        f"(exceeds max wait {DEFAULT_MAX_WAIT_SECONDS:.0f}s) on {context_label}. "
                        "Please retry after cooldown."
                    ) from exc
                if attempt < self.max_retries:
                    time.sleep(wait_seconds)
                continue
            except APIStatusError as exc:
                status_code = getattr(exc, "status_code", 500)
                if status_code == 429:
                    last_error = exc
                    last_was_rate_limit = True
                    wait_seconds, suggested = self._compute_wait(exc, attempt)
                    if suggested is not None and suggested > DEFAULT_MAX_WAIT_SECONDS:
                        raise GroqRateLimitError(
                            f"Groq rate limit requires waiting {suggested:.1f}s "
                            f"(exceeds max wait {DEFAULT_MAX_WAIT_SECONDS:.0f}s) on {context_label}. "
                            "Please retry after cooldown."
                        ) from exc
                    if attempt < self.max_retries:
                        time.sleep(wait_seconds)
                    continue
                if isinstance(exc, InternalServerError) or status_code >= 500:
                    last_error = exc
                    last_was_rate_limit = False
                    if attempt < self.max_retries:
                        time.sleep(min(DEFAULT_BACKOFF_BASE_SECONDS * (2 ** (attempt - 1)), 30.0))
                    continue
                raise GroqConfigError(
                    f"Permanent Groq HTTP {status_code} error for model '{self.model}' ({context_label})."
                ) from exc
            except (
                APITimeoutError,
                APIConnectionError,
                GroqError,
                json.JSONDecodeError,
                GroqGenerationError,
                ValueError,
                TypeError,
            ) as exc:
                last_error = exc
                last_was_rate_limit = False
                if attempt < self.max_retries:
                    time.sleep(min(2.0 * (2 ** (attempt - 1)), 16.0))

        if last_was_rate_limit:
            raise GroqRateLimitError(
                f"Groq rate limit (HTTP 429) persisted for {context_label} using model '{self.model}' "
                f"after {self.max_retries} attempts: {last_error}"
            ) from last_error

        raise GroqGenerationError(
            f"Failed {context_label} using model '{self.model}' "
            f"after {self.max_retries} attempts: {last_error}"
        ) from last_error

    def stream_text(
        self,
        *,
        prompt: ChatPromptTemplate,
        prompt_inputs: dict[str, Any],
        temperature: float = 0.1,
    ):
        """Yield progressive text chunks from cached ChatGroq.stream()."""
        formatted_messages = prompt.format_messages(**prompt_inputs)
        chat_model = self._build_chat_model(temperature=temperature)
        for chunk in chat_model.stream(formatted_messages):
            content = getattr(chunk, "content", None)
            if isinstance(content, str) and content:
                yield content
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and isinstance(part.get("text"), str) and part["text"]:
                        yield part["text"]
                    elif isinstance(part, str) and part:
                        yield part

