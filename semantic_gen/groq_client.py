"""Groq API client wrapper for generating structured schema descriptions."""

import json
import os
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    Groq,
    GroqError,
    InternalServerError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
    UnprocessableEntityError,
)

DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"
DEFAULT_RATE_LIMIT_BUFFER_SECONDS = 1.0
DEFAULT_BACKOFF_BASE_SECONDS = 4.0
DEFAULT_MAX_WAIT_SECONDS = 90.0
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_T = TypeVar("_T")


class GroqConfigError(RuntimeError):
    """Raised when Groq configuration (API key or model) is missing or invalid."""


class GroqGenerationError(RuntimeError):
    """Raised when Groq fails to return a valid structured response."""


class GroqRateLimitError(GroqGenerationError):
    """Raised when Groq HTTP 429 rate limits persist after bounded retries."""


def _load_optional_dotenv() -> None:
    """Load .env from the project root if present without overriding shell env vars."""
    dotenv_path = _PROJECT_ROOT / ".env"
    if not dotenv_path.exists():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(dotenv_path, override=False)
    except ImportError:
        pass


def _validate_model_name(raw_model: str, *, source: str) -> str:
    cleaned = raw_model.strip()
    lowered = cleaned.lower()
    if (
        not cleaned
        or " " in cleaned
        or lowered.startswith("your_")
        or lowered in {"placeholder", "changeme", "none", "null"}
        or (cleaned.startswith("<") and cleaned.endswith(">"))
    ):
        raise GroqConfigError(
            f"Invalid Groq model configuration in {source}: '{raw_model}'. "
            f"Set GROQ_MODEL to a valid Groq model ID (e.g. '{DEFAULT_GROQ_MODEL}')."
        )
    return cleaned


def get_groq_model() -> str:
    """Return the configured Groq model from GROQ_MODEL or the default model if unset."""
    _load_optional_dotenv()
    if "GROQ_MODEL" in os.environ:
        return _validate_model_name(os.environ["GROQ_MODEL"], source="GROQ_MODEL")
    return DEFAULT_GROQ_MODEL


def get_groq_api_key() -> str:
    """Read GROQ_API_KEY from the environment without hardcoding secrets."""
    _load_optional_dotenv()
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        raise GroqConfigError(
            "GROQ_API_KEY environment variable is not set.\n"
            "Set it in PowerShell before running:\n"
            "  $env:GROQ_API_KEY = 'your_groq_api_key_here'\n"
            "Or create a local .env file (not committed to git) containing:\n"
            "  GROQ_API_KEY=your_groq_api_key_here"
        )
    return api_key


def _format_model_not_found_message(
    model: str,
    available_models: list[str] | None = None,
) -> str:
    """Return a clear error explaining how to change GROQ_MODEL and listing accessible models."""
    lines = [
        f"Groq model '{model}' was not found or is inaccessible for completions (HTTP 404 model_not_found)."
    ]
    if available_models is not None:
        if available_models:
            lines.append("Models currently accessible with your GROQ_API_KEY:")
            for model_id in available_models:
                lines.append(f"  - {model_id}")
        else:
            lines.append(
                "client.models.list() returned 0 accessible models for this API key. "
                "Check Project -> Limits / Model Permissions in Groq Console."
            )
    lines.append(
        "To switch models without editing code, set GROQ_MODEL in PowerShell:\n"
        '  $env:GROQ_MODEL = "<accessible_model_id>"'
    )
    return "\n".join(lines)


def _is_model_not_found(exc: APIStatusError) -> bool:
    """Detect HTTP 404 or model_not_found status errors without exposing secrets."""
    if isinstance(exc, NotFoundError) or getattr(exc, "status_code", None) == 404:
        return True
    return "model_not_found" in str(exc).lower()


def _parse_duration_seconds(raw_value: str) -> float | None:
    """Parse duration strings like '1.6125s', '500ms', '1m2.5s', or '3' into seconds."""
    text = raw_value.strip().lower()
    if not text:
        return None

    # Plain numeric value (e.g., Retry-After: 2 or 1.5)
    if re.fullmatch(r"\d+(?:\.\d+)?", text):
        seconds = float(text)
        return seconds if seconds > 0 else None

    # Minutes + seconds (e.g., 1m2.5s)
    min_sec_match = re.search(r"(\d+(?:\.\d+)?)m\s*(\d+(?:\.\d+)?)s", text)
    if min_sec_match:
        total = float(min_sec_match.group(1)) * 60.0 + float(min_sec_match.group(2))
        return total if total > 0 else None

    # Milliseconds (e.g., 500ms)
    ms_match = re.search(r"(\d+(?:\.\d+)?)\s*ms\b", text)
    if ms_match:
        total = float(ms_match.group(1)) / 1000.0
        return total if total > 0 else None

    # Seconds (e.g., 1.6125s)
    sec_match = re.search(r"(\d+(?:\.\d+)?)\s*s\b", text)
    if sec_match:
        total = float(sec_match.group(1))
        return total if total > 0 else None

    return None


def extract_rate_limit_wait_seconds(exc: Exception) -> float | None:
    """Extract suggested wait duration (in seconds) from a 429 response header or error body."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers:
        retry_after_ms = headers.get("retry-after-ms")
        if retry_after_ms is not None:
            parsed_ms = _parse_duration_seconds(f"{str(retry_after_ms).strip()}ms")
            if parsed_ms is not None:
                return parsed_ms

        for header_name in ("retry-after", "x-ratelimit-reset-tokens", "x-ratelimit-reset-requests"):
            header_val = headers.get(header_name)
            if header_val is not None:
                parsed = _parse_duration_seconds(str(header_val))
                if parsed is not None:
                    return parsed

    # Check Groq error body / text (e.g., "Please try again in 1.6125s.")
    candidates = [str(exc)]
    body = getattr(exc, "body", None)
    if body is not None:
        candidates.append(json.dumps(body) if isinstance(body, (dict, list)) else str(body))

    for text in candidates:
        phrase_match = re.search(
            r"(?:try again in|retry\s*(?:after|in))\s+([0-9]+(?:\.[0-9]+)?(?:m\s*[0-9]+(?:\.[0-9]+)?s|ms|s)?)",
            text,
            flags=re.IGNORECASE,
        )
        if phrase_match:
            parsed = _parse_duration_seconds(phrase_match.group(1))
            if parsed is not None:
                return parsed

    return None


class GroqSemanticClient:
    """Thin, resilient wrapper around the official Groq Python SDK."""

    def __init__(
        self,
        model: str | None = None,
        timeout: float = 45.0,
        max_retries: int = 5,
        rate_limit_buffer: float = DEFAULT_RATE_LIMIT_BUFFER_SECONDS,
        client: Any | None = None,
    ) -> None:
        if model is not None:
            self.model = _validate_model_name(model, source="GroqSemanticClient(model=...)")
        else:
            self.model = get_groq_model()
        self.timeout = timeout
        self.max_retries = max_retries
        self.rate_limit_buffer = rate_limit_buffer
        if client is not None:
            self._client = client
        else:
            api_key = get_groq_api_key()
            # Disable SDK-level retries so our explicit retry/fail-fast rules apply cleanly.
            self._client = Groq(api_key=api_key, timeout=timeout, max_retries=0)

    def list_available_models(self) -> list[str]:
        """Return sorted model IDs accessible to the configured API key via models.list()."""
        models_resource = getattr(self._client, "models", None)
        if models_resource is None:
            return []
        try:
            response = models_resource.list()
            data = getattr(response, "data", []) or []
            return sorted(str(item.id) for item in data if getattr(item, "id", None))
        except AuthenticationError as exc:
            raise GroqConfigError(
                "Groq authentication failed. Please verify your GROQ_API_KEY value."
            ) from exc
        except PermissionDeniedError as exc:
            raise GroqConfigError(
                "Groq permission denied while listing models. Check API key project permissions."
            ) from exc
        except APIStatusError as exc:
            raise GroqConfigError(
                f"Groq API error while listing models (HTTP {getattr(exc, 'status_code', 'unknown')})."
            ) from exc
        except GroqError as exc:
            raise GroqGenerationError(
                f"Unable to reach Groq API while listing models: {type(exc).__name__}"
            ) from exc

    def _safe_list_available_models(self) -> list[str] | None:
        """Best-effort lookup of accessible models for 404 diagnostics."""
        try:
            return self.list_available_models()
        except (GroqConfigError, GroqGenerationError):
            return None

    def _compute_rate_limit_wait(self, exc: Exception, attempt: int) -> tuple[float, float | None]:
        """Compute bounded wait seconds (suggested + safety buffer, or exponential backoff)."""
        suggested = extract_rate_limit_wait_seconds(exc)
        if suggested is not None:
            wait_seconds = min(suggested + self.rate_limit_buffer, DEFAULT_MAX_WAIT_SECONDS)
            return max(wait_seconds, 1.0), suggested
        backoff = min(DEFAULT_BACKOFF_BASE_SECONDS * (2 ** (attempt - 1)), DEFAULT_MAX_WAIT_SECONDS)
        return backoff, None

    def _execute_json_completion(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        context_label: str,
        validator: Callable[[Any], _T],
    ) -> _T:
        """Execute a JSON-mode chat completion with smart 429 waiting and fail-fast 4xx errors."""
        last_error: Exception | None = None
        last_was_rate_limit = False

        for attempt in range(1, self.max_retries + 1):
            try:
                response = self._client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    response_format={"type": "json_object"},
                )
                raw_content = response.choices[0].message.content
                if not raw_content:
                    raise GroqGenerationError(f"Empty response content for {context_label}.")

                parsed = _parse_json_response(raw_content)
                return validator(parsed)

            except AuthenticationError as exc:
                raise GroqConfigError(
                    "Groq authentication failed. Please verify your GROQ_API_KEY value."
                ) from exc
            except (NotFoundError, PermissionDeniedError, BadRequestError, UnprocessableEntityError) as exc:
                if _is_model_not_found(exc):
                    available = self._safe_list_available_models()
                    raise GroqConfigError(
                        _format_model_not_found_message(model, available)
                    ) from exc
                raise GroqConfigError(
                    f"Permanent Groq request error for model '{model}' ({context_label}, "
                    f"HTTP {getattr(exc, 'status_code', '4xx')}). "
                    f"If this is model-related, update GROQ_MODEL (default: '{DEFAULT_GROQ_MODEL}')."
                ) from exc
            except RateLimitError as exc:
                last_error = exc
                last_was_rate_limit = True
                wait_seconds, suggested = self._compute_rate_limit_wait(exc, attempt)
                if suggested is not None and suggested > DEFAULT_MAX_WAIT_SECONDS:
                    raise GroqRateLimitError(
                        f"Groq rate limit requires waiting {suggested:.1f}s "
                        f"(exceeds max wait {DEFAULT_MAX_WAIT_SECONDS:.0f}s) on {context_label}. "
                        "Please retry after cooldown."
                    ) from exc
                if attempt < self.max_retries:
                    if suggested is not None:
                        print(
                            f"  Rate limit (HTTP 429) on {context_label}. "
                            f"Suggested wait {suggested:.2f}s + {self.rate_limit_buffer:.2f}s buffer = "
                            f"waiting {wait_seconds:.2f}s (retry {attempt}/{self.max_retries - 1})..."
                        )
                    else:
                        print(
                            f"  Rate limit (HTTP 429) on {context_label}. "
                            f"Waiting {wait_seconds:.2f}s (exponential backoff, "
                            f"retry {attempt}/{self.max_retries - 1})..."
                        )
                    time.sleep(wait_seconds)
                continue
            except APIStatusError as exc:
                if _is_model_not_found(exc):
                    available = self._safe_list_available_models()
                    raise GroqConfigError(
                        _format_model_not_found_message(model, available)
                    ) from exc
                status_code = getattr(exc, "status_code", 500)
                if status_code == 429:
                    last_error = exc
                    last_was_rate_limit = True
                    wait_seconds, suggested = self._compute_rate_limit_wait(exc, attempt)
                    if suggested is not None and suggested > DEFAULT_MAX_WAIT_SECONDS:
                        raise GroqRateLimitError(
                            f"Groq rate limit requires waiting {suggested:.1f}s "
                            f"(exceeds max wait {DEFAULT_MAX_WAIT_SECONDS:.0f}s) on {context_label}. "
                            "Please retry after cooldown."
                        ) from exc
                    if attempt < self.max_retries:
                        print(
                            f"  Rate limit (HTTP 429) on {context_label}. "
                            f"Waiting {wait_seconds:.2f}s (retry {attempt}/{self.max_retries - 1})..."
                        )
                        time.sleep(wait_seconds)
                    continue
                if isinstance(exc, InternalServerError) or status_code >= 500:
                    last_error = exc
                    last_was_rate_limit = False
                    if attempt < self.max_retries:
                        backoff = min(DEFAULT_BACKOFF_BASE_SECONDS * (2 ** (attempt - 1)), 30.0)
                        time.sleep(backoff)
                    continue
                raise GroqConfigError(
                    f"Permanent Groq HTTP {status_code} error for model '{model}' ({context_label})."
                ) from exc
            except (
                APITimeoutError,
                APIConnectionError,
                GroqError,
                json.JSONDecodeError,
                GroqGenerationError,
                KeyError,
                IndexError,
                TypeError,
            ) as exc:
                last_error = exc
                last_was_rate_limit = False
                if attempt < self.max_retries:
                    backoff = min(2.0 * (2 ** (attempt - 1)), 16.0)
                    time.sleep(backoff)

        if last_was_rate_limit:
            raise GroqRateLimitError(
                f"Groq rate limit (HTTP 429) persisted for {context_label} using model '{model}' "
                f"after {self.max_retries} attempts: {last_error}"
            ) from last_error

        raise GroqGenerationError(
            f"Failed {context_label} using model '{model}' "
            f"after {self.max_retries} attempts: {last_error}"
        ) from last_error

    def chat_json(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        context_label: str = "JSON completion",
        validator: Callable[[Any], _T] | None = None,
    ) -> Any:
        """Execute a JSON-mode chat completion with shared retry and error handling."""

        def _default_validator(payload: Any) -> Any:
            if not isinstance(payload, dict):
                raise GroqGenerationError(
                    f"Expected JSON object for {context_label}, got {type(payload).__name__}."
                )
            return payload

        return self._execute_json_completion(
            model=self.model,
            messages=messages,
            temperature=temperature,
            context_label=context_label,
            validator=validator or _default_validator,
        )

    def test_json_mode(self, model: str | None = None) -> dict[str, Any]:
        """Send a small real chat completion request to verify JSON mode works."""
        target_model = (model or "").strip() or self.model
        messages = [
            {
                "role": "system",
                "content": 'Return ONLY a JSON object with keys "status" and "model".',
            },
            {
                "role": "user",
                "content": f'Confirm JSON mode works for model "{target_model}".',
            },
        ]

        def _validate_dict(payload: Any) -> dict[str, Any]:
            if not isinstance(payload, dict):
                raise GroqGenerationError(
                    f"JSON-mode check returned {type(payload).__name__} instead of dict."
                )
            return payload

        return self._execute_json_completion(
            model=target_model,
            messages=messages,
            temperature=0.0,
            context_label="JSON-mode verification",
            validator=_validate_dict,
        )

    def verify_model(self) -> dict[str, Any]:
        """Verify model access using a small JSON-mode chat completion instead of models.retrieve()."""
        return self.test_json_mode(self.model)

    def generate_table_semantics(
        self,
        table_name: str,
        table_schema: dict[str, Any],
    ) -> dict[str, Any]:
        """Request table, column, and relationship descriptions from Groq as JSON."""
        messages = _build_table_prompt(table_name, table_schema)
        expected_columns = [col["name"] for col in table_schema.get("columns", [])]
        expected_fks = table_schema.get("foreign_keys", [])

        return self._execute_json_completion(
            model=self.model,
            messages=messages,
            temperature=0.2,
            context_label=f"table '{table_name}'",
            validator=lambda parsed: _validate_llm_payload(
                table_name=table_name,
                payload=parsed,
                expected_columns=expected_columns,
                expected_fks=expected_fks,
            ),
        )


def _parse_json_response(raw_content: str) -> Any:
    """Parse JSON response, stripping optional markdown code fences if present."""
    cleaned = raw_content.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return json.loads(cleaned)


def _build_table_prompt(table_name: str, table_schema: dict[str, Any]) -> list[dict[str, str]]:
    """Construct system and user messages from the extracted schema of one table."""
    system_prompt = (
        "You are a senior data architect documenting an e-commerce SQLite database. "
        "Given the exact metadata of one database table, return ONLY a valid JSON object "
        "with these exact top-level keys:\n"
        '1. "table_description": Clear 1-3 sentence explanation of the table\'s business purpose '
        "and the records it stores.\n"
        '2. "column_descriptions": A JSON object mapping EVERY exact column name in the input '
        "to a clear 1-sentence description explaining what it represents, considering its data type, "
        "primary-key status, default value, and foreign-key reference if any.\n"
        '3. "relationship_descriptions": A JSON array with one object per foreign key provided in '
        'the input (or [] if none). Each object must have exact keys "source_column", '
        '"referenced_table", "referenced_column", and "description". The description must mention '
        "the source table, source column, referenced table, and referenced column. "
        "NEVER invent or add foreign keys that are not in the input."
    )

    user_payload = {
        "table_name": table_name,
        "primary_keys": table_schema.get("primary_keys", []),
        "columns": table_schema.get("columns", []),
        "foreign_keys": [
            {
                "source_column": fk["column"],
                "referenced_table": fk["referenced_table"],
                "referenced_column": fk["referenced_column"],
                "on_delete": fk.get("on_delete", "NO ACTION"),
            }
            for fk in table_schema.get("foreign_keys", [])
        ],
    }

    return [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": (
                "Generate semantic descriptions in JSON format for this e-commerce table:\n"
                + json.dumps(user_payload, indent=2)
            ),
        },
    ]


def _validate_llm_payload(
    table_name: str,
    payload: Any,
    expected_columns: list[str],
    expected_fks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Ensure the LLM JSON contains a table description and every column description."""
    if not isinstance(payload, dict):
        raise GroqGenerationError(f"Expected JSON object for '{table_name}', got {type(payload).__name__}.")

    table_desc = payload.get("table_description")
    if not isinstance(table_desc, str) or not table_desc.strip():
        raise GroqGenerationError(f"Missing or empty 'table_description' for '{table_name}'.")

    col_descs = payload.get("column_descriptions")
    if not isinstance(col_descs, dict):
        raise GroqGenerationError(f"Missing or invalid 'column_descriptions' for '{table_name}'.")

    cleaned_columns: dict[str, str] = {}
    for col_name in expected_columns:
        desc = col_descs.get(col_name)
        if not isinstance(desc, str) or not desc.strip():
            raise GroqGenerationError(
                f"Missing description for column '{table_name}.{col_name}'."
            )
        cleaned_columns[col_name] = desc.strip()

    raw_rels = payload.get("relationship_descriptions", [])
    rel_lookup: dict[tuple[str, str, str], str] = {}
    if isinstance(raw_rels, list):
        for rel in raw_rels:
            if not isinstance(rel, dict):
                continue
            key = (
                str(rel.get("source_column", "")),
                str(rel.get("referenced_table", "")),
                str(rel.get("referenced_column", "")),
            )
            desc = rel.get("description")
            if isinstance(desc, str) and desc.strip():
                rel_lookup[key] = desc.strip()

    # Always anchor relationships strictly to the actual extracted foreign keys.
    cleaned_relationships: list[dict[str, str]] = []
    for fk in expected_fks:
        key = (fk["column"], fk["referenced_table"], fk["referenced_column"])
        description = rel_lookup.get(key)
        if (
            not description
            or table_name not in description
            or fk["column"] not in description
            or fk["referenced_table"] not in description
            or fk["referenced_column"] not in description
        ):
            description = (
                f"{table_name}.{fk['column']} references "
                f"{fk['referenced_table']}.{fk['referenced_column']} "
                f"(ON DELETE {fk.get('on_delete', 'NO ACTION')})."
            )
            if key in rel_lookup:
                description = f"{description} {rel_lookup[key]}"

        cleaned_relationships.append(
            {
                "source_table": table_name,
                "source_column": fk["column"],
                "referenced_table": fk["referenced_table"],
                "referenced_column": fk["referenced_column"],
                "description": description,
            }
        )

    return {
        "table_description": table_desc.strip(),
        "column_descriptions": cleaned_columns,
        "relationships": cleaned_relationships,
    }
