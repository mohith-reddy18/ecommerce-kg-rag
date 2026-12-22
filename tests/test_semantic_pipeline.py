"""Unit tests for Groq client error handling, rate-limit retries, safe resume, and YAML validation."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from groq import APITimeoutError, AuthenticationError, NotFoundError, RateLimitError

from db.schema_extractor import DEFAULT_SCHEMA_JSON_PATH
from semantic_gen.groq_client import (
    DEFAULT_GROQ_MODEL,
    GroqConfigError,
    GroqGenerationError,
    GroqRateLimitError,
    GroqSemanticClient,
    extract_rate_limit_wait_seconds,
    get_groq_model,
)
from semantic_gen.validator import load_extracted_schema, validate_semantic_directory
from semantic_gen.yaml_generator import (
    SemanticGenerationRunError,
    generate_all_semantic_yaml,
    generate_semantic_yaml_with_report,
)


class _FakeCompletions:
    """Mock Groq chat.completions endpoint returning structured JSON per table."""

    def __init__(
        self,
        fail_with: Exception | None = None,
        fail_first_call: bool = False,
        fail_on_table: str | None = None,
    ) -> None:
        self.calls = 0
        self.called_tables: list[str] = []
        self.fail_with = fail_with
        self.fail_first_call = fail_first_call
        self.fail_on_table = fail_on_table
        self.last_model: str | None = None
        self.last_response_format: dict[str, str] | None = None

    def create(self, model: str, messages: list[dict[str, str]], **kwargs):
        self.calls += 1
        self.last_model = model
        self.last_response_format = kwargs.get("response_format")

        user_msg = messages[1]["content"]
        if "Confirm JSON mode works" in user_msg:
            if self.fail_with is not None and (not self.fail_first_call or self.calls == 1):
                raise self.fail_with
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=json.dumps({"status": "ok", "model": model})
                        )
                    )
                ]
            )

        payload_json = user_msg.split(":\n", 1)[1]
        table_data = json.loads(payload_json)
        table_name = table_data["table_name"]
        self.called_tables.append(table_name)

        if self.fail_on_table == table_name and self.fail_with is not None:
            raise self.fail_with

        if self.fail_on_table is None and self.fail_with is not None and (
            not self.fail_first_call or self.calls == 1
        ):
            raise self.fail_with

        if self.fail_first_call and self.calls == 1 and self.fail_with is None:
            request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
            raise APITimeoutError(request=request)

        response_obj = {
            "table_description": f"Stores {table_name} records for the e-commerce platform.",
            "column_descriptions": {
                col["name"]: (
                    f"{col['name']} ({col['type']}) column in {table_name}"
                    + (" serving as primary key." if col["is_primary_key"] else ".")
                )
                for col in table_data["columns"]
            },
            "relationship_descriptions": [
                {
                    "source_column": fk["source_column"],
                    "referenced_table": fk["referenced_table"],
                    "referenced_column": fk["referenced_column"],
                    "description": (
                        f"{table_name}.{fk['source_column']} references "
                        f"{fk['referenced_table']}.{fk['referenced_column']}."
                    ),
                }
                for fk in table_data["foreign_keys"]
            ],
        }

        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(response_obj)))]
        )


class _FakeModels:
    def __init__(
        self,
        fail_with: Exception | None = None,
        available_ids: list[str] | None = None,
    ) -> None:
        self.calls = 0
        self.fail_with = fail_with
        self.last_model: str | None = None
        self.available_ids = (
            available_ids if available_ids is not None else ["openai/gpt-oss-20b", "llama-3.3-70b-versatile"]
        )

    def retrieve(self, model: str):
        self.calls += 1
        self.last_model = model
        if self.fail_with is not None:
            raise self.fail_with
        return SimpleNamespace(id=model)

    def list(self):
        return SimpleNamespace(data=[SimpleNamespace(id=mid) for mid in self.available_ids])


class _FakeGroqSDK:
    def __init__(
        self,
        fail_with: Exception | None = None,
        fail_first_call: bool = False,
        fail_on_table: str | None = None,
        models_fail_with: Exception | None = None,
        available_ids: list[str] | None = None,
    ) -> None:
        self.chat = SimpleNamespace(
            completions=_FakeCompletions(
                fail_with=fail_with,
                fail_first_call=fail_first_call,
                fail_on_table=fail_on_table,
            )
        )
        self.models = _FakeModels(fail_with=models_fail_with, available_ids=available_ids)


class _InvalidJSONCompletions:
    def create(self, **kwargs):
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="not valid json"))]
        )


class _AuthFailCompletions:
    def create(self, **kwargs):
        request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
        response = httpx.Response(401, request=request)
        raise AuthenticationError("Invalid API key", response=response, body=None)


class SemanticPipelineTests(unittest.TestCase):
    def test_default_model_is_gpt_oss_20b(self) -> None:
        self.assertEqual(DEFAULT_GROQ_MODEL, "openai/gpt-oss-20b")
        with patch.dict(os.environ, {}, clear=True):
            with patch("semantic_gen.groq_client._load_optional_dotenv"):
                self.assertEqual(get_groq_model(), "openai/gpt-oss-20b")
                client = GroqSemanticClient(client=_FakeGroqSDK())
                self.assertEqual(client.model, "openai/gpt-oss-20b")

    def test_groq_model_env_override_and_invalid_model_rejection(self) -> None:
        with patch.dict(os.environ, {"GROQ_MODEL": "openai/gpt-oss-120b"}, clear=True):
            with patch("semantic_gen.groq_client._load_optional_dotenv"):
                self.assertEqual(get_groq_model(), "openai/gpt-oss-120b")
                client = GroqSemanticClient(client=_FakeGroqSDK())
                self.assertEqual(client.model, "openai/gpt-oss-120b")

        for bad_val in ("", "   ", "your_groq_model_here", "placeholder"):
            with patch.dict(os.environ, {"GROQ_MODEL": bad_val}, clear=True):
                with patch("semantic_gen.groq_client._load_optional_dotenv"):
                    with self.assertRaises(GroqConfigError):
                        get_groq_model()

        with self.assertRaises(GroqConfigError):
            GroqSemanticClient(model="   ", client=_FakeGroqSDK())

    def test_missing_api_key_raises_config_error(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with patch("semantic_gen.groq_client._load_optional_dotenv"):
                with self.assertRaises(GroqConfigError):
                    GroqSemanticClient()

    def test_authentication_error_fails_fast(self) -> None:
        fake_sdk = SimpleNamespace(chat=SimpleNamespace(completions=_AuthFailCompletions()))
        client = GroqSemanticClient(max_retries=3, client=fake_sdk)
        schema = load_extracted_schema(DEFAULT_SCHEMA_JSON_PATH)
        with self.assertRaises(GroqConfigError):
            client.generate_table_semantics("customers", schema["tables"]["customers"])

    def test_model_not_found_fails_immediately_without_retries(self) -> None:
        request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
        response = httpx.Response(404, request=request)
        not_found = NotFoundError(
            "The model llama-3.1-8b-instant does not exist (model_not_found)",
            response=response,
            body=None,
        )
        fake_sdk = _FakeGroqSDK(
            fail_with=not_found,
            available_ids=["llama-3.3-70b-versatile", "qwen/qwen3-32b"],
        )
        client = GroqSemanticClient(model="llama-3.1-8b-instant", max_retries=3, client=fake_sdk)
        schema = load_extracted_schema(DEFAULT_SCHEMA_JSON_PATH)

        with patch("semantic_gen.groq_client.time.sleep") as sleep_mock:
            with self.assertRaises(GroqConfigError) as ctx:
                client.generate_table_semantics("customers", schema["tables"]["customers"])

        self.assertEqual(fake_sdk.chat.completions.calls, 1)
        sleep_mock.assert_not_called()
        self.assertIn("GROQ_MODEL", str(ctx.exception))
        self.assertIn("model_not_found", str(ctx.exception))
        self.assertIn("llama-3.3-70b-versatile", str(ctx.exception))

    def test_verify_model_succeeds_even_when_models_retrieve_returns_404(self) -> None:
        request = httpx.Request("GET", "https://api.groq.com/openai/v1/models/openai/gpt-oss-20b")
        response = httpx.Response(404, request=request)
        retrieve_404 = NotFoundError("model_not_found", response=response, body=None)
        fake_sdk = _FakeGroqSDK(models_fail_with=retrieve_404)
        client = GroqSemanticClient(model="openai/gpt-oss-20b", client=fake_sdk)

        result = client.verify_model()
        self.assertEqual(result["status"], "ok")
        self.assertEqual(fake_sdk.models.calls, 0)
        self.assertEqual(fake_sdk.chat.completions.calls, 1)
        self.assertEqual(fake_sdk.chat.completions.last_model, "openai/gpt-oss-20b")
        self.assertEqual(fake_sdk.chat.completions.last_response_format, {"type": "json_object"})

    def test_verify_model_reports_404_with_available_models(self) -> None:
        request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
        response = httpx.Response(404, request=request)
        not_found = NotFoundError("model_not_found", response=response, body=None)
        fake_sdk = _FakeGroqSDK(
            fail_with=not_found,
            available_ids=["llama-3.3-70b-versatile"],
        )
        client = GroqSemanticClient(model="bad-model", max_retries=3, client=fake_sdk)

        with patch("semantic_gen.groq_client.time.sleep") as sleep_mock:
            with self.assertRaises(GroqConfigError) as ctx:
                client.verify_model()
        self.assertEqual(fake_sdk.chat.completions.calls, 1)
        sleep_mock.assert_not_called()
        self.assertIn("GROQ_MODEL", str(ctx.exception))
        self.assertIn("llama-3.3-70b-versatile", str(ctx.exception))

    def test_list_available_models_and_json_mode_check(self) -> None:
        fake_sdk = _FakeGroqSDK(available_ids=["qwen/qwen3-32b", "openai/gpt-oss-20b"])
        client = GroqSemanticClient(client=fake_sdk)
        models = client.list_available_models()
        self.assertEqual(models, ["openai/gpt-oss-20b", "qwen/qwen3-32b"])

        result = client.test_json_mode("openai/gpt-oss-20b")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(fake_sdk.chat.completions.last_response_format, {"type": "json_object"})

    def test_invalid_json_raises_generation_error_after_retries(self) -> None:
        fake_sdk = SimpleNamespace(chat=SimpleNamespace(completions=_InvalidJSONCompletions()))
        client = GroqSemanticClient(max_retries=2, client=fake_sdk)
        schema = load_extracted_schema(DEFAULT_SCHEMA_JSON_PATH)
        with patch("semantic_gen.groq_client.time.sleep"):
            with self.assertRaises(GroqGenerationError):
                client.generate_table_semantics("customers", schema["tables"]["customers"])

    def test_timeout_retries_then_succeeds(self) -> None:
        fake_sdk = _FakeGroqSDK(fail_first_call=True)
        client = GroqSemanticClient(max_retries=2, client=fake_sdk)
        schema = load_extracted_schema(DEFAULT_SCHEMA_JSON_PATH)
        with patch("semantic_gen.groq_client.time.sleep"):
            result = client.generate_table_semantics("customers", schema["tables"]["customers"])
        self.assertIn("customers", result["table_description"])
        self.assertEqual(fake_sdk.chat.completions.calls, 2)

    def test_429_extracts_wait_from_message_and_headers_and_recovers(self) -> None:
        request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
        response_msg = httpx.Response(429, request=request)
        rate_limit_msg = RateLimitError(
            "Rate limit reached for model `openai/gpt-oss-20b` on tokens per min (TPM): "
            "Limit 8000, Used 6941, Requested 1274. Please try again in 1.6125s.",
            response=response_msg,
            body=None,
        )
        self.assertAlmostEqual(extract_rate_limit_wait_seconds(rate_limit_msg) or 0.0, 1.6125, places=4)

        response_hdr = httpx.Response(429, request=request, headers={"Retry-After": "3.5"})
        rate_limit_hdr = RateLimitError("Too many requests", response=response_hdr, body=None)
        self.assertAlmostEqual(extract_rate_limit_wait_seconds(rate_limit_hdr) or 0.0, 3.5, places=2)

        fake_sdk = _FakeGroqSDK(fail_with=rate_limit_msg, fail_first_call=True)
        client = GroqSemanticClient(max_retries=3, rate_limit_buffer=1.0, client=fake_sdk)
        schema = load_extracted_schema(DEFAULT_SCHEMA_JSON_PATH)

        with patch("semantic_gen.groq_client.time.sleep") as sleep_mock:
            result = client.generate_table_semantics("inventory", schema["tables"]["inventory"])

        self.assertIn("inventory", result["table_description"])
        self.assertEqual(fake_sdk.chat.completions.calls, 2)
        sleep_mock.assert_called_once()
        slept = sleep_mock.call_args[0][0]
        self.assertAlmostEqual(slept, 2.6125, places=4)

    def test_429_without_wait_uses_exponential_backoff_and_bounds_retries(self) -> None:
        request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
        response = httpx.Response(429, request=request)
        rate_limit = RateLimitError("Rate limit exceeded", response=response, body=None)
        self.assertIsNone(extract_rate_limit_wait_seconds(rate_limit))

        fake_sdk = _FakeGroqSDK(fail_with=rate_limit)
        client = GroqSemanticClient(max_retries=4, client=fake_sdk)
        schema = load_extracted_schema(DEFAULT_SCHEMA_JSON_PATH)

        with patch("semantic_gen.groq_client.time.sleep") as sleep_mock:
            with self.assertRaises(GroqRateLimitError):
                client.generate_table_semantics("inventory", schema["tables"]["inventory"])

        self.assertEqual(fake_sdk.chat.completions.calls, 4)
        sleep_durations = [call.args[0] for call in sleep_mock.call_args_list]
        self.assertEqual(sleep_durations, [4.0, 8.0, 16.0])

    def test_429_long_cooldown_fails_fast_without_sleeping(self) -> None:
        request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
        response = httpx.Response(429, request=request)
        long_limit = RateLimitError(
            "Rate limit reached on tokens per day (TPD). Please try again in 864s.",
            response=response,
            body=None,
        )
        fake_sdk = _FakeGroqSDK(fail_with=long_limit)
        client = GroqSemanticClient(max_retries=5, client=fake_sdk)

        with patch("semantic_gen.groq_client.time.sleep") as sleep_mock:
            with self.assertRaises(GroqRateLimitError) as ctx:
                client.chat_json(
                    [
                        {"role": "system", "content": "Return JSON"},
                        {"role": "user", "content": "Confirm JSON mode works"},
                    ],
                    context_label="NL2SQL",
                )

        self.assertEqual(fake_sdk.chat.completions.calls, 1)
        sleep_mock.assert_not_called()
        self.assertIn("864.0s", str(ctx.exception))

    def test_safe_resume_skips_valid_yaml_and_regenerates_invalid_yaml(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            semantic_dir = Path(tmp_dir) / "semantic"

            # First run generates all 15 valid YAML files.
            first_sdk = _FakeGroqSDK()
            first_client = GroqSemanticClient(client=first_sdk)
            first_report = generate_semantic_yaml_with_report(
                schema_path=DEFAULT_SCHEMA_JSON_PATH,
                output_dir=semantic_dir,
                groq_client=first_client,
            )
            self.assertEqual(first_report["generated_count"], 15)
            self.assertEqual(first_report["skipped_count"], 0)

            # Corrupt 'inventory.yaml' and delete 'orders.yaml'; leave the other 13 untouched.
            customers_file = semantic_dir / "customers.yaml"
            original_customers_text = customers_file.read_text(encoding="utf-8")

            inventory_file = semantic_dir / "inventory.yaml"
            inventory_file.write_text("table_name: inventory\nbad_yaml: [unclosed", encoding="utf-8")
            (semantic_dir / "orders.yaml").unlink()

            # Second run must skip 13 valid files and regenerate ONLY inventory and orders.
            second_sdk = _FakeGroqSDK()
            second_client = GroqSemanticClient(client=second_sdk)
            second_report = generate_semantic_yaml_with_report(
                schema_path=DEFAULT_SCHEMA_JSON_PATH,
                output_dir=semantic_dir,
                groq_client=second_client,
            )
            self.assertEqual(second_report["skipped_count"], 13)
            self.assertEqual(second_report["generated_count"], 2)
            self.assertEqual(second_report["failed_count"], 0)
            self.assertEqual(second_sdk.chat.completions.called_tables, ["inventory", "orders"])
            self.assertEqual(customers_file.read_text(encoding="utf-8"), original_customers_text)

            summary = validate_semantic_directory(
                schema_path=DEFAULT_SCHEMA_JSON_PATH,
                semantic_dir=semantic_dir,
            )
            self.assertEqual(summary["yaml_files_validated"], 15)

    def test_failure_preserves_previously_generated_files_and_reports_failed_table(self) -> None:
        request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
        response = httpx.Response(429, request=request)
        rate_limit = RateLimitError(
            "Please try again in 1.5s.",
            response=response,
            body=None,
        )
        fake_sdk = _FakeGroqSDK(fail_with=rate_limit, fail_on_table="inventory")
        client = GroqSemanticClient(max_retries=2, client=fake_sdk)

        with tempfile.TemporaryDirectory() as tmp_dir:
            semantic_dir = Path(tmp_dir) / "semantic"
            with patch("semantic_gen.groq_client.time.sleep"):
                with self.assertRaises(SemanticGenerationRunError) as ctx:
                    generate_semantic_yaml_with_report(
                        schema_path=DEFAULT_SCHEMA_JSON_PATH,
                        output_dir=semantic_dir,
                        groq_client=client,
                    )

            report = ctx.exception.report
            # Tables before 'inventory' alphabetically: addresses, cart_items, carts, categories, coupons, customers (6)
            self.assertEqual(report["generated_count"], 6)
            self.assertEqual(report["skipped_count"], 0)
            self.assertEqual(report["failed_count"], 1)
            self.assertEqual(report["failed_table"], "inventory")
            self.assertFalse((semantic_dir / "inventory.yaml").exists())
            self.assertTrue((semantic_dir / "customers.yaml").exists())
            self.assertEqual(len(list(semantic_dir.glob("*.yaml"))), 6)
            self.assertEqual(len(list(semantic_dir.glob("*.tmp"))), 0)

    def test_full_yaml_generation_and_validation_on_real_extracted_schema(self) -> None:
        expected_model = get_groq_model()
        fake_sdk = _FakeGroqSDK()
        client = GroqSemanticClient(client=fake_sdk)

        with tempfile.TemporaryDirectory() as tmp_dir:
            semantic_dir = Path(tmp_dir) / "semantic"
            generated = generate_all_semantic_yaml(
                schema_path=DEFAULT_SCHEMA_JSON_PATH,
                output_dir=semantic_dir,
                groq_client=client,
            )
            self.assertEqual(len(generated), 15)
            self.assertEqual(client.model, expected_model)
            self.assertEqual(fake_sdk.chat.completions.last_model, expected_model)
            self.assertEqual(
                fake_sdk.chat.completions.last_response_format,
                {"type": "json_object"},
            )

            summary = validate_semantic_directory(
                schema_path=DEFAULT_SCHEMA_JSON_PATH,
                semantic_dir=semantic_dir,
            )
            self.assertEqual(summary["yaml_files_validated"], 15)
            self.assertEqual(summary["tables_validated"], 15)
            self.assertEqual(summary["columns_validated"], 105)
            self.assertEqual(summary["foreign_keys_validated"], 20)
            self.assertEqual(summary["relationships_validated"], 20)


if __name__ == "__main__":
    unittest.main()
