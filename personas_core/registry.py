"""YAML-backed registry for domain-based intelligence personas and reusable domain skills."""

from __future__ import annotations

import os
import re
import threading
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PERSONAS_DIR = _PROJECT_ROOT / "personas"
DEFAULT_SKILLS_DIR = _PROJECT_ROOT / "skills"

MAX_SKILLS_PER_PERSONA = 20
MAX_SKILL_DESCRIPTION_CHARS = 240
MAX_SKILL_INSTRUCTION_CHARS = 1500
MAX_PERSONA_DESCRIPTION_CHARS = 300
MAX_PERSONA_FIELD_CHARS = 1000

_SAFE_SLUG_RE = re.compile(r"^[a-z][a-z0-9_]{1,47}$")
_SAFE_TABLE_RE = re.compile(r"^[a-z][a-z0-9_]{0,62}$")
_SAFE_COL_REF_RE = re.compile(r"^[a-z][a-z0-9_]{0,62}\.[a-z][a-z0-9_]{0,62}$")

KNOWN_SKILL_TOOLS: frozenset[str] = frozenset(
    {
        # Existing RAG / validation / citation tools
        "retrieve_schema_context",
        "search_similar_tables",
        "search_similar_columns",
        "validate_sql_read_only",
        "run_validated_sql_query",
        "build_sql_citations",
        # PDF RAG retrieval tool (ChromaDB + BM25 + optional Cross-Encoder reranking)
        "search_pdf_documents",
        # 15 dedicated skill-specific business tools (1-to-1 with skills/*.yaml)
        "analyze_revenue",
        "reconcile_payments",
        "get_customer_insights",
        "lookup_customer_profile",
        "track_order_fulfillment",
        "triage_verified_reviews",
        "check_inventory_risk",
        "evaluate_supplier_health",
        "rollup_category_hierarchy",
        "browse_active_catalog",
        "analyze_product_performance",
        "summarize_product_reviews",
        "list_active_offers",
        "analyze_cart_demand",
        "audit_promotions",
    }
)

_REGISTRY_LOCK = threading.Lock()
_DEFAULT_REGISTRY: "PersonaRegistry | None" = None


class PersonaConfigError(RuntimeError):
    """Raised when persona or skill YAML definitions are missing, duplicate, or invalid."""


class PersonaNotFoundError(ValueError):
    """Raised when an unknown persona ID is requested."""


class SkillYamlModel(BaseModel):
    """Strict Pydantic schema for skills/*.yaml."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id: str
    name: str
    domain: str = Field(default="general", min_length=2, max_length=48)
    description: str = Field(..., min_length=1, max_length=MAX_SKILL_DESCRIPTION_CHARS)
    instructions: str = Field(..., min_length=1, max_length=MAX_SKILL_INSTRUCTION_CHARS)
    tools: list[str] = Field(default_factory=list, max_length=10)

    @field_validator("id", "name", "domain")
    @classmethod
    def _check_slug(cls, v: str) -> str:
        lowered = v.lower()
        if not _SAFE_SLUG_RE.match(lowered):
            raise ValueError(f"Invalid identifier '{v}'. Must match {_SAFE_SLUG_RE.pattern}.")
        return lowered

    @field_validator("tools")
    @classmethod
    def _check_tools(cls, tools: list[str]) -> list[str]:
        normalized: list[str] = []
        seen: set[str] = set()
        for t in tools:
            slug = t.strip().lower()
            if slug not in KNOWN_SKILL_TOOLS:
                raise ValueError(
                    f"Unknown tool '{t}' declared in skill YAML. Allowed: {sorted(KNOWN_SKILL_TOOLS)}."
                )
            if slug not in seen:
                seen.add(slug)
                normalized.append(slug)
        return normalized


class PersonaYamlModel(BaseModel):
    """Strict Pydantic schema for domain-based personas/*.yaml."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id: str
    name: str = Field(..., min_length=1, max_length=80)
    description: str = Field(..., min_length=1, max_length=MAX_PERSONA_DESCRIPTION_CHARS)
    icon: str = Field(default="compass", min_length=1, max_length=40)
    domains: list[str] = Field(default_factory=list, max_length=10)
    legacy_aliases: list[str] = Field(default_factory=list, max_length=10)
    analytical_approach: str = Field(default="", max_length=MAX_PERSONA_FIELD_CHARS)
    reasoning_priorities: list[str] = Field(default_factory=list, max_length=10)
    response_structure: str = Field(default="", max_length=MAX_PERSONA_FIELD_CHARS)
    recommendation_style: str = Field(default="", max_length=MAX_PERSONA_FIELD_CHARS)
    allowed_tables: list[str] = Field(..., min_length=1)
    blocked_columns: list[str] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list, max_length=MAX_SKILLS_PER_PERSONA)

    @field_validator("id")
    @classmethod
    def _check_id(cls, v: str) -> str:
        lowered = v.lower()
        if not _SAFE_SLUG_RE.match(lowered):
            raise ValueError(f"Invalid persona id '{v}'. Must match {_SAFE_SLUG_RE.pattern}.")
        return lowered

    @field_validator("domains", "legacy_aliases")
    @classmethod
    def _check_slug_list(cls, items: list[str]) -> list[str]:
        normalized: list[str] = []
        seen: set[str] = set()
        for item in items:
            slug = item.strip().lower()
            if not _SAFE_SLUG_RE.match(slug):
                raise ValueError(f"Invalid slug '{item}'. Must match {_SAFE_SLUG_RE.pattern}.")
            if slug not in seen:
                seen.add(slug)
                normalized.append(slug)
        return normalized

    @field_validator("allowed_tables")
    @classmethod
    def _check_tables(cls, tables: list[str]) -> list[str]:
        normalized: list[str] = []
        seen: set[str] = set()
        for tbl in tables:
            t_l = tbl.strip().lower()
            if not _SAFE_TABLE_RE.match(t_l):
                raise ValueError(f"Invalid table name '{tbl}' in allowed_tables.")
            if t_l not in seen:
                seen.add(t_l)
                normalized.append(t_l)
        return normalized

    @field_validator("blocked_columns")
    @classmethod
    def _check_blocked_cols(cls, cols: list[str]) -> list[str]:
        normalized: list[str] = []
        seen: set[str] = set()
        for col in cols:
            c_l = col.strip().lower()
            if not _SAFE_COL_REF_RE.match(c_l):
                raise ValueError(f"Invalid blocked_columns entry '{col}'; expected 'table.column'.")
            if c_l not in seen:
                seen.add(c_l)
                normalized.append(c_l)
        return normalized

    @field_validator("skills")
    @classmethod
    def _check_skills(cls, skills: list[str]) -> list[str]:
        normalized: list[str] = []
        seen: set[str] = set()
        for sk in skills:
            s_l = sk.strip().lower()
            if not _SAFE_SLUG_RE.match(s_l):
                raise ValueError(f"Invalid skill reference '{sk}'.")
            if s_l in seen:
                raise ValueError(f"Duplicate skill reference '{s_l}' in persona definition.")
            seen.add(s_l)
            normalized.append(s_l)
        return normalized


@dataclass(frozen=True)
class SkillConfig:
    """Validated reusable instruction card tagged by business domain and declared tools."""

    id: str
    name: str
    domain: str
    description: str
    instructions: str
    tools: tuple[str, ...] = ()

    def to_index_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "domain": self.domain,
            "description": self.description,
        }


@dataclass(frozen=True)
class PersonaConfig:
    """Domain intelligence persona (expertise, reasoning, style) separate from RBAC grants."""

    id: str
    name: str
    description: str
    icon: str
    domains: tuple[str, ...]
    legacy_aliases: tuple[str, ...]
    analytical_approach: str
    reasoning_priorities: tuple[str, ...]
    response_structure: str
    recommendation_style: str
    allowed_tables: frozenset[str]
    blocked_columns: frozenset[str]
    skills: tuple[str, ...]

    def to_prompt_profile(self, *, mode: str = "answer") -> str:
        """Render persona behavioral guidance concisely (no hardcoded table names)."""
        lines: list[str] = [f"Active persona: {self.name} — {self.description}"]
        if self.domains:
            lines.append(f"Domains in scope: {', '.join(self.domains)}")
        if self.analytical_approach:
            lines.append(f"Analytical approach: {self.analytical_approach.strip()}")
        if self.reasoning_priorities:
            lines.append(
                "Reasoning priorities: " + "; ".join(p.strip() for p in self.reasoning_priorities if p.strip())
            )
        if mode == "answer":
            if self.response_structure:
                lines.append(f"Response structure: {self.response_structure.strip()}")
            if self.recommendation_style:
                lines.append(f"Recommendation style: {self.recommendation_style.strip()}")
        return "\n".join(lines)

    def to_public_dict(
        self,
        *,
        is_default: bool = False,
        skill_items: list[dict[str, str]] | None = None,
        effective_allowed_tables: frozenset[str] | None = None,
        effective_blocked_columns: frozenset[str] | None = None,
    ) -> dict[str, Any]:
        tables = effective_allowed_tables if effective_allowed_tables is not None else self.allowed_tables
        blocked = effective_blocked_columns if effective_blocked_columns is not None else self.blocked_columns
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "icon": self.icon,
            "domains": list(self.domains),
            "analytical_approach": self.analytical_approach.strip(),
            "reasoning_priorities": list(self.reasoning_priorities),
            "response_structure": self.response_structure.strip(),
            "recommendation_style": self.recommendation_style.strip(),
            "allowed_tables": sorted(tables),
            "blocked_columns": sorted(blocked),
            "skills": list(skill_items or []),
            "skill_count": len(skill_items) if skill_items is not None else len(self.skills),
            "is_default": is_default,
        }


def _load_yaml_dict(path: Path) -> dict[str, Any]:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise PersonaConfigError(f"Failed to parse YAML file '{path}': {exc}") from exc
    if not isinstance(raw, dict):
        raise PersonaConfigError(f"Expected a YAML mapping in '{path}'.")
    return raw


class PersonaRegistry:
    """Dynamically loads and validates domain-based personas/*.yaml and skills/*.yaml."""

    def __init__(
        self,
        personas_dir: Path | str = DEFAULT_PERSONAS_DIR,
        skills_dir: Path | str = DEFAULT_SKILLS_DIR,
        default_persona_id: str | None = None,
    ) -> None:
        self.personas_dir = Path(personas_dir)
        self.skills_dir = Path(skills_dir)
        self._skills: dict[str, SkillConfig] = self._load_skills()
        self._personas: dict[str, PersonaConfig] = self._load_personas()
        self._legacy_alias_map: dict[str, str] = self._build_legacy_alias_map()

        if not self._personas:
            raise PersonaConfigError(f"No persona YAML files found in '{self.personas_dir}'.")

        env_default = (default_persona_id or os.environ.get("DEFAULT_PERSONA") or "").strip().lower()
        resolved_env_default = self._legacy_alias_map.get(env_default, env_default) if env_default else ""
        if resolved_env_default and resolved_env_default in self._personas:
            self.default_persona_id = resolved_env_default
        elif "overall_bi" in self._personas:
            self.default_persona_id = "overall_bi"
        else:
            self.default_persona_id = sorted(self._personas.keys())[0]

    def _load_skills(self) -> dict[str, SkillConfig]:
        if not self.skills_dir.is_dir():
            raise PersonaConfigError(f"Skills directory not found: '{self.skills_dir}'.")

        skills: dict[str, SkillConfig] = {}
        seen_names: dict[str, Path] = {}
        for path in sorted(self.skills_dir.glob("*.yaml")):
            data = _load_yaml_dict(path)
            if "id" not in data:
                data["id"] = path.stem
            if "name" not in data:
                data["name"] = data["id"]
            try:
                model = SkillYamlModel.model_validate(data)
            except ValidationError as exc:
                raise PersonaConfigError(f"Invalid skill YAML '{path}': {exc}") from exc

            if model.id in skills:
                raise PersonaConfigError(
                    f"Duplicate skill id '{model.id}' detected in '{path}'."
                )
            if model.name in seen_names:
                raise PersonaConfigError(
                    f"Duplicate skill name '{model.name}' in '{path}' (conflicts with '{seen_names[model.name]}')."
                )
            seen_names[model.name] = path
            skills[model.id] = SkillConfig(
                id=model.id,
                name=model.name,
                domain=model.domain,
                description=model.description,
                instructions=model.instructions,
                tools=tuple(model.tools),
            )
        return skills

    def _load_personas(self) -> dict[str, PersonaConfig]:
        if not self.personas_dir.is_dir():
            raise PersonaConfigError(f"Personas directory not found: '{self.personas_dir}'.")

        personas: dict[str, PersonaConfig] = {}
        for path in sorted(self.personas_dir.glob("*.yaml")):
            data = _load_yaml_dict(path)
            if "id" not in data:
                data["id"] = path.stem
            try:
                model = PersonaYamlModel.model_validate(data)
            except ValidationError as exc:
                raise PersonaConfigError(f"Invalid persona YAML '{path}': {exc}") from exc

            if model.id in personas:
                raise PersonaConfigError(
                    f"Duplicate persona id '{model.id}' detected in '{path}'."
                )
            for sk_id in model.skills:
                if sk_id not in self._skills:
                    raise PersonaConfigError(
                        f"Persona '{model.id}' references unknown skill '{sk_id}'."
                    )

            personas[model.id] = PersonaConfig(
                id=model.id,
                name=model.name,
                description=model.description,
                icon=model.icon,
                domains=tuple(model.domains),
                legacy_aliases=tuple(model.legacy_aliases),
                analytical_approach=model.analytical_approach,
                reasoning_priorities=tuple(model.reasoning_priorities),
                response_structure=model.response_structure,
                recommendation_style=model.recommendation_style,
                allowed_tables=frozenset(model.allowed_tables),
                blocked_columns=frozenset(model.blocked_columns),
                skills=tuple(model.skills),
            )
        return personas

    def _build_legacy_alias_map(self) -> dict[str, str]:
        alias_map: dict[str, str] = {}
        for p in self._personas.values():
            for alias in p.legacy_aliases:
                if alias in self._personas:
                    raise PersonaConfigError(
                        f"Legacy alias '{alias}' on persona '{p.id}' collides with an active persona id."
                    )
                if alias in alias_map and alias_map[alias] != p.id:
                    raise PersonaConfigError(
                        f"Duplicate legacy alias '{alias}' mapped to both '{alias_map[alias]}' and '{p.id}'."
                    )
                alias_map[alias] = p.id
        return alias_map

    def resolve_persona_id(self, persona_id: str | None = None) -> str:
        """Resolve an active or legacy persona identifier to its canonical active ID."""
        if persona_id is None or not str(persona_id).strip():
            return self.default_persona_id
        key = str(persona_id).strip().lower()
        if key in self._personas:
            return key
        mapped = self._legacy_alias_map.get(key)
        if mapped is not None:
            return mapped
        valid = ", ".join(sorted(self._personas.keys()))
        raise PersonaNotFoundError(
            f"Unknown persona '{persona_id}'. Available personas: {valid}."
        )

    def list_personas(self) -> list[PersonaConfig]:
        """Return personas with the default first, followed by domain display order."""
        return sorted(
            self._personas.values(),
            key=lambda p: (0 if p.id == self.default_persona_id else 1, p.name.lower()),
        )

    def get_persona(self, persona_id: str | None = None) -> PersonaConfig:
        """Resolve a canonical or legacy persona ID (default when omitted), rejecting unknown IDs."""
        canonical = self.resolve_persona_id(persona_id)
        return self._personas[canonical]

    def list_skills(self) -> list[SkillConfig]:
        """Return all valid configured skills sorted by domain and name."""
        return sorted(self._skills.values(), key=lambda s: (s.domain.lower(), s.name.lower()))

    def get_skill(self, skill_id: str) -> SkillConfig | None:
        return self._skills.get(str(skill_id or "").strip().lower())

    def get_persona_with_skills(
        self,
        persona_id: str | None = None,
        skill_override: list[str] | tuple[str, ...] | None = None,
    ) -> PersonaConfig:
        """Return a PersonaConfig copy with optional validated per-session skill override."""
        persona = self.get_persona(persona_id)
        if skill_override is None:
            return persona
        cleaned = tuple(
            dict.fromkeys(
                sk_id
                for raw in skill_override
                for sk_id in [str(raw).strip().lower()]
                if sk_id in self._skills
            )
        )
        return replace(persona, skills=cleaned)

    def get_role_skills_index(
        self,
        persona_id: str,
        *,
        include_instructions: bool = False,
        skill_override: list[str] | tuple[str, ...] | None = None,
    ) -> list[dict[str, str]]:
        """Return compact {name, domain, description} metadata (or full instructions for the Roles UI)."""
        persona = self.get_persona_with_skills(persona_id, skill_override=skill_override)
        items: list[dict[str, str]] = []
        for sk_id in persona.skills:
            skill = self._skills.get(sk_id)
            if not skill:
                continue
            entry: dict[str, Any] = skill.to_index_dict()
            entry["tools"] = list(skill.tools)
            if include_instructions:
                entry["instructions"] = skill.instructions
            items.append(entry)
        return items

    def load_role_skill(
        self,
        persona_id: str,
        skill_name: str,
        *,
        skill_override: list[str] | tuple[str, ...] | None = None,
    ) -> SkillConfig | None:
        """Load full instructions for a skill ONLY if it is assigned to persona_id (with optional override)."""
        persona = self.get_persona_with_skills(persona_id, skill_override=skill_override)
        requested = str(skill_name or "").strip().lower()
        if not _SAFE_SLUG_RE.match(requested):
            return None
        if requested in persona.skills and requested in self._skills:
            return self._skills[requested]
        for sk_id in persona.skills:
            skill = self._skills.get(sk_id)
            if skill and skill.name.lower() == requested:
                return skill
        return None


def get_default_persona_registry() -> PersonaRegistry:
    """Return process-wide cached PersonaRegistry instance."""
    global _DEFAULT_REGISTRY
    with _REGISTRY_LOCK:
        if _DEFAULT_REGISTRY is None:
            _DEFAULT_REGISTRY = PersonaRegistry()
        return _DEFAULT_REGISTRY
