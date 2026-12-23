"""YAML-backed registry with strict Pydantic validation, duplicate checks, and size bounds."""

from __future__ import annotations

import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PERSONAS_DIR = _PROJECT_ROOT / "personas"
DEFAULT_SKILLS_DIR = _PROJECT_ROOT / "skills"

MAX_SKILLS_PER_PERSONA = 12
MAX_SKILL_DESCRIPTION_CHARS = 240
MAX_SKILL_INSTRUCTION_CHARS = 1500
MAX_PERSONA_DESCRIPTION_CHARS = 300

_SAFE_SLUG_RE = re.compile(r"^[a-z][a-z0-9_]{1,47}$")
_SAFE_TABLE_RE = re.compile(r"^[a-z][a-z0-9_]{0,62}$")
_SAFE_COL_REF_RE = re.compile(r"^[a-z][a-z0-9_]{0,62}\.[a-z][a-z0-9_]{0,62}$")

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
    description: str = Field(..., min_length=1, max_length=MAX_SKILL_DESCRIPTION_CHARS)
    instructions: str = Field(..., min_length=1, max_length=MAX_SKILL_INSTRUCTION_CHARS)

    @field_validator("id", "name")
    @classmethod
    def _check_slug(cls, v: str) -> str:
        lowered = v.lower()
        if not _SAFE_SLUG_RE.match(lowered):
            raise ValueError(f"Invalid skill identifier '{v}'. Must match {_SAFE_SLUG_RE.pattern}.")
        return lowered


class PersonaYamlModel(BaseModel):
    """Strict Pydantic schema for personas/*.yaml."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id: str
    name: str = Field(..., min_length=1, max_length=64)
    description: str = Field(..., min_length=1, max_length=MAX_PERSONA_DESCRIPTION_CHARS)
    icon: str = Field(default="user", min_length=1, max_length=40)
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
    """Validated reusable instruction card loaded lazily via tool calls."""

    id: str
    name: str
    description: str
    instructions: str

    def to_index_dict(self) -> dict[str, str]:
        return {
            "name": self.name,
            "description": self.description,
        }


@dataclass(frozen=True)
class PersonaConfig:
    """Validated role definition with short prompt metadata, data access bounds, and assigned skills."""

    id: str
    name: str
    description: str
    icon: str
    allowed_tables: frozenset[str]
    blocked_columns: frozenset[str]
    skills: tuple[str, ...]

    def to_public_dict(
        self,
        *,
        is_default: bool = False,
        skill_items: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "icon": self.icon,
            "allowed_tables": sorted(self.allowed_tables),
            "blocked_columns": sorted(self.blocked_columns),
            "skills": list(skill_items or []),
            "skill_count": len(self.skills),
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
    """Dynamically loads and strictly validates personas/*.yaml and skills/*.yaml."""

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

        if not self._personas:
            raise PersonaConfigError(f"No persona YAML files found in '{self.personas_dir}'.")

        env_default = (default_persona_id or os.environ.get("DEFAULT_PERSONA") or "").strip().lower()
        if env_default and env_default in self._personas:
            self.default_persona_id = env_default
        elif "admin" in self._personas:
            self.default_persona_id = "admin"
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
                description=model.description,
                instructions=model.instructions,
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
                allowed_tables=frozenset(model.allowed_tables),
                blocked_columns=frozenset(model.blocked_columns),
                skills=tuple(model.skills),
            )
        return personas

    def list_personas(self) -> list[PersonaConfig]:
        """Return personas with the default first, followed alphabetically by display name."""
        return sorted(
            self._personas.values(),
            key=lambda p: (0 if p.id == self.default_persona_id else 1, p.name.lower()),
        )

    def get_persona(self, persona_id: str | None = None) -> PersonaConfig:
        """Resolve a persona ID (or default when omitted), rejecting unknown IDs."""
        if persona_id is None or not str(persona_id).strip():
            return self._personas[self.default_persona_id]
        key = str(persona_id).strip().lower()
        found = self._personas.get(key)
        if found is None:
            valid = ", ".join(sorted(self._personas.keys()))
            raise PersonaNotFoundError(
                f"Unknown persona '{persona_id}'. Available personas: {valid}."
            )
        return found

    def get_role_skills_index(self, persona_id: str) -> list[dict[str, str]]:
        """Return only compact {name, description} metadata for skills assigned to persona_id."""
        persona = self.get_persona(persona_id)
        return [self._skills[sk_id].to_index_dict() for sk_id in persona.skills if sk_id in self._skills]

    def load_role_skill(self, persona_id: str, skill_name: str) -> SkillConfig | None:
        """Load full instructions for a skill ONLY if it is assigned to persona_id."""
        persona = self.get_persona(persona_id)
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
