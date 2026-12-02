"""Validated configuration for the rules and the noise monitor (``configs/rules.yaml``)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

Severity = Literal["low", "medium", "high"]


class ZoneConfig(BaseModel):
    """A polygon zone in normalised image coordinates (0..1), e.g. the front rows."""

    name: str
    polygon: list[tuple[float, float]] = Field(min_length=3)
    min_persons: int = Field(ge=1)

    @field_validator("polygon")
    @classmethod
    def _normalised(cls, points: list[tuple[float, float]]) -> list[tuple[float, float]]:
        for x, y in points:
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                raise ValueError("zone polygon points must be normalised to the range 0..1")
        return points


class CrowdConfig(BaseModel):
    enabled: bool = True
    person_class: str = "person"
    min_conf: float = Field(0.4, ge=0.0, le=1.0)
    min_persons: int | None = Field(8, ge=1)  # None: only check zones
    duration_s: float = Field(3.0, ge=0.0)
    cooldown_s: float = Field(30.0, ge=0.0)
    severity: Severity = "medium"
    zones: list[ZoneConfig] = Field(default_factory=list)


class FallConfig(BaseModel):
    enabled: bool = True
    person_class: str = "person"
    fall_classes: list[str] = Field(default_factory=lambda: ["fall", "fallen"])
    min_conf: float = Field(0.4, ge=0.0, le=1.0)
    aspect_ratio: float = Field(1.3, gt=0.0)
    duration_s: float = Field(2.0, ge=0.0)
    require_drop: bool = False
    drop_ratio: float = Field(0.25, ge=0.0)
    drop_window_s: float = Field(1.0, gt=0.0)
    cooldown_s: float = Field(30.0, ge=0.0)
    severity: Severity = "high"


class ClassRuleConfig(BaseModel):
    name: str
    classes: list[str] = Field(min_length=1)
    min_conf: float = Field(0.5, ge=0.0, le=1.0)
    k: int = Field(6, ge=1)
    n: int = Field(10, ge=1)
    cooldown_s: float = Field(30.0, ge=0.0)
    severity: Severity = "high"

    @model_validator(mode="after")
    def _k_not_above_n(self) -> ClassRuleConfig:
        if self.k > self.n:
            raise ValueError(f"class rule '{self.name}': k ({self.k}) must be <= n ({self.n})")
        return self


class AudioConfig(BaseModel):
    enabled: bool = True
    threshold_dbfs: float = Field(-20.0, le=0.0)
    duration_s: float = Field(2.0, ge=0.0)
    window_s: float = Field(0.5, gt=0.0)
    hop_s: float = Field(0.25, gt=0.0)
    cooldown_s: float = Field(30.0, ge=0.0)
    severity: Severity = "low"


def _default_class_rules() -> list[ClassRuleConfig]:
    return [
        ClassRuleConfig(name="fight", classes=["fight", "violence"]),
        ClassRuleConfig(name="fire", classes=["fire", "smoke"], k=4, n=10),
    ]


class GuardianConfig(BaseModel):
    crowd: CrowdConfig = Field(default_factory=CrowdConfig)
    fall: FallConfig = Field(default_factory=FallConfig)
    class_rules: list[ClassRuleConfig] = Field(default_factory=_default_class_rules)
    audio: AudioConfig = Field(default_factory=AudioConfig)

    def for_still_image(self) -> GuardianConfig:
        """A copy for single images: time persistence cannot be observed, so it is off."""
        cfg = self.model_copy(deep=True)
        cfg.crowd.duration_s = 0.0
        cfg.fall.duration_s = 0.0
        cfg.fall.require_drop = False
        for rule in cfg.class_rules:
            rule.k = rule.n = 1
        return cfg


def load_config(path: str | Path | None) -> GuardianConfig:
    """Load and validate a rules YAML file. ``None`` returns the built-in defaults."""
    if path is None:
        return GuardianConfig()
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Rules config not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return GuardianConfig.model_validate(data)


def load_env_file(path: str | Path = ".env") -> dict[str, str]:
    """Read ``KEY=VALUE`` lines from a .env file into ``os.environ`` (existing values win).

    A tiny stand-in for python-dotenv so the core install stays small.
    """
    path = Path(path)
    loaded: dict[str, str] = {}
    if not path.exists():
        return loaded
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip("'\"")
        if key and key not in os.environ:
            os.environ[key] = value
            loaded[key] = value
    return loaded
