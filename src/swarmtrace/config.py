"""Typed configuration for SwarmTrace.

The dataclass defaults below mirror ``config/default.yaml`` exactly; ``tests/test_config.py``
keeps the two in sync. :func:`load_config` merges a YAML file over the defaults, so a partial
YAML file is a valid override.
"""

from __future__ import annotations

import dataclasses
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

import yaml

T = TypeVar("T")

DEFAULT_CONFIG_PATH = Path("config/default.yaml")


@dataclass
class GeneratorConfig:
    """Sizes and behaviour of the synthetic world and its planted campaigns."""

    seed: int = 42
    start: str = "2026-03-01T00:00:00Z"
    days: int = 14
    tz_offset_hours: float = 5.0
    n_organic: int = 2000
    n_power_users: int = 25
    n_spike: int = 300
    organic_rate_median: float = 0.45
    organic_rate_sigma: float = 1.0
    power_user_posts_min: int = 150
    power_user_posts_max: int = 400
    organic_repost_prob: float = 0.2
    repost_delay_median_min: float = 25.0
    repost_delay_sigma: float = 1.3
    spike_hours: float = 4.0
    n_amplifier: int = 60
    n_amplifier_seeds: int = 4
    amplifier_events: int = 24
    amplifier_participation: float = 0.75
    amplifier_max_spread_s: float = 40.0
    amplifier_sloppy_prob: float = 0.08
    amplifier_repurposed_frac: float = 0.2
    n_copypasta: int = 40
    copypasta_waves: int = 6
    copypasta_participation: float = 0.85
    copypasta_stagger_min: float = 15.0
    n_hijack: int = 50
    hijack_bursts: int = 8
    hijack_participation: float = 0.8
    hijack_links_per_burst: int = 6
    hijack_organic_adopters: int = 30
    campaign_noise_posts: float = 8.0
    campaign_propensity_concentration: float = 5.0


@dataclass
class TemporalConfig:
    """Synchronised co-action signal."""

    window_seconds: float = 30.0
    min_co_actions: int = 3
    max_target_account_fraction: float = 0.05
    max_window_accounts: int = 150


@dataclass
class ContentConfig:
    """Near-duplicate text signal (char shingles + MinHash LSH)."""

    shingle_size: int = 5
    num_perm: int = 128
    threshold: float = 0.7
    min_chars: int = 30
    min_dup_pairs: int = 2
    saturation: float = 3.0


@dataclass
class EntityConfig:
    """Shared rare hashtag / URL signal."""

    max_account_fraction: float = 0.05
    min_shared: int = 2
    saturation: float = 6.0


def _profile_weights() -> dict[str, float]:
    return {
        "creation_burst": 0.30,
        "username_pattern": 0.20,
        "default_image": 0.15,
        "follower_ratio": 0.20,
        "account_age": 0.15,
    }


@dataclass
class ProfileConfig:
    """Per-account profile suspicion score."""

    weights: dict[str, float] = field(default_factory=_profile_weights)
    burst_z_full: float = 10.0
    new_account_days: float = 365.0


@dataclass
class SignalsConfig:
    """All signal configurations."""

    temporal: TemporalConfig = field(default_factory=TemporalConfig)
    content: ContentConfig = field(default_factory=ContentConfig)
    entities: EntityConfig = field(default_factory=EntityConfig)
    profile: ProfileConfig = field(default_factory=ProfileConfig)


def _graph_weights() -> dict[str, float]:
    return {"temporal": 1.0, "content": 1.0, "entities": 1.0}


@dataclass
class GraphConfig:
    """Edge fusion and community detection."""

    weights: dict[str, float] = field(default_factory=_graph_weights)
    edge_threshold: float = 0.15
    resolution: float = 1.0
    seed: int = 42


def _scoring_weights() -> dict[str, float]:
    return {
        "mean_edge_weight": 0.25,
        "density": 0.25,
        "temporal_fraction": 0.10,
        "profile": 0.20,
        "size": 0.20,
    }


@dataclass
class ScoringConfig:
    """Cluster scoring and flagging."""

    weights: dict[str, float] = field(default_factory=_scoring_weights)
    strong_temporal: float = 0.3
    size_ref: int = 50
    min_size: int = 5
    tau: float = 0.38


@dataclass
class Config:
    """Top-level SwarmTrace configuration."""

    generator: GeneratorConfig = field(default_factory=GeneratorConfig)
    signals: SignalsConfig = field(default_factory=SignalsConfig)
    graph: GraphConfig = field(default_factory=GraphConfig)
    scoring: ScoringConfig = field(default_factory=ScoringConfig)

    def to_dict(self) -> dict[str, Any]:
        """Return the configuration as a plain nested dictionary."""
        return dataclasses.asdict(self)


def _build(cls: type[T], data: dict[str, Any] | None) -> T:
    """Recursively build dataclass ``cls`` from ``data``, keeping defaults for missing keys."""
    instance = cls()
    if not data:
        return instance
    hints = typing.get_type_hints(cls)
    known = {f.name for f in dataclasses.fields(cls)}  # type: ignore[arg-type]
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"Unknown config keys for {cls.__name__}: {sorted(unknown)}")
    updates: dict[str, Any] = {}
    for key, value in data.items():
        hint = hints[key]
        if dataclasses.is_dataclass(hint) and isinstance(value, dict):
            updates[key] = _build(hint, value)  # type: ignore[arg-type]
        elif typing.get_origin(hint) is dict and isinstance(value, dict):
            merged = dict(getattr(instance, key))
            merged.update({k: float(v) for k, v in value.items()})
            updates[key] = merged
        elif hint is float and isinstance(value, int | float):
            updates[key] = float(value)
        elif hint is int and isinstance(value, int | float):
            updates[key] = int(value)
        else:
            updates[key] = value
    return dataclasses.replace(instance, **updates)  # type: ignore[type-var]


def load_config(path: str | Path | None = None) -> Config:
    """Load a configuration.

    Args:
        path: YAML file to merge over the defaults. If ``None``, ``config/default.yaml`` in the
            working directory is used when present, otherwise the built-in defaults.

    Returns:
        The resulting :class:`Config`.
    """
    if path is None:
        if not DEFAULT_CONFIG_PATH.exists():
            return Config()
        path = DEFAULT_CONFIG_PATH
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return _build(Config, data)


def with_overrides(cfg: Config, **sections: dict[str, Any]) -> Config:
    """Return a copy of ``cfg`` with per-section overrides.

    Example: ``with_overrides(cfg, graph={"edge_threshold": 0.3})``.
    """
    merged = cfg.to_dict()
    for section, values in sections.items():
        _deep_update(merged[section], values)
    return _build(Config, merged)


def _deep_update(target: dict[str, Any], values: dict[str, Any]) -> None:
    for key, value in values.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _deep_update(target[key], value)
        else:
            target[key] = value
