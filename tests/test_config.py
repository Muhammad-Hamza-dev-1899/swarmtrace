from __future__ import annotations

import pytest

from swarmtrace.config import Config, load_config, with_overrides
from tests.conftest import REPO


def test_yaml_matches_dataclass_defaults() -> None:
    """config/default.yaml and the dataclass defaults must never drift apart."""
    assert load_config(REPO / "config" / "default.yaml").to_dict() == Config().to_dict()


def test_with_overrides_is_non_destructive() -> None:
    cfg = Config()
    new = with_overrides(cfg, graph={"weights": {"entities": 0.0}, "edge_threshold": 0.5})
    assert new.graph.weights == {"temporal": 1.0, "content": 1.0, "entities": 0.0}
    assert new.graph.edge_threshold == 0.5
    assert cfg.graph.weights["entities"] == 1.0


def test_unknown_key_rejected(tmp_path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("graph:\n  edge_treshold: 0.3\n")
    with pytest.raises(ValueError, match="Unknown config keys"):
        load_config(path)
