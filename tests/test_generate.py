from __future__ import annotations

import hashlib
from pathlib import Path

from swarmtrace.config import GeneratorConfig
from swarmtrace.generate import generate_to_dir
from swarmtrace.io import read_dataset
from swarmtrace.schema import ACCOUNT_COLUMNS, POST_COLUMNS

SMALL = {"n_organic": 400, "n_spike": 80, "n_power_users": 6}


def _digest(folder: Path) -> dict[str, str]:
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.glob("*.csv"))
    }


def test_same_seed_identical_files(tmp_path: Path) -> None:
    generate_to_dir(GeneratorConfig(seed=42), tmp_path / "a")
    generate_to_dir(GeneratorConfig(seed=42), tmp_path / "b")
    da, db = _digest(tmp_path / "a"), _digest(tmp_path / "b")
    assert set(da) == {"accounts.csv", "posts.csv", "ground_truth.csv"}
    assert da == db


def test_different_seed_differs(tmp_path: Path) -> None:
    generate_to_dir(GeneratorConfig(seed=1, **SMALL), tmp_path / "a")
    generate_to_dir(GeneratorConfig(seed=2, **SMALL), tmp_path / "b")
    assert _digest(tmp_path / "a")["posts.csv"] != _digest(tmp_path / "b")["posts.csv"]


def test_schema_and_ground_truth(tmp_path: Path) -> None:
    cfg = GeneratorConfig(seed=3, **SMALL)
    generate_to_dir(cfg, tmp_path)
    ds = read_dataset(tmp_path)
    assert list(ds.accounts.columns[: len(ACCOUNT_COLUMNS)]) == ACCOUNT_COLUMNS
    assert all(c in ds.posts.columns for c in POST_COLUMNS)
    gt = ds.ground_truth
    assert gt is not None
    counts = gt["campaign"].value_counts().to_dict()
    assert counts["amplifier"] == cfg.n_amplifier
    assert counts["copypasta"] == cfg.n_copypasta
    assert counts["hashtag_hijack"] == cfg.n_hijack
    assert counts["organic"] == cfg.n_organic
    assert (gt["cohort"] == "breaking_news_spike").sum() == cfg.n_spike
    # Every post lies inside the window and every repost points to an existing post.
    start = int(ds.posts["ts"].min())
    assert int(ds.posts["ts"].max()) - start < cfg.days * 86_400
    reposts = ds.posts.loc[ds.posts["repost_of"] != "", "repost_of"]
    assert set(reposts) <= set(ds.posts["post_id"])


def test_organic_activity_is_heavy_tailed(tmp_path: Path) -> None:
    generate_to_dir(GeneratorConfig(seed=5, **SMALL), tmp_path)
    ds = read_dataset(tmp_path)
    per_acc = ds.posts.groupby("account_id").size()
    assert per_acc.max() > 10 * per_acc.median()
