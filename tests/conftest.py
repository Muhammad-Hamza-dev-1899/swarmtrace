"""Shared fixtures: tiny hand-built datasets and a cached default-seed run."""

from __future__ import annotations

import random
from collections.abc import Iterable
from pathlib import Path

import pandas as pd
import pytest

from swarmtrace.config import GeneratorConfig, load_config
from swarmtrace.generate import TOPICS, _WorldBuilder
from swarmtrace.io import read_dataset, to_iso, write_dataset
from swarmtrace.schema import Dataset

T0 = 1_772_323_200  # 2026-03-01T00:00:00Z
REPO = Path(__file__).resolve().parents[1]


def make_dataset(
    posts: Iterable[dict[str, object]],
    accounts: Iterable[dict[str, object]] | None = None,
) -> Dataset:
    """Build a Dataset from post dicts (account rows are synthesised when not given)."""
    post_df = pd.DataFrame(list(posts))
    for col, default in [("hashtags", ""), ("urls", ""), ("repost_of", ""), ("text", "")]:
        if col not in post_df.columns:
            post_df[col] = default
        post_df[col] = post_df[col].fillna(default)
    post_df["ts"] = post_df["ts"].astype("int64")
    if "post_id" not in post_df.columns:
        post_df["post_id"] = [f"p{i:05d}" for i in range(len(post_df))]
    post_df["timestamp"] = to_iso(post_df["ts"])
    if accounts is None:
        ids = sorted(set(post_df["account_id"]))
        accounts = [
            {
                "account_id": a,
                "username": f"user_{a}",
                "display_name": a,
                "created_ts": T0 - (400 + 37 * i) * 86_400,
                "followers": 200,
                "following": 180,
                "bio": "",
                "default_profile_image": False,
            }
            for i, a in enumerate(ids)
        ]
    acc_df = pd.DataFrame(list(accounts))
    acc_df["created_at"] = to_iso(acc_df["created_ts"])
    return Dataset(accounts=acc_df, posts=post_df.reset_index(drop=True))


def random_organic_posts(n_accounts: int = 60, posts_each: int = 8, seed: int = 7) -> list[dict]:
    """Independent accounts posting varied organic text at random times over 14 days."""
    builder = _WorldBuilder(GeneratorConfig(seed=seed))
    rng = random.Random(seed)
    posts: list[dict] = []
    originals: list[str] = []
    for a in range(n_accounts):
        for _ in range(posts_each):
            text, tags, urls = builder.organic_text(rng.choice(TOPICS))
            pid = f"o{len(posts):05d}"
            posts.append(
                {
                    "post_id": pid,
                    "account_id": f"acc{a:03d}",
                    "ts": T0 + rng.randint(0, 14 * 86_400),
                    "text": text,
                    "hashtags": " ".join(tags),
                    "urls": " ".join(urls),
                    "repost_of": "",
                }
            )
            originals.append(pid)
    by_id = {p["post_id"]: p for p in posts}
    for a in range(n_accounts):  # a few independent reposts with organic delays
        for target in rng.sample(originals, 2):
            orig = by_id[target]
            if orig["account_id"] == f"acc{a:03d}":
                continue
            posts.append(
                {
                    "account_id": f"acc{a:03d}",
                    "ts": int(orig["ts"]) + rng.randint(120, 6 * 3600),
                    "text": orig["text"],
                    "repost_of": target,
                }
            )
    for i, p in enumerate(posts):
        p.setdefault("post_id", f"r{i:05d}")
    return posts


@pytest.fixture(scope="session")
def default_run(tmp_path_factory: pytest.TempPathFactory):
    """Generate the default seed-42 world once and run detection on it."""
    from swarmtrace.pipeline import detect

    cfg = load_config(REPO / "config" / "default.yaml")
    out = tmp_path_factory.mktemp("seed42")
    from swarmtrace.generate import generate_dataset

    write_dataset(generate_dataset(cfg.generator), out)
    ds = read_dataset(out)
    return ds, cfg, detect(ds, cfg)
