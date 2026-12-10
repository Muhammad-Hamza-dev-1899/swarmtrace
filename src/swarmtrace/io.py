"""Reading and writing SwarmTrace datasets and artefacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from swarmtrace.schema import (
    ACCOUNT_COLUMNS,
    GROUND_TRUTH_COLUMNS,
    POST_COLUMNS,
    Dataset,
    SchemaError,
    validate_columns,
)

ISO_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


def to_iso(ts: pd.Series) -> pd.Series:
    """Format Unix seconds as ISO-8601 UTC strings."""
    return pd.to_datetime(ts, unit="s", utc=True).dt.strftime(ISO_FORMAT)


def parse_iso(values: pd.Series) -> pd.Series:
    """Parse ISO-8601 UTC strings into Unix seconds (int64)."""
    dt = pd.to_datetime(values, utc=True, format="ISO8601")
    return (dt.astype("int64") // 10**9).astype("int64")


def read_dataset(data_dir: str | Path, with_ground_truth: bool = True) -> Dataset:
    """Load ``accounts.csv``, ``posts.csv`` and (optionally) ``ground_truth.csv``.

    Args:
        data_dir: Directory containing the CSV files.
        with_ground_truth: Load ``ground_truth.csv`` if present.

    Returns:
        A :class:`Dataset` whose ``posts`` include an int64 ``ts`` column and whose
        ``accounts`` include an int64 ``created_ts`` column.
    """
    data_dir = Path(data_dir)
    acc_path, post_path = data_dir / "accounts.csv", data_dir / "posts.csv"
    if not acc_path.exists() or not post_path.exists():
        raise FileNotFoundError(f"{data_dir} must contain accounts.csv and posts.csv")
    str_cols = {"account_id": str, "username": str, "display_name": str, "bio": str}
    accounts = pd.read_csv(acc_path, dtype=str_cols, keep_default_na=False)
    validate_columns(accounts, ACCOUNT_COLUMNS, "accounts.csv")
    post_dtypes = {c: str for c in ("post_id", "account_id", "text", "hashtags", "urls")}
    post_dtypes["repost_of"] = str
    posts = pd.read_csv(post_path, dtype=post_dtypes, keep_default_na=False)
    validate_columns(posts, POST_COLUMNS, "posts.csv")

    accounts["followers"] = pd.to_numeric(accounts["followers"]).astype("int64")
    accounts["following"] = pd.to_numeric(accounts["following"]).astype("int64")
    accounts["default_profile_image"] = (
        accounts["default_profile_image"].astype(str).str.lower().isin(["true", "1", "yes"])
    )
    accounts["created_ts"] = parse_iso(accounts["created_at"])
    posts["ts"] = parse_iso(posts["timestamp"])
    unknown = set(posts["account_id"]) - set(accounts["account_id"])
    if unknown:
        raise SchemaError(f"posts.csv references {len(unknown)} unknown account ids")

    ground_truth = None
    gt_path = data_dir / "ground_truth.csv"
    if with_ground_truth and gt_path.exists():
        ground_truth = pd.read_csv(gt_path, dtype=str, keep_default_na=False)
        validate_columns(ground_truth, ["account_id", "campaign"], "ground_truth.csv")
        if "cohort" not in ground_truth.columns:
            ground_truth["cohort"] = np.where(
                ground_truth["campaign"] == "organic", "normal", "campaign"
            )
    return Dataset(accounts=accounts, posts=posts, ground_truth=ground_truth)


def write_dataset(ds: Dataset, out_dir: str | Path) -> None:
    """Write a dataset to CSV files using the public schema (deterministic formatting)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ds.accounts[ACCOUNT_COLUMNS].to_csv(out_dir / "accounts.csv", index=False, lineterminator="\n")
    ds.posts[POST_COLUMNS].to_csv(out_dir / "posts.csv", index=False, lineterminator="\n")
    if ds.ground_truth is not None:
        ds.ground_truth[GROUND_TRUTH_COLUMNS].to_csv(
            out_dir / "ground_truth.csv", index=False, lineterminator="\n"
        )


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serialisable")


def write_json(obj: Any, path: str | Path) -> None:
    """Write ``obj`` as pretty, UTF-8 JSON (numpy types handled)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False, default=_json_default)
        fh.write("\n")


def read_json(path: str | Path) -> Any:
    """Read a JSON file."""
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)
