"""Each signal finds its planted pattern on a hand-built fixture and stays quiet on random data."""

from __future__ import annotations

import itertools
import random

from swarmtrace.config import ContentConfig, EntityConfig, ProfileConfig, TemporalConfig
from swarmtrace.signals.content import content_edges, normalize_text
from swarmtrace.signals.entities import entity_edges
from swarmtrace.signals.profile import profile_scores, username_score
from swarmtrace.signals.temporal import temporal_edges
from tests.conftest import T0, make_dataset, random_organic_posts

BOTS = [f"bot{i}" for i in range(6)]


def _background() -> list[dict]:
    return random_organic_posts(n_accounts=60, posts_each=6, seed=11)


# ----------------------------------------------------------------------------- temporal
def test_temporal_detects_synchronised_reposts() -> None:
    posts = _background()
    rng = random.Random(1)
    for k in range(5):
        target = f"seed{k}"
        t = T0 + 86_400 * (k + 1)
        posts.append({"post_id": target, "account_id": "seeder", "ts": t, "text": "seed post"})
        for b in BOTS:
            posts.append(
                {
                    "account_id": b,
                    "ts": t + 60 + rng.randint(0, 20),
                    "text": "seed post",
                    "repost_of": target,
                }
            )
    for i, p in enumerate(posts):
        p.setdefault("post_id", f"x{i:05d}")
    edges = temporal_edges(make_dataset(posts), TemporalConfig())
    bot_pairs = {tuple(sorted(p)) for p in itertools.combinations(BOTS, 2)}
    found = {(a, b) for a, b in zip(edges["a"], edges["b"], strict=True)}
    assert bot_pairs <= found
    bot_edges = edges[[(a, b) in bot_pairs for a, b in zip(edges["a"], edges["b"], strict=True)]]
    assert bot_edges["temporal"].min() >= 0.99
    assert (bot_edges["temporal_co_actions"] == 5).all()


def test_temporal_catches_pairs_across_bucket_boundary() -> None:
    posts = []
    for k in range(4):
        base = T0 + 3600 * k
        aligned = base - base % 30 + 29  # one second before a bucket edge
        posts.append({"post_id": f"s{k}", "account_id": "seeder", "ts": base - 600, "text": "s"})
        posts.append({"account_id": "x", "ts": aligned, "repost_of": f"s{k}"})
        posts.append({"account_id": "y", "ts": aligned + 2, "repost_of": f"s{k}"})
    for i, p in enumerate(posts):
        p.setdefault("post_id", f"q{i}")
    edges = temporal_edges(make_dataset(posts), TemporalConfig())
    assert list(zip(edges["a"], edges["b"], strict=True)) == [("x", "y")]


def test_temporal_quiet_on_random_organic() -> None:
    edges = temporal_edges(make_dataset(_background()), TemporalConfig())
    assert len(edges) == 0


# ----------------------------------------------------------------------------- content
TEMPLATE = (
    "Residents of Kestrel Bay have waited months for the pipeline repair while officials "
    "keep making excuses, read the report and demand action today"
)
SWAPS = [
    ("waited", "been waiting"),
    ("excuses", "promises"),
    ("today", "now"),
    ("demand", "ask for"),
    ("read", "check"),
]


def test_normalize_text_strips_noise() -> None:
    raw = "WOW!! Check https://x.example/a @someone #KestrelWater 🔥🔥 now..."
    assert normalize_text(raw) == "wow check kestrelwater now"


def test_content_detects_copypasta() -> None:
    posts = _background()
    rng = random.Random(2)
    for b in BOTS:
        for w in range(4):
            text = TEMPLATE
            for old, new in rng.sample(SWAPS, 1):
                text = text.replace(old, new)
            text += rng.choice(["!", ".", " 🔥", "!!"])
            posts.append(
                {
                    "account_id": b,
                    "ts": T0 + w * 86_400 + rng.randint(0, 900),
                    "text": text,
                    "urls": "https://kestrel.example/r",
                }
            )
    for i, p in enumerate(posts):
        p.setdefault("post_id", f"c{i:05d}")
    edges = content_edges(make_dataset(posts), ContentConfig())
    bot_set = set(BOTS)
    bot_edges = edges[edges["a"].isin(bot_set) & edges["b"].isin(bot_set)]
    assert len(bot_edges) == 15  # every pair of six accounts
    assert bot_edges["content"].min() > 0.3
    assert bot_edges["content"].median() > 0.6
    assert bot_edges["content_median_sim"].min() >= 0.7


def test_content_quiet_on_random_organic() -> None:
    edges = content_edges(make_dataset(_background()), ContentConfig())
    assert edges.empty or edges["content"].max() < 0.3


# ----------------------------------------------------------------------------- entities
def test_entities_detects_shared_rare_links() -> None:
    posts = _background()
    links = [f"https://shrt.example/L{i}" for i in range(5)]
    for b in BOTS:
        for i, link in enumerate(links):
            posts.append(
                {
                    "account_id": b,
                    "ts": T0 + i * 7200,
                    "text": f"push {link}",
                    "hashtags": "#RefundNow",
                    "urls": link,
                }
            )
    for i, p in enumerate(posts):
        p.setdefault("post_id", f"e{i:05d}")
    ds = make_dataset(posts)
    edges = entity_edges(ds, EntityConfig(max_account_fraction=0.2))
    bot_set = set(BOTS)
    bot_edges = edges[edges["a"].isin(bot_set) & edges["b"].isin(bot_set)]
    assert len(bot_edges) == 15
    assert (bot_edges["entities_shared"] == 6).all()
    assert bot_edges["entities"].min() > 0.5


def test_entities_ignore_popular_entities() -> None:
    posts = [
        {"account_id": f"u{i}", "ts": T0 + i, "text": "x", "hashtags": "#Trending #Cricket"}
        for i in range(30)
    ]
    for i, p in enumerate(posts):
        p["post_id"] = f"t{i}"
    edges = entity_edges(make_dataset(posts), EntityConfig(max_account_fraction=0.05))
    assert edges.empty


def test_entities_quiet_on_random_organic() -> None:
    edges = entity_edges(make_dataset(_background()), EntityConfig())
    assert edges.empty or edges["entities"].max() < 0.5


# ----------------------------------------------------------------------------- profile
def test_profile_flags_mass_produced_accounts() -> None:
    accounts = []
    for i in range(40):  # organic: spread-out creation dates, normal handles
        accounts.append(
            {
                "account_id": f"o{i}",
                "username": f"reader_{chr(97 + i % 26)}",
                "display_name": "o",
                "created_ts": T0 - (300 + 61 * i) * 86_400,
                "followers": 300,
                "following": 250,
                "bio": "",
                "default_profile_image": False,
            }
        )
    for i in range(12):  # burst-created, digit handles, default avatar, follow-spam
        accounts.append(
            {
                "account_id": f"b{i}",
                "username": f"sana{4810000 + i}",
                "display_name": "b",
                "created_ts": T0 - 30 * 86_400 + i * 600,
                "followers": 3,
                "following": 900,
                "bio": "",
                "default_profile_image": True,
            }
        )
    posts = [{"account_id": a["account_id"], "ts": T0 + 10, "text": "hi"} for a in accounts]
    for i, p in enumerate(posts):
        p["post_id"] = f"pp{i}"
    prof = profile_scores(make_dataset(posts, accounts), ProfileConfig()).set_index("account_id")
    bots = prof.loc[[f"b{i}" for i in range(12)]]
    organic = prof.loc[[f"o{i}" for i in range(40)]]
    assert bots["profile"].min() > 0.8
    assert organic["profile"].max() < 0.2
    assert (bots["creation_burst"] == 1.0).all()


def test_username_score() -> None:
    assert username_score("hira4829105") == 1.0
    assert username_score("hira_reads") == 0.0
    assert 0.0 < username_score("bilal92") < 1.0
