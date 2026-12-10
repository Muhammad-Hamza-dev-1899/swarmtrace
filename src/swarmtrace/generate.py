"""Synthetic social-media world with planted coordinated campaigns (ground truth).

Everything here is fictional: the towns (Kestrel Bay, Marhaven), the teams, the telecom
operator "NovaLink" and every account. No real people, organisations or politicians appear.

The world contains:

* ~2000 organic accounts with heavy-tailed activity, a diurnal posting curve in Asia/Karachi
  local time, non-homogeneous Poisson arrivals, varied template text and organic reposts with
  minutes-to-hours delays.
* Campaign A, *amplifier*: freshly created accounts that repost a handful of seed accounts
  within seconds of each other.
* Campaign B, *copypasta*: accounts posting one perturbed message template with the same link,
  in staggered waves.
* Campaign C, *hashtag_hijack*: bursts pushing one hashtag with rare shortened links, mixed
  with filler posts.
* Hard negatives: a breaking-news spike (~300 organic accounts, one popular hashtag, varied
  wording) and organic power users.

All randomness flows from a single seed, so the same seed reproduces identical files.
"""

from __future__ import annotations

import random
import string
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from swarmtrace.config import GeneratorConfig
from swarmtrace.io import parse_iso, to_iso, write_dataset
from swarmtrace.schema import Dataset

DAY = 86_400

# Local-hour posting intensity (Asia/Karachi). Quiet before dawn, peaks after lunch and late
# evening.
DIURNAL = np.array(
    [
        0.60,
        0.35,
        0.20,
        0.12,
        0.10,
        0.15,
        0.30,
        0.60,
        0.90,
        1.00,
        1.00,
        1.05,
        1.15,
        1.10,
        1.00,
        1.00,
        1.05,
        1.15,
        1.30,
        1.45,
        1.60,
        1.65,
        1.40,
        1.00,
    ]
)

FIRST_NAMES = [
    "areeb",
    "bilal",
    "danish",
    "eman",
    "fariha",
    "hamza",
    "hira",
    "iqra",
    "junaid",
    "kashif",
    "laiba",
    "maham",
    "nabeel",
    "omer",
    "rida",
    "saad",
    "sana",
    "talha",
    "umair",
    "zara",
    "ayesha",
    "faraz",
    "ghazal",
    "haris",
    "mahnoor",
    "noor",
    "rehan",
    "saba",
    "waqas",
    "yusra",
    "alex",
    "sam",
    "jamie",
    "riley",
    "morgan",
    "taylor",
    "casey",
    "jordan",
    "robin",
    "kai",
    "anaya",
    "zoya",
    "rayan",
    "inaya",
    "aliyan",
    "minal",
    "shayan",
    "aiza",
    "moiz",
    "hoorain",
]
WORDS = [
    "river",
    "sunny",
    "chai",
    "quiet",
    "pixel",
    "urban",
    "green",
    "maple",
    "storm",
    "lotus",
    "silver",
    "ocean",
    "falcon",
    "cedar",
    "amber",
    "nomad",
    "echo",
    "breeze",
    "comet",
    "orbit",
    "garden",
    "lantern",
    "harbor",
    "willow",
    "meadow",
    "summit",
    "velvet",
    "coral",
    "ember",
]
INTERESTS = [
    "cricket",
    "books",
    "chai",
    "coding",
    "photography",
    "street food",
    "football",
    "poetry",
    "gardening",
    "travel",
    "music",
    "running",
    "chess",
    "cooking",
    "movies",
    "history",
    "science",
    "design",
    "cycling",
    "art",
]
BIO_TEMPLATES = [
    "{a} and {b} enthusiast.",
    "Living in {place}. Into {a}.",
    "{a} | {b} | {c}",
    "Student. Loves {a}.",
    "Teacher by day, {a} by night.",
    "Opinions are my own. {a} fan.",
    "Engineer from {place}.",
    "Small business owner in {place}.",
    "Just here for the {a}.",
    "Part-time {a}, full-time {b}.",
]
PLACES = ["Kestrel Bay", "Marhaven", "Lumen Heights", "Sarsabz Town", "Old Quarry", "Tilla Park"]
AREAS = [
    "Block 7",
    "Canal View",
    "Old Quarry Road",
    "Lumen Heights",
    "Sarsabz Town",
    "Tilla Park",
    "Harbour Lane",
    "North Ridge",
    "Mill Colony",
    "Station Square",
    "Riverside",
    "Gulzar Phase 2",
]
OPENERS = [
    "Honestly,",
    "Update:",
    "Just saw this:",
    "So",
    "Okay so",
    "Not gonna lie,",
    "Quick note:",
    "FYI",
    "Heads up,",
    "Wow,",
    "Hmm,",
    "Well,",
    "Can confirm,",
    "Reminder:",
    "Fun fact:",
    "Morning!",
    "Late night thought:",
    "Small win today:",
    "PSA:",
    "Random but",
    "Lol",
    "Real talk:",
    "Ngl",
    "Seriously,",
    "In other news,",
    "",
]
CLOSERS = [
    "anyone else?",
    "thoughts?",
    "what a day.",
    "not impressed.",
    "fingers crossed.",
    "so proud!",
    "this city never changes.",
    "let's see how it goes.",
    "unbelievable.",
    "kind of expected tbh.",
    "great work everyone.",
    "please share if useful.",
    "sigh.",
    "can't wait.",
    "send help.",
    "loving it.",
    "back to work now.",
    "who's with me?",
    "made my evening.",
    "that's all for today.",
    "more updates later.",
    "stay safe out there.",
    "mixed feelings about this.",
    "I need coffee.",
    "brb.",
]
EMOJI = ["🙂", "😅", "🔥", "🙏", "😂", "👏", "💧", "🏏", "📚", "☕", "😤", "🤞", "✨", "😴"]
NEWS_SITES = ["kestrelnews.example", "marhaventimes.example", "citypulse.example"]
SHORTENER = "shrt.example"


@dataclass(frozen=True)
class Topic:
    """An organic conversation topic with templates, slot vocabulary and popular hashtags."""

    key: str
    hashtags: tuple[str, ...]
    templates: tuple[str, ...]
    slots: dict[str, tuple[str, ...]] = field(default_factory=dict)


TOPICS: tuple[Topic, ...] = (
    Topic(
        "water",
        ("#KestrelWater", "#WaterSupply"),
        (
            "the water supply in {area} has been {state} since {when}",
            "no water in {area} again {when}, {feeling}",
            "the tanker for {area} finally showed up {when}",
            "water pressure in {area} is {state} {when}",
            "Kestrel Bay Water Authority says repairs near {area} will take {span}",
            "filled {count} buckets before the supply in {area} went {state}",
        ),
        {
            "state": ("off", "patchy", "weak", "back", "fine", "unpredictable", "low"),
            "when": (
                "this morning",
                "since yesterday",
                "tonight",
                "all week",
                "after Fajr",
                "around noon",
                "for two days",
            ),
            "feeling": ("tired of this", "need a plan", "so frustrating", "managing somehow"),
            "span": ("two days", "a week", "until Friday", "a few hours", "48 hours"),
            "count": ("three", "five", "six", "ten", "two"),
        },
    ),
    Topic(
        "cricket",
        ("#MAVvKIT", "#CricketNight"),
        (
            "{player} {feat} in the {phase} tonight",
            "the Mavericks need {count} runs off the last {overs} overs",
            "that {shot} from {player} was {quality}",
            "watching the Kestrel Kites bowl in the {phase}, {feeling}",
            "the crowd at Marhaven Oval is {quality} right now",
            "{player} dropped a sitter in the {phase}, {feeling}",
        ),
        {
            "player": ("Daniyal", "Ibtisam", "Corwin", "Asfand", "Theo", "Rumaan", "Wahaj"),
            "feat": (
                "hit a huge six",
                "took two wickets",
                "bowled a maiden",
                "ran out a batter",
                "smashed a fifty",
            ),
            "phase": ("powerplay", "middle overs", "death overs", "final over", "chase"),
            "count": ("eighteen", "thirty", "twelve", "forty", "nine"),
            "overs": ("two", "three", "five", "four"),
            "shot": ("cover drive", "pull shot", "reverse sweep", "lofted drive", "scoop"),
            "quality": ("unreal", "electric", "so clean", "pure class", "wild"),
            "feeling": ("nervous", "loving it", "can't watch", "heart rate up"),
        },
    ),
    Topic(
        "telecom",
        ("#NovaLinkDown", "#NetworkOutage"),
        (
            "NovaLink data has been {state} in {area} {when}",
            "no signal on NovaLink near {area} {when}, {feeling}",
            "NovaLink support said the outage in {area} will be fixed in {span}",
            "called NovaLink {count} times about the outage, {feeling}",
            "internet in {area} is {state} again {when}",
        ),
        {
            "state": ("down", "crawling", "patchy", "back", "dead", "barely working"),
            "when": ("since morning", "all day", "for hours", "tonight", "since Tuesday"),
            "feeling": ("working from a cafe", "so annoying", "lost a meeting", "classic"),
            "span": ("six hours", "a day", "48 hours", "the weekend", "a few hours"),
            "count": ("three", "four", "five", "seven"),
        },
    ),
    Topic(
        "exams",
        ("#MBSEResults", "#ExamResults"),
        (
            "results for the Marhaven Board exams are out, {feeling}",
            "my cousin scored {score} in {subject}, {feeling}",
            "the {subject} paper this year was {quality}",
            "the board website crashed {when} while checking results",
            "congrats to everyone who passed {subject} {when}",
            "rechecking forms for {subject} close in {span}",
        ),
        {
            "feeling": ("so relieved", "proud moment", "mixed results", "phew", "nervous"),
            "score": ("an A", "92 percent", "full marks", "a B plus", "88 percent"),
            "subject": ("physics", "maths", "chemistry", "English", "biology", "Urdu"),
            "quality": ("tough", "fair", "lengthy", "surprisingly easy", "tricky"),
            "when": ("this morning", "at midnight", "today", "an hour ago"),
            "span": ("a week", "ten days", "three days"),
        },
    ),
    Topic(
        "weather",
        ("#MarhavenRain", "#Monsoon"),
        (
            "heavy rain in {area} {when}, {feeling}",
            "the roads near {area} are {state} after the rain",
            "forecast says {weather} for Marhaven {when}",
            "it is {temp} degrees in {area} {when}",
        ),
        {
            "when": ("this evening", "right now", "since noon", "tomorrow", "all night"),
            "feeling": ("chai time", "stay indoors", "love this weather", "power is out"),
            "state": ("flooded", "jammed", "slippery", "clear again"),
            "weather": ("thunderstorms", "light showers", "a heatwave", "strong winds"),
            "temp": ("38", "41", "29", "33", "24"),
        },
    ),
    Topic(
        "traffic",
        ("#RingRoad", "#Traffic"),
        (
            "Ring Road near {area} is {state} {when}",
            "took {span} to get past {area}, {feeling}",
            "new signal at {area} is {quality}",
            "the bus to {area} was {span} late {when}",
        ),
        {
            "state": ("jammed", "moving", "closed", "clear", "a parking lot"),
            "when": ("this morning", "tonight", "at rush hour", "again"),
            "span": ("forty minutes", "an hour", "twenty minutes", "ages"),
            "feeling": ("never again", "podcast saved me", "send help", "late for work"),
            "quality": ("actually helping", "making it worse", "pointless", "a good idea"),
        },
    ),
    Topic(
        "food",
        ("#FoodieMarhaven", "#ChaiTime"),
        (
            "tried the {dish} at a new place in {area}, {quality}",
            "best {dish} in Marhaven is still near {area}",
            "made {dish} at home {when}, {feeling}",
            "the chai stall at {area} is {quality}",
        ),
        {
            "dish": ("biryani", "nihari", "karahi", "samosas", "paratha rolls", "falooda"),
            "quality": ("ten out of ten", "overrated", "worth the queue", "underrated gem"),
            "when": ("tonight", "for iftar", "this weekend", "for lunch"),
            "feeling": ("nailed it", "needs practice", "family approved"),
        },
    ),
    Topic(
        "tech",
        ("#MarhavenDevs", "#TechMeetup"),
        (
            "great talk on {tech} at the meetup in {area}",
            "spent {span} debugging {tech}, {feeling}",
            "anyone hiring {role}s in Marhaven?",
            "the {tech} workshop {when} was {quality}",
        ),
        {
            "tech": ("Python", "Rust", "databases", "mobile apps", "cloud costs", "testing"),
            "span": ("all night", "three hours", "two days", "the weekend"),
            "feeling": ("worth it", "send coffee", "finally fixed", "still broken"),
            "role": ("junior developer", "designer", "data analyst", "QA engineer"),
            "when": ("yesterday", "on Saturday", "tonight", "last week"),
            "quality": ("packed", "really useful", "too short", "brilliant"),
        },
    ),
    Topic(
        "books",
        ("#BookFair2026", "#Reading"),
        (
            "picked up {count} books at the Marhaven book fair",
            "currently reading a {genre} novel, {feeling}",
            "the book fair in {area} is {quality} {when}",
            "finished a {genre} book in {span}",
        ),
        {
            "count": ("three", "five", "two", "seven"),
            "genre": ("mystery", "history", "sci-fi", "poetry", "fantasy", "biography"),
            "feeling": ("can't put it down", "slow start", "loving it", "mixed feelings"),
            "quality": ("crowded", "lovely", "bigger than last year", "worth visiting"),
            "when": ("today", "this weekend", "tonight", "on Sunday"),
            "span": ("two days", "one sitting", "a week"),
        },
    ),
)
TOPIC_WEIGHTS = np.array([1.4, 1.2, 1.1, 1.0, 0.8, 0.8, 0.9, 0.6, 0.6])

# Breaking-news spike (hard negative): the fictional Marhaven Mavericks win a final.
SPIKE_HASHTAG = "#MavericksWin"
SPIKE_TEMPLATES = (
    "the Mavericks just won the final off the last ball",
    "Daniyal with a last-ball six to win the final for Marhaven",
    "Marhaven Mavericks are champions",
    "what a finish, Mavericks win by {margin}",
    "the whole of {area} is celebrating the Mavericks win",
    "still shaking after that final over",
    "I knew the Mavericks would pull it off",
    "fireworks over {area} for the Mavericks",
    "best final I have ever watched",
    "the Kites fought hard but the Mavericks deserved it",
    "my neighbours in {area} are honking horns for the Mavericks",
    "never doubted Daniyal for a second",
)
SPIKE_SLOTS = {"margin": ("one wicket", "two runs", "four runs", "one run")}

# Campaign B: one message template, perturbed per post.
COPYPASTA_URL = "https://kestrel-watch.example/pipeline-report"
COPYPASTA_TAG = "#FixThePipesNow"
COPYPASTA_SENTENCES = (
    "Kestrel Bay residents have waited {months} for the main pipeline repair while the Water "
    "Authority keeps making excuses",
    "Enough is enough, read the independent report and demand action today",
)
COPYPASTA_SYNONYMS = {
    "residents": ("families", "citizens", "people"),
    "waited": ("been waiting",),
    "excuses": ("empty promises", "lame excuses"),
    "Enough is enough": ("We are fed up", "No more waiting"),
    "read": ("check", "see"),
    "independent": ("leaked",),
    "demand": ("ask for",),
    "today": ("now", "right now"),
    "keeps making": ("keeps offering", "keeps giving"),
}
COPYPASTA_MONTHS = ("eight months", "months", "almost a year")

# Campaign C: hashtag push with shortened links.
HIJACK_TAG = "#NovaLinkRefundNow"
HIJACK_TEMPLATES = (
    "{verb} NovaLink to refund every customer for the outage",
    "NovaLink owes us a refund, {verb2}",
    "we pay every month and get nothing, refund now",
    "if you lost work in the outage you deserve a refund",
    "NovaLink refund petition is live, {verb2}",
    "keep the hashtag trending until NovaLink responds",
    "{count} days of outage and still no refund",
    "time to make NovaLink listen, refunds for all",
    "share this until NovaLink pays up",
)
HIJACK_SLOTS = {
    "verb": ("Tell", "Ask", "Push", "Remind"),
    "verb2": ("sign and share", "spread the word", "retweet this", "add your name"),
    "count": ("three", "four", "five", "six"),
}


@dataclass
class _Post:
    uid: int
    account: int
    ts: int
    text: str
    hashtags: list[str]
    urls: list[str]
    repost_of: int = -1


@dataclass
class _Account:
    idx: int
    username: str
    display_name: str
    created_ts: int
    followers: int
    following: int
    bio: str
    default_image: bool
    campaign: str = "organic"
    cohort: str = "normal"


class _WorldBuilder:
    """Stateful builder; every random draw comes from ``self.rng`` / ``self.py``."""

    def __init__(self, cfg: GeneratorConfig) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.py = random.Random(cfg.seed)
        self.start = int(parse_iso(pd.Series([cfg.start])).iloc[0])
        self.end = self.start + cfg.days * DAY
        self.accounts: list[_Account] = []
        self.posts: list[_Post] = []
        self.usernames: set[str] = set()
        # Per-minute intensity over the window for diurnal sampling.
        minutes = np.arange(cfg.days * 24 * 60)
        local_hour = ((minutes // 60) + round(cfg.tz_offset_hours)) % 24
        weights = DIURNAL[local_hour]
        self.minute_cdf = np.cumsum(weights) / weights.sum()
        self.article_pool = self._build_articles()
        self.niche_tags = self._build_niche_tags(500)

    # ------------------------------------------------------------------ helpers
    def _uid(self) -> int:
        return len(self.posts)

    def _sample_times(self, n: int) -> np.ndarray:
        """Draw ``n`` timestamps from the diurnal intensity over the whole window."""
        u = self.rng.random(n)
        minute = np.searchsorted(self.minute_cdf, u, side="right")
        minute = np.minimum(minute, len(self.minute_cdf) - 1)
        return self.start + minute * 60 + self.rng.integers(0, 60, size=n)

    def _sample_time_on_day(self, day: int, earliest_hour: int = 9, latest_hour: int = 22) -> int:
        """Draw a timestamp on window day ``day`` between local hours (diurnal-weighted)."""
        hours = np.arange(earliest_hour, latest_hour)
        w = DIURNAL[hours] / DIURNAL[hours].sum()
        hour = int(self.rng.choice(hours, p=w))
        utc_hour = hour - self.cfg.tz_offset_hours
        return int(self.start + day * DAY + utc_hour * 3600 + self.rng.integers(0, 3600))

    def _unique_username(self, base: str) -> str:
        name = base
        while name in self.usernames:
            name = f"{base}{self.py.randint(0, 99)}"
        self.usernames.add(name)
        return name

    def _bio(self) -> str:
        if self.py.random() < 0.25:
            return ""
        a, b, c = self.py.sample(INTERESTS, 3)
        return self.py.choice(BIO_TEMPLATES).format(a=a, b=b, c=c, place=self.py.choice(PLACES))

    def _build_articles(self) -> dict[str, list[str]]:
        pool: dict[str, list[str]] = {}
        for topic in TOPICS:
            urls = []
            for i in range(60):
                site = NEWS_SITES[i % len(NEWS_SITES)]
                urls.append(f"https://{site}/{topic.key}/story-{1000 + i * 7}")
            pool[topic.key] = urls
        return pool

    def _build_niche_tags(self, n: int) -> list[str]:
        tags: list[str] = []
        seen: set[str] = set()
        while len(tags) < n:
            tag = "#" + self.py.choice(WORDS).title() + self.py.choice(WORDS).title()
            if tag not in seen:
                seen.add(tag)
                tags.append(tag)
        return tags

    def _propensities(self, n: int, mean: float) -> np.ndarray:
        """Per-member participation probabilities ~ Beta with the given mean.

        Some members are diligent, some only part-time, which makes recall non-trivial.
        """
        k = self.cfg.campaign_propensity_concentration
        return self.rng.beta(mean * k, (1.0 - mean) * k, size=n)

    def _short_link(self) -> str:
        code = "".join(self.py.choices(string.ascii_letters + string.digits, k=6))
        return f"https://{SHORTENER}/{code}"

    @staticmethod
    def _fill(template: str, slots: dict[str, tuple[str, ...]], py: random.Random) -> str:
        values = {k: py.choice(v) for k, v in slots.items() if "{" + k + "}" in template}
        if "{area}" in template:
            values["area"] = py.choice(AREAS)
        return template.format(**values)

    # ------------------------------------------------------------------ text
    def organic_text(self, topic: Topic | None = None) -> tuple[str, list[str], list[str]]:
        """Compose a varied organic post: opener + 1-2 topic sentences + closer + extras."""
        py = self.py
        if topic is None:
            topic = TOPICS[int(self.rng.choice(len(TOPICS), p=TOPIC_WEIGHTS / TOPIC_WEIGHTS.sum()))]
        sentence = self._fill(py.choice(topic.templates), topic.slots, py)
        parts = [py.choice(OPENERS), sentence + py.choice([".", ",", " -", "!", ""])]
        if py.random() < 0.35:
            parts.append(self._fill(py.choice(topic.templates), topic.slots, py) + ".")
        if py.random() < 0.7:
            parts.append(py.choice(CLOSERS))
        else:
            parts[-1] = parts[-1].rstrip(", -")
        if py.random() < 0.15:
            parts.append(f"@{py.choice(FIRST_NAMES)}_{py.choice(WORDS)}")
        if py.random() < 0.3:
            parts.append(py.choice(EMOJI))
        hashtags: list[str] = []
        if py.random() < 0.6:
            hashtags.append(py.choice(topic.hashtags))
            if py.random() < 0.2:
                other = [h for h in topic.hashtags if h not in hashtags]
                hashtags.extend(other[:1])
        if py.random() < 0.08:
            hashtags.append(py.choice(self.niche_tags))
        urls: list[str] = []
        r = py.random()
        if r < 0.22:
            articles = self.article_pool[topic.key]
            # Zipf-like popularity of articles within a topic.
            rank = min(int(self.rng.zipf(1.4)) - 1, len(articles) - 1)
            urls.append(articles[rank])
        elif r < 0.26:
            urls.append(self._short_link())
        text = " ".join(p for p in parts if p)
        text = text[0].upper() + text[1:]
        if hashtags:
            text += " " + " ".join(hashtags)
        if urls:
            text += " " + " ".join(urls)
        return text, hashtags, urls

    # ------------------------------------------------------------------ accounts
    def add_organic_accounts(self) -> None:
        cfg, py, rng = self.cfg, self.py, self.rng
        lo = int(parse_iso(pd.Series(["2017-01-01T00:00:00Z"])).iloc[0])
        hi = self.start - 20 * DAY
        for _ in range(cfg.n_organic):
            first = py.choice(FIRST_NAMES)
            style = py.random()
            if style < 0.3:
                base = f"{first}_{py.choice(WORDS)}"
            elif style < 0.55:
                base = f"{first}{py.randint(80, 99)}"
            elif style < 0.75:
                base = f"{first}.{py.choice(string.ascii_lowercase)}"
            elif style < 0.97:
                base = f"the_{first}_{py.choice(INTERESTS).replace(' ', '')}"
            else:  # some legitimately auto-generated looking handles
                base = f"{first}{py.randint(100000, 9999999)}"
            followers = int(rng.lognormal(np.log(180), 1.4))
            following = int(rng.lognormal(np.log(220), 0.9))
            self.accounts.append(
                _Account(
                    idx=len(self.accounts),
                    username=self._unique_username(base),
                    display_name=f"{first.title()} {py.choice(string.ascii_uppercase)}.",
                    created_ts=int(rng.integers(lo, hi)),
                    followers=followers,
                    following=following,
                    bio=self._bio(),
                    default_image=py.random() < 0.04,
                )
            )

    def _campaign_account(
        self,
        campaign: str,
        username: str,
        created_ts: int,
        followers: int,
        following: int,
        default_image: bool,
        bio: str,
    ) -> _Account:
        first = username.rstrip(string.digits).split("_")[0]
        acc = _Account(
            idx=len(self.accounts),
            username=self._unique_username(username),
            display_name=first.title()[:12] or "User",
            created_ts=created_ts,
            followers=followers,
            following=following,
            bio=bio,
            default_image=default_image,
            campaign=campaign,
            cohort="campaign",
        )
        self.accounts.append(acc)
        return acc

    # ------------------------------------------------------------------ organic activity
    def _rate(self) -> float:
        return float(
            self.rng.lognormal(np.log(self.cfg.organic_rate_median), self.cfg.organic_rate_sigma)
        )

    def add_organic_posts(self, account_ids: list[int], counts: np.ndarray) -> list[int]:
        """Create original posts; returns the number of repost actions owed per account."""
        owed: list[int] = []
        for acc_id, n in zip(account_ids, counts, strict=True):
            n = int(n)
            n_repost = int(self.rng.binomial(n, self.cfg.organic_repost_prob))
            owed.append(n_repost)
            times = np.sort(self._sample_times(n - n_repost))
            for ts in times:
                text, tags, urls = self.organic_text()
                self.posts.append(_Post(self._uid(), acc_id, int(ts), text, tags, urls))
        return owed

    def add_reposts(self, account_ids: list[int], owed: list[int]) -> None:
        """Organic reposts of popular posts with minutes-to-hours delays."""
        originals = [p for p in self.posts if p.repost_of < 0]
        if not originals:
            return
        followers = np.array([self.accounts[p.account].followers for p in originals], float)
        weights = np.power(followers + 1.0, 0.85)
        cdf = np.cumsum(weights) / weights.sum()
        median = self.cfg.repost_delay_median_min * 60.0
        for acc_id, n in zip(account_ids, owed, strict=True):
            done: set[int] = set()
            attempts = 0
            while len(done) < n and attempts < n * 6:
                attempts += 1
                k = int(np.searchsorted(cdf, self.rng.random(), side="right"))
                target = originals[min(k, len(originals) - 1)]
                if target.account == acc_id or target.uid in done:
                    continue
                delay = max(45.0, self.rng.lognormal(np.log(median), self.cfg.repost_delay_sigma))
                ts = int(target.ts + delay)
                if ts >= self.end:
                    continue
                done.add(target.uid)
                self.posts.append(
                    _Post(self._uid(), acc_id, ts, target.text, [], [], repost_of=target.uid)
                )

    # ------------------------------------------------------------------ hard negatives
    def add_spike(self, spike_accounts: list[int]) -> None:
        """Breaking-news spike: many organic accounts, one popular hashtag, varied wording."""
        cfg, py, rng = self.cfg, self.py, self.rng
        t0 = self._sample_time_on_day(int(cfg.days * 0.62), 19, 21)
        news_url = f"https://{NEWS_SITES[0]}/cricket/mavericks-win-final"
        # A handful of viral posts get reposted by many spike accounts.
        viral: list[_Post] = []
        broadcasters = sorted(spike_accounts, key=lambda a: -self.accounts[a].followers)[:4]
        for b in broadcasters:
            text = (
                self._fill(py.choice(SPIKE_TEMPLATES), SPIKE_SLOTS, py).capitalize()
                + f"! {SPIKE_HASHTAG} {news_url}"
            )
            post = _Post(
                self._uid(), b, t0 + int(rng.integers(30, 600)), text, [SPIKE_HASHTAG], [news_url]
            )
            self.posts.append(post)
            viral.append(post)
        horizon = cfg.spike_hours * 3600
        for acc in spike_accounts:
            n = 1 + int(rng.poisson(1.2))
            for _ in range(n):
                dt = min(rng.exponential(horizon / 3.0), horizon)
                topic_cricket = TOPICS[1]
                parts = [
                    py.choice(OPENERS),
                    self._fill(py.choice(SPIKE_TEMPLATES), SPIKE_SLOTS, py),
                ]
                if py.random() < 0.5:
                    parts.append(
                        self._fill(py.choice(topic_cricket.templates), topic_cricket.slots, py)
                        + "."
                    )
                if py.random() < 0.6:
                    parts.append(py.choice(CLOSERS))
                if py.random() < 0.5:
                    parts.append(py.choice(EMOJI))
                tags = [SPIKE_HASHTAG]
                if py.random() < 0.3:
                    tags.append(py.choice(topic_cricket.hashtags))
                urls = [news_url] if py.random() < 0.2 else []
                text = " ".join(p for p in parts if p)
                text = text[0].upper() + text[1:] + " " + " ".join(tags + urls)
                self.posts.append(_Post(self._uid(), acc, int(t0 + dt), text, tags, urls))
            if py.random() < 0.45:
                target = py.choice(viral)
                if target.account != acc:
                    delay = max(40.0, rng.lognormal(np.log(15 * 60), 1.0))
                    self.posts.append(
                        _Post(
                            self._uid(),
                            acc,
                            int(target.ts + delay),
                            target.text,
                            [],
                            [],
                            repost_of=target.uid,
                        )
                    )

    # ------------------------------------------------------------------ campaigns
    def add_amplifier(self, seeds: list[int]) -> list[int]:
        """Campaign A: burst-created accounts reposting seed posts within seconds."""
        cfg, py, rng = self.cfg, self.py, self.rng
        created0 = self.start - int(rng.integers(35, 60)) * DAY
        members: list[int] = []
        for _ in range(cfg.n_amplifier):
            first = py.choice(FIRST_NAMES)
            if py.random() < cfg.amplifier_repurposed_frac:
                # Older, repurposed (e.g. bought) account: profile looks ordinary.
                acc = self._campaign_account(
                    "amplifier",
                    f"{first}_{py.choice(WORDS)}",
                    created_ts=self.start - int(rng.integers(400, 2500)) * DAY,
                    followers=int(rng.lognormal(np.log(150), 0.8)),
                    following=int(rng.lognormal(np.log(250), 0.6)),
                    default_image=py.random() < 0.15,
                    bio=self._bio(),
                )
                members.append(acc.idx)
                continue
            digits = py.randint(6, 8)
            name = first + "".join(py.choices(string.digits, k=digits))
            acc = self._campaign_account(
                "amplifier",
                name,
                created_ts=created0 + int(rng.integers(0, 3 * DAY)),
                followers=int(rng.integers(0, 45)),
                following=int(rng.integers(250, 1600)),
                default_image=py.random() < 0.9,
                bio="" if py.random() < 0.6 else self._bio(),
            )
            members.append(acc.idx)
        propensity = self._propensities(len(members), cfg.amplifier_participation)
        exams = TOPICS[3]
        for e in range(cfg.amplifier_events):
            day = int(e * cfg.days / cfg.amplifier_events)
            seed = seeds[e % len(seeds)]
            ts = self._sample_time_on_day(day)
            text = (
                self._fill(py.choice(exams.templates), exams.slots, py).capitalize()
                + ". The board owes students answers. "
                + py.choice(exams.hashtags)
            )
            seed_post = _Post(self._uid(), seed, ts, text, [exams.hashtags[0]], [])
            self.posts.append(seed_post)
            t0 = ts + int(rng.integers(30, 300))
            spread = float(rng.uniform(8.0, cfg.amplifier_max_spread_s))
            for m, p_m in zip(members, propensity, strict=True):
                if py.random() > p_m:
                    continue
                offset = rng.uniform(0.0, spread)
                if py.random() < cfg.amplifier_sloppy_prob:
                    offset += rng.uniform(120.0, 1800.0)
                self.posts.append(
                    _Post(self._uid(), m, int(t0 + offset), text, [], [], repost_of=seed_post.uid)
                )
        return members

    def _perturb_copypasta(self) -> str:
        py = self.py
        s1 = COPYPASTA_SENTENCES[0].format(months=py.choice(COPYPASTA_MONTHS))
        s2 = COPYPASTA_SENTENCES[1]
        text = f"{s1}. {s2}"
        keys = sorted(COPYPASTA_SYNONYMS)
        for key in py.sample(keys, py.randint(1, 3)):
            if key in text:
                text = text.replace(key, py.choice(COPYPASTA_SYNONYMS[key]), 1)
        if py.random() < 0.3:  # word order: swap the two sentences
            first, second = text.split(". ", 1)
            text = f"{second[0].upper()}{second[1:]}. {first}"
        punct = py.choice([".", "!", "!!", "...", ""])
        text = text + punct
        if py.random() < 0.25:
            text = text.replace(",", "", 1)
        if py.random() < 0.2:
            text = text.replace("enough", "ENOUGH").replace("today", "TODAY")
        if py.random() < 0.6:
            text = f"{text} {py.choice(EMOJI)}"
        if py.random() < 0.3:
            text = f"{py.choice(EMOJI)} {text}"
        return f"{text} {COPYPASTA_TAG} #KestrelWater {COPYPASTA_URL}"

    def add_copypasta(self) -> list[int]:
        """Campaign B: one perturbed template + the same link, staggered waves."""
        cfg, py, rng = self.cfg, self.py, self.rng
        created0 = self.start - int(rng.integers(20, 30)) * DAY
        members: list[int] = []
        for _ in range(cfg.n_copypasta):
            name = f"{py.choice(WORDS)}{py.choice(WORDS)}{py.randint(10, 99)}"
            acc = self._campaign_account(
                "copypasta",
                name,
                created_ts=created0 + int(rng.integers(0, 6 * DAY)),
                followers=int(rng.integers(5, 160)),
                following=int(rng.integers(100, 800)),
                default_image=py.random() < 0.5,
                bio=self._bio(),
            )
            members.append(acc.idx)
        propensity = self._propensities(len(members), cfg.copypasta_participation)
        for w in range(cfg.copypasta_waves):
            day = int((w + 0.5) * cfg.days / cfg.copypasta_waves)
            t0 = self._sample_time_on_day(day)
            for m, p_m in zip(members, propensity, strict=True):
                if py.random() > p_m:
                    continue
                ts = int(t0 + rng.uniform(0, cfg.copypasta_stagger_min * 60))
                self.posts.append(
                    _Post(
                        self._uid(),
                        m,
                        ts,
                        self._perturb_copypasta(),
                        [COPYPASTA_TAG, "#KestrelWater"],
                        [COPYPASTA_URL],
                    )
                )
        return members

    def add_hijack(self, adopters: list[int]) -> list[int]:
        """Campaign C: hashtag bursts with rare shortened links, plus filler posts."""
        cfg, py, rng = self.cfg, self.py, self.rng
        lo = self.start - 220 * DAY
        members: list[int] = []
        for _ in range(cfg.n_hijack):
            first = py.choice(FIRST_NAMES)
            name = f"{first}_{py.choice(WORDS)}"
            if py.random() < 0.6:
                name += str(py.randint(10, 9999))
            acc = self._campaign_account(
                "hashtag_hijack",
                name,
                created_ts=lo + int(rng.integers(0, 150 * DAY)),
                followers=int(rng.lognormal(np.log(90), 0.8)),
                following=int(rng.integers(150, 900)),
                default_image=py.random() < 0.3,
                bio=self._bio(),
            )
            members.append(acc.idx)
        telecom = TOPICS[2]
        propensity = self._propensities(len(members), cfg.hijack_participation)
        all_links: list[str] = []
        for b in range(cfg.hijack_bursts):
            day = int((b + 0.25) * cfg.days / cfg.hijack_bursts)
            t0 = self._sample_time_on_day(day, 11, 21)
            duration = rng.uniform(3600, 7200)
            links = [self._short_link() for _ in range(cfg.hijack_links_per_burst)]
            all_links.extend(links)
            for m, p_m in zip(members, propensity, strict=True):
                if py.random() > p_m:
                    continue
                for _ in range(1 + int(rng.poisson(2.5))):
                    ts = int(t0 + rng.uniform(0, duration))
                    if py.random() < 0.2:  # filler post to look human
                        text, tags, urls = self.organic_text()
                        self.posts.append(_Post(self._uid(), m, ts, text, tags, urls))
                        continue
                    parts = [
                        py.choice(OPENERS),
                        self._fill(py.choice(HIJACK_TEMPLATES), HIJACK_SLOTS, py),
                    ]
                    if py.random() < 0.5:
                        parts.append(self._fill(py.choice(telecom.templates), telecom.slots, py))
                    if py.random() < 0.5:
                        parts.append(py.choice(CLOSERS))
                    body = " ".join(p for p in parts if p)
                    body = body[0].upper() + body[1:]
                    tags = [HIJACK_TAG]
                    if py.random() < 0.6:
                        tags.append(py.choice(telecom.hashtags))
                    link = py.choice(links)
                    extra = py.choice(EMOJI) + " " if py.random() < 0.4 else ""
                    text = f"{body} {extra}{' '.join(tags)} {link}"
                    self.posts.append(_Post(self._uid(), m, ts, text, tags, [link]))
        # Organic accounts that pick up the hashtag (and occasionally a link) on their own.
        for acc in adopters:
            for _ in range(1 + int(rng.poisson(0.5))):
                ts = int(self._sample_times(1)[0])
                body = self._fill(py.choice(telecom.templates), telecom.slots, py)
                tags = [HIJACK_TAG]
                urls = [py.choice(all_links)] if py.random() < 0.4 else []
                text = " ".join([body[0].upper() + body[1:], *tags, *urls])
                self.posts.append(_Post(self._uid(), acc, ts, text, tags, urls))
        return members

    def add_campaign_noise(self, members: list[int]) -> None:
        """Normal-looking posts and reposts from campaign accounts."""
        counts = 1 + self.rng.poisson(self.cfg.campaign_noise_posts, size=len(members))
        owed = self.add_organic_posts(members, counts)
        self.add_reposts(members, owed)

    # ------------------------------------------------------------------ assembly
    def build(self) -> Dataset:
        cfg, rng = self.cfg, self.rng
        self.add_organic_accounts()
        organic = list(range(cfg.n_organic))
        order = rng.permutation(organic).tolist()
        power = order[: cfg.n_power_users]
        rest = order[cfg.n_power_users :]
        spike = sorted(rest[: cfg.n_spike])
        seeds = rest[cfg.n_spike : cfg.n_spike + cfg.n_amplifier_seeds]
        adopters = sorted(
            rest[
                cfg.n_spike + cfg.n_amplifier_seeds : cfg.n_spike
                + cfg.n_amplifier_seeds
                + cfg.hijack_organic_adopters
            ]
        )
        for i in power:
            self.accounts[i].cohort = "power_user"
            self.accounts[i].followers = int(self.accounts[i].followers * 6 + 2000)
        for i in spike:
            self.accounts[i].cohort = "breaking_news_spike"
        for i in seeds:
            self.accounts[i].cohort = "amplified_seed"
        for i in adopters:
            self.accounts[i].cohort = "hashtag_adopter"

        power_set = set(power)
        counts = np.array(
            [
                int(rng.integers(cfg.power_user_posts_min, cfg.power_user_posts_max + 1))
                if i in power_set
                else 1 + int(rng.poisson(self._rate() * cfg.days))
                for i in organic
            ]
        )
        owed = self.add_organic_posts(organic, counts)
        self.add_spike(spike)
        amp = self.add_amplifier(seeds)
        cp = self.add_copypasta()
        hj = self.add_hijack(adopters)
        self.add_campaign_noise(amp + cp + hj)
        self.add_reposts(organic, owed)
        return self._to_dataset()

    def _to_dataset(self) -> Dataset:
        rng = self.rng
        # Shuffle account ids so campaign membership is not encoded in id order.
        perm = rng.permutation(len(self.accounts))
        acc_id = {acc.idx: f"a{int(perm[acc.idx]) + 1:05d}" for acc in self.accounts}
        accounts = pd.DataFrame(
            {
                "account_id": [acc_id[a.idx] for a in self.accounts],
                "username": [a.username for a in self.accounts],
                "display_name": [a.display_name for a in self.accounts],
                "created_ts": [a.created_ts for a in self.accounts],
                "followers": [a.followers for a in self.accounts],
                "following": [a.following for a in self.accounts],
                "bio": [a.bio for a in self.accounts],
                "default_profile_image": [a.default_image for a in self.accounts],
            }
        )
        accounts["created_at"] = to_iso(accounts["created_ts"])
        accounts = accounts.sort_values("account_id", kind="stable").reset_index(drop=True)

        posts = [p for p in self.posts if self.start <= p.ts < self.end]
        posts.sort(key=lambda p: (p.ts, p.uid))
        kept = {p.uid for p in posts}
        post_id = {p.uid: f"p{i + 1:06d}" for i, p in enumerate(posts)}
        df = pd.DataFrame(
            {
                "post_id": [post_id[p.uid] for p in posts],
                "account_id": [acc_id[p.account] for p in posts],
                "ts": [p.ts for p in posts],
                "text": [p.text for p in posts],
                "hashtags": [" ".join(p.hashtags) for p in posts],
                "urls": [" ".join(p.urls) for p in posts],
                "repost_of": [post_id[p.repost_of] if p.repost_of in kept else "" for p in posts],
            }
        )
        # Drop reposts whose original fell outside the window.
        orphan = [p.repost_of >= 0 and p.repost_of not in kept for p in posts]
        df = df[~np.array(orphan, dtype=bool)].reset_index(drop=True)
        df["timestamp"] = to_iso(df["ts"])
        gt = (
            pd.DataFrame(
                {
                    "account_id": [acc_id[a.idx] for a in self.accounts],
                    "campaign": [a.campaign for a in self.accounts],
                    "cohort": [a.cohort for a in self.accounts],
                }
            )
            .sort_values("account_id", kind="stable")
            .reset_index(drop=True)
        )
        return Dataset(accounts=accounts, posts=df, ground_truth=gt)


def generate_dataset(cfg: GeneratorConfig | None = None) -> Dataset:
    """Generate a synthetic dataset (accounts, posts, ground truth) from ``cfg``."""
    return _WorldBuilder(cfg or GeneratorConfig()).build()


def generate_to_dir(cfg: GeneratorConfig, out_dir: str | Path) -> Dataset:
    """Generate a dataset and write ``accounts.csv``, ``posts.csv`` and ``ground_truth.csv``."""
    ds = generate_dataset(cfg)
    write_dataset(ds, out_dir)
    return ds
