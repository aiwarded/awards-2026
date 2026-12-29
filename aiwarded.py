#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["httpx>=0.27", "pyyaml>=6.0", "jsonschema>=4.21"]
# ///
"""
AIwarded — AI models pick the year's winners.

Pipeline:
    check      verify every judge is reachable and supports JSON output
    estimate   count the calls and estimate the cost from OpenRouter prices
    nominate   nominating judges propose candidates per category (with web search)
    merge      combine proposals into data/nominees/<category>.json for human review
    vote       every judge ranks the reviewed nominees, several shuffled runs each
    tally      Borda count, regional and frontier-only winners, disagreements, self-preference
    hash       SHA-256 of the results, to publish before the results themselves

Usage:
    export OPENROUTER_API_KEY=sk-or-...
    uv run aiwarded.py check
    uv run aiwarded.py nominate --category ai-model
    uv run aiwarded.py merge
    uv run aiwarded.py vote
    uv run aiwarded.py tally

Add --mock to any step to run it offline with fake model answers.
Every step is resumable: finished calls are cached in data/raw and skipped (use --force to redo).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
import unicodedata
from pathlib import Path
from statistics import mean, pstdev

import httpx
import jsonschema
import yaml

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW = DATA / "raw"
PRINT_LOCK = threading.Lock()


# ── helpers ──────────────────────────────────────────────────────────────

def log(*args) -> None:
    with PRINT_LOCK:
        print(*args, flush=True)


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def load_yaml(name: str):
    with open(ROOT / name, encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")
    tmp.replace(path)


def render(template: str, **values) -> str:
    out = template
    for key, value in values.items():
        out = out.replace("{{" + key + "}}", "" if value is None else str(value))
    leftover = re.findall(r"\{\{(\w+)\}\}", out)
    if leftover:
        raise ValueError(f"unfilled placeholders: {leftover}")
    return out


def slugify(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-").lower()
    return text[:60] or "item"


def name_key(name: str) -> str:
    """Normalised key used to merge the same candidate proposed by different models."""
    name = re.sub("['\u2018\u2019]", "", name)            # "Spain's" = "Spain\u2019s"
    name = re.sub("[\u2010-\u2015]", " ", name)           # "A\u2013B merger" is two words, not one
    text = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    text = re.sub(r"\(.*?\)", " ", text)               # drop parentheticals
    text = re.sub(r",? including .*", " ", text)      # "X family, including X 2" -> "X family"
    text = re.sub(r"[^a-z0-9]+", " ", text)
    words = [w for w in text.split() if w not in {"the", "a", "an", "of", "and"}]
    return " ".join(words)


# Words that do not change what a name refers to: "Mistral AI" is Mistral, "GPT-6 family" is GPT-6.
GENERIC_WORDS = {"ai", "inc", "corp", "corporation", "company", "co", "ltd", "plc", "group", "labs",
                 "holdings", "family", "series", "model", "models"}


def name_numbers(key: str) -> list[str]:
    """Version and sequel numbers in a name key, years aside: "claude opus 5 5" -> ["5", "5"]."""
    return [w for w in key.split() if re.search(r"\d", w) and not re.fullmatch(r"20\d\d", w)]


def same_candidate(a: str, b: str, vendor_words: frozenset[str] = frozenset()) -> bool:
    """Two name keys refer to the same candidate if they are equal, or if every word of the shorter
    one appears in the longer one and what the longer one adds does not change the meaning:
    - only generic words, vendor names or a year ("gpt 6 3 astra" vs "openai gpt 6 3 astra"), or
    - any words, if neither name has a number and the shorter one is at least 40% of the longer.
    So "claude opus 5" is not "claude opus 5 5", "gpt 5 4" is not "gpt 5 4 pro", and "nicolas maduro"
    is not "u s special forces team that captured nicolas maduro"."""
    if a == b:
        return True
    wa, wb = a.split(), b.split()
    short, long_ = (wa, wb) if len(wa) <= len(wb) else (wb, wa)
    if not set(short) <= set(long_) or name_numbers(a) != name_numbers(b):
        return False
    extra = {w for w in set(long_) - set(short) if not re.fullmatch(r"20\d\d", w)}
    if extra <= GENERIC_WORDS | vendor_words:
        return True
    if name_numbers(a) or len(" ".join(short)) < 6:
        return False
    return len(short) >= 0.4 * len(long_)


def clean_source(s: str) -> str | None:
    """A source URL, also when a model wrote it as a Markdown link "[site](https://...)"."""
    m = re.search(r"https?://[^\s\]>\"']+", s or "")
    if not m:
        return None
    url = m.group(0).rstrip(".,;/")
    while url.endswith(")") and url.count(")") > url.count("("):   # keep ".../Obsession_(2026_film)"
        url = url[:-1].rstrip(".,;/")
    return url


def clean_text(text: str) -> str:
    """Drop inline Markdown citations from a summary: "... ([site](https://...))." -> "...",
    "... [site.com](https://...)." -> "...", "[text](https://...)" -> "text". The URLs are kept
    separately as sources."""
    link = r"\[[^\]]*\]\(https?://[^)\s]*\)"
    text = re.sub(rf"\s*\({link}(?:\s*[,;]\s*{link})*\)", "", text or "")
    # A bare "[site.com](url)" ending a sentence is a citation, unless a preposition needs it ("per site.com").
    text = re.sub(r"(?<!\bper)(?<!\bby)(?<!\bto)(?<!\bfrom)(?<!\bon)(?<!\bat)"
                  r"\s+\[[\w.-]+\.[a-z]{2,}\]\(https?://[^)\s]*\)(?=[.;]|\s*$)", "", text)
    text = re.sub(r"\[([^\]]*)\]\(https?://[^)\s]*\)", r"\1", text)
    return re.sub(r"\s{2,}", " ", text).strip()


def name_words(key: str) -> set[str]:
    """Content words of a name key, with a plural "s" stripped ("glueballs" -> "glueball")."""
    stop = {"for", "in", "on", "to", "by", "with", "its", "that", "from", "first", "new", "year",
            "acquisition", "merger", "agreement", "deal", "acquire", "buy", "takeover", "launch", "release"}
    return {w[:-1] if len(w) > 3 and w.endswith("s") else w
            for w in key.split() if len(w) >= 3 and w not in stop}


def group_proposals(proposals: list[dict], vendor_words: frozenset[str] = frozenset()) -> list[list[dict]]:
    """Merge proposals that name the same candidate. Two proposals match when their names
    match (same_candidate), or when two different models cite the same URL for that one
    candidate only, the names share a word and their numbers do not conflict (GPT-6 and
    GPT-6.3 stay apart). A round-up article cited for several candidates never merges anything."""
    parent = list(range(len(proposals)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    reps: list[int] = []
    for i, p in enumerate(proposals):
        j = next((r for r in reps if same_candidate(proposals[r]["key"], p["key"], vendor_words)), None)
        if j is None:
            reps.append(i)
        else:
            parent[i] = j

    cited: dict[tuple[str, str], list[int]] = {}
    for i, p in enumerate(proposals):
        for u in set(p["sources"]):
            cited.setdefault((p["judge"], u.lower()), []).append(i)
    by_url: dict[str, list[int]] = {}
    for (judge, u), idx in cited.items():
        if len(idx) == 1:
            by_url.setdefault(u, []).append(idx[0])
    for idx in by_url.values():
        for a in idx:
            for b in idx:
                pa, pb = proposals[a], proposals[b]
                na, nb = name_numbers(pa["key"]), name_numbers(pb["key"])
                if (a < b and pa["judge"] != pb["judge"] and not (na and nb and na != nb)
                        and name_words(pa["key"]) & name_words(pb["key"])):
                    parent[find(a)] = find(b)

    groups: dict[int, list[dict]] = {}
    for i, p in enumerate(proposals):
        groups.setdefault(find(i), []).append(p)
    return list(groups.values())


def apply_merges(groups: list[list[dict]], same: list[list[str]], where: str) -> list[list[dict]]:
    """Join the groups that merges.yaml says are one candidate. The first listed name becomes its name."""
    def fold(name):
        return name.replace("\u2019", "'").replace("\u2018", "'").casefold()

    for names in same:
        wanted = {fold(n) for n in names}
        found = {fold(p["name"]) for g in groups for p in g} & wanted
        missing = [n for n in names if fold(n) not in found]
        if missing:
            log(f"    ! merges.yaml, {where}: no model proposed {' or '.join(repr(n) for n in missing)}")
        hit = [g for g in groups if any(fold(p["name"]) in wanted for p in g)]
        if hit:
            joined = [p for g in hit for p in g]
            if fold(names[0]) in found:
                joined[0]["show_as"] = names[0]
            groups = [g for g in groups if not any(g is h for h in hit)] + [joined]
    return groups


def parse_json_text(text: str):
    text = text.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.S)
    if fence:
        text = fence.group(1)
    if not text.startswith("{"):
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            text = text[start:end + 1]
    return json.loads(text)


# ── configuration ────────────────────────────────────────────────────────

class Config:
    def __init__(self, args):
        self.awards = load_yaml("awards.yaml")
        cats = load_yaml("categories.yaml")
        self.blocks = cats["blocks"]
        self.all_categories = cats["categories"]
        self.categories = [c for c in self.all_categories if c.get("enabled", True)]
        if getattr(args, "category", None):
            wanted = set(args.category)
            unknown = wanted - {c["slug"] for c in self.all_categories}
            if unknown:
                sys.exit(f"unknown category: {', '.join(sorted(unknown))}")
            self.categories = [c for c in self.categories if c["slug"] in wanted]
        panel = load_yaml("panel.yaml")["judges"]
        self.all_judges = panel
        self.judges = [j for j in panel if j.get("enabled", True)]
        if getattr(args, "judge", None):
            wanted = set(args.judge)
            unknown = wanted - {j["slug"] for j in panel}
            if unknown:
                sys.exit(f"unknown judge: {', '.join(sorted(unknown))}")
            self.judges = [j for j in self.judges if j["slug"] in wanted]
        self.prompts = {p: (ROOT / "prompts" / f"{p}.md").read_text(encoding="utf-8")
                        for p in ("system", "nominate", "vote")}
        self.schemas = {s: read_json(ROOT / "schemas" / f"{s}.schema.json")
                        for s in ("nominations", "ballot")}

    @property
    def period(self) -> dict:
        a = self.awards
        return {"year": a["year"], "period_start": a["period_start"], "period_end": a["period_end"]}

    def system_prompt(self) -> str:
        return render(self.prompts["system"], **self.period)


# ── model client ─────────────────────────────────────────────────────────

def nullable_as_anyof(schema):
    """{"type": ["string", "null"]} -> {"anyOf": [{"type": "string"}, {"type": "null"}]}: the same
    schema, for providers whose strict mode rejects type arrays (MiniMax)."""
    if isinstance(schema, list):
        return [nullable_as_anyof(s) for s in schema]
    if not isinstance(schema, dict):
        return schema
    out = {k: nullable_as_anyof(v) for k, v in schema.items()}
    if isinstance(out.get("type"), list):
        types = out.pop("type")
        out["anyOf"] = [{"type": t} for t in types]
    return out


class ModelError(Exception):
    pass


class RequestRefused(ModelError):
    """The provider refused the request itself (HTTP 4xx): sending it again cannot help."""


OUT_OF_CREDITS = threading.Event()        # set on HTTP 402: every further call would fail the same way


def save_answer(out: Path, rec: dict) -> None:
    """Save a call's record, but never replace an earlier paid answer with an error."""
    if rec["answer"] is None and out.exists() and read_json(out).get("answer") is not None:
        return
    write_json(out, rec)


def redact(text: str) -> str:
    """Error texts are published in data/raw and data/ballots; drop the caller's OpenRouter account id."""
    return re.sub(r"user_[A-Za-z0-9]{8,}", "user_REDACTED", text)


class Client:
    """Calls any OpenAI-compatible chat endpoint (OpenRouter by default)."""

    def __init__(self, cfg: Config, mock: bool = False):
        self.cfg = cfg
        self.mock = mock
        self.http = httpx.Client(timeout=httpx.Timeout(600.0, connect=30.0))

    def endpoint(self, judge: dict) -> tuple[str, str]:
        orc = self.cfg.awards["openrouter"]
        if judge.get("provider", "openrouter") == "openrouter":
            base, key_env = orc["base_url"], orc["api_key_env"]
        else:
            base, key_env = judge.get("base_url"), judge.get("api_key_env")
            if not base or base == "TODO":
                raise ModelError(f"{judge['slug']}: base_url is not set")
        key = os.environ.get(key_env or "", "")
        if not key and not self.mock:
            raise ModelError(f"{judge['slug']}: environment variable {key_env} is not set")
        return base.rstrip("/"), key

    def chat(self, judge: dict, messages: list, schema: dict, schema_name: str,
             seed: int | None = None, web: bool = False, mock_fn=None) -> tuple[dict, dict]:
        if self.mock:
            return mock_fn(), {"mock": True}

        base, key = self.endpoint(judge)
        voting = self.cfg.awards["voting"]
        payload = {
            "model": judge["model"],
            "messages": messages,
            "max_tokens": judge.get("max_tokens", voting["max_tokens"]),
            "temperature": 0,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "strict": True,
                                "schema": nullable_as_anyof(schema) if judge.get("nullable_as_anyof") else schema},
            },
        }
        if seed is not None:
            payload["seed"] = seed
        if judge.get("reasoning"):
            payload["reasoning"] = judge["reasoning"]
        is_openrouter = judge.get("provider", "openrouter") == "openrouter"
        if web and is_openrouter:
            plugin = {"id": "web", "max_results": self.cfg.awards["nomination"]["web_max_results"]}
            if judge.get("web_engine"):
                plugin["engine"] = judge["web_engine"]
            payload["plugins"] = [plugin]
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        if is_openrouter:
            orc = self.cfg.awards["openrouter"]
            headers["HTTP-Referer"] = orc["referer"]
            headers["X-Title"] = orc["title"]

        last_error = None
        for attempt in range(voting["retries"] + 1):
            try:
                resp = self._post(f"{base}/chat/completions", headers, payload)
                body = resp.json()
                if "error" in body:
                    raise ModelError(redact(f"provider error: {body['error']}"))
                choice = body["choices"][0]
                content = choice["message"].get("content") or ""
                if not content.strip() and choice.get("finish_reason") == "length":
                    raise ModelError("ran out of max_tokens before answering (finish_reason=length)")
                parsed = parse_json_text(content)
                jsonschema.validate(parsed, schema)
                meta = {
                    "generation_id": body.get("id"),
                    "served_model": body.get("model"),
                    "provider": body.get("provider"),
                    "finish_reason": choice.get("finish_reason"),
                    "usage": body.get("usage"),
                    "attempts": attempt + 1,
                }
                return parsed, meta
            except RequestRefused:
                raise
            except (json.JSONDecodeError, jsonschema.ValidationError, KeyError, IndexError,
                    TypeError, AttributeError, ModelError) as exc:
                last_error = exc
                log(f"  ! {judge['slug']}: invalid answer (attempt {attempt + 1}): {str(exc)[:160]}")
        raise ModelError(f"no valid answer after {voting['retries'] + 1} attempts: {last_error}")

    def _post(self, url: str, headers: dict, payload: dict) -> httpx.Response:
        delay = 5.0
        for attempt in range(6):
            try:
                resp = self.http.post(url, headers=headers, json=payload)
            except httpx.TransportError as exc:
                if attempt == 5:
                    raise ModelError(f"network error: {exc}")
                time.sleep(delay)
                delay *= 2
                continue
            if resp.status_code in (408, 429, 500, 502, 503, 504) and attempt < 5:
                time.sleep(delay)
                delay *= 2
                continue
            if resp.status_code == 402 and not OUT_OF_CREDITS.is_set():
                OUT_OF_CREDITS.set()
                log("  ! out of credits (HTTP 402): remaining calls are skipped. Add credits and run the same command again.")
            if resp.status_code >= 400:
                error = RequestRefused if resp.status_code < 500 and resp.status_code not in (408, 429) else ModelError
                raise error(redact(f"HTTP {resp.status_code}: {resp.text[:300]}"))
            return resp
        raise ModelError("gave up after retries")


# ── check & estimate ─────────────────────────────────────────────────────

def fetch_openrouter_models(cfg: Config) -> dict:
    url = cfg.awards["openrouter"]["base_url"].rstrip("/") + "/models"
    resp = httpx.get(url, timeout=60)
    resp.raise_for_status()
    return {m["id"]: m for m in resp.json()["data"]}


def cmd_check(cfg: Config, args) -> None:
    models = fetch_openrouter_models(cfg)
    ok = True
    print(f"{'judge':10} {'region':7} {'tier':9} {'model':42} status")
    for j in cfg.all_judges:
        status = []
        if not j.get("enabled", True):
            status.append("disabled")
        if j.get("provider", "openrouter") == "openrouter":
            m = models.get(j["model"])
            if not m:
                status.append("NOT FOUND on OpenRouter")
                ok = ok and not j.get("enabled", True)
            else:
                params = set(m.get("supported_parameters", []))
                if not params & {"structured_outputs", "response_format"}:
                    status.append("no JSON output support")
                    ok = False
                if "seed" not in params:
                    status.append("no seed")
                if "temperature" not in params:
                    status.append("provider temperature")
                status.append(f"ctx {m.get('context_length')}")
        else:
            status.append("custom endpoint" + (" (TODO)" if j.get("base_url") in (None, "TODO") else ""))
        print(f"{j['slug']:10} {j['region']:7} {j['tier']:9} {str(j['model']):42} {', '.join(status)}")
    key_env = cfg.awards["openrouter"]["api_key_env"]
    print(f"\n{key_env} is {'set' if os.environ.get(key_env) else 'NOT set'}")
    if not ok:
        sys.exit(1)


def cmd_estimate(cfg: Config, args) -> None:
    models = fetch_openrouter_models(cfg)
    a = cfg.awards
    n_cat = len(cfg.categories)
    nominators = [j for j in cfg.judges if j.get("nominator")]
    runs = a["voting"]["runs"]
    # Rough token guesses per call (prompt, completion). Reasoning models can use far more.
    nominate_tokens = (12_000, 3_000)        # includes web search context
    vote_tokens = (3_000, 2_000)
    total = 0.0
    print(f"{n_cat} categories, {len(nominators)} nominators, {len(cfg.judges)} judges, {runs} runs\n")
    for label, judges, calls_per_judge, (tin, tout) in (
        ("nominate", nominators, n_cat, nominate_tokens),
        ("vote", cfg.judges, n_cat * runs, vote_tokens),
    ):
        subtotal = 0.0
        for j in judges:
            m = models.get(j["model"]) if j.get("provider", "openrouter") == "openrouter" else None
            if not m:
                continue
            p = m.get("pricing", {})
            cost = calls_per_judge * (tin * float(p.get("prompt", 0)) + tout * float(p.get("completion", 0)))
            subtotal += cost
        web = 0.0
        if label == "nominate" and a["nomination"]["web_search"]:
            web = len(nominators) * n_cat * 0.02     # web plugin, roughly $0.02 per request
        print(f"{label:9} {len(judges) * calls_per_judge:5} calls  ~${subtotal + web:,.2f}")
        total += subtotal + web
    print(f"\nrough total ~${total:,.2f} (reasoning tokens can push this up 2-5x)")


# ── nominate ─────────────────────────────────────────────────────────────

def is_current(rec: dict, judge: dict, messages: list, mock: bool) -> bool:
    """Is a cached answer still the answer to today's question? Not if the model, a prompt or the
    nominees changed since, or if it came from a --mock run. A mock run accepts mock answers."""
    return (rec.get("answer") is not None and rec.get("model") == judge["model"]
            and rec.get("messages") == messages and (mock or not rec.get("meta", {}).get("mock")))


def needs_call(out: Path, judge: dict, messages: list, args) -> bool:
    if not out.exists():
        return True
    rec = read_json(out)
    if args.mock and rec.get("answer") is not None and not rec.get("meta", {}).get("mock"):
        return False                      # fake answers never overwrite real ones, not even with --force
    if args.force or rec.get("answer") is None:
        return True
    if is_current(rec, judge, messages, args.mock):
        return False
    log(f"  {out.relative_to(RAW)}: cached answer is out of date (mock, or model, prompt or nominees changed)")
    return True


def nominate_messages(cfg: Config, cat: dict) -> list[dict]:
    user = render(cfg.prompts["nominate"], **cfg.period,
                  category_title=cat["title"], category_question=cat["question"],
                  nominee_type=cat["nominee_type"], category_guidance=guidance_line(cat),
                  max_per_model=cfg.awards["nomination"]["max_per_model"])
    return [{"role": "system", "content": cfg.system_prompt()}, {"role": "user", "content": user}]


def guidance_line(cat: dict) -> str:
    return f"Rules for this category: {cat['guidance']}" if cat.get("guidance") else ""


def mock_nominations(cat: dict, judge: dict) -> dict:
    rng = random.Random(f"{cat['slug']}:{judge['slug']}")
    pool = [f"Example {cat['nominee_type']} {i}" for i in range(1, 15)]
    picks = rng.sample(pool, 8)
    return {
        "candidates": [{"name": p, "summary": f"Mock summary for {p}.", "date": "2026-06",
                        "sources": [f"https://example.com/{slugify(p)}"]} for p in picks],
        "declined": False, "decline_reason": None,
    }


def cmd_nominate(cfg: Config, args) -> None:
    client = Client(cfg, mock=args.mock)
    a = cfg.awards
    nominators = [j for j in cfg.judges if j.get("nominator")]
    if not nominators:
        sys.exit("no enabled judge has nominator: true")
    tasks = []
    for cat in cfg.categories:
        for judge in nominators:
            out = RAW / "nominations" / cat["slug"] / f"{judge['slug']}.json"
            messages = nominate_messages(cfg, cat)
            if needs_call(out, judge, messages, args):
                tasks.append((cat, judge, messages, out))
    log(f"nominate: {len(tasks)} calls ({len(cfg.categories)} categories x {len(nominators)} nominators)")

    def run(task):
        cat, judge, messages, out = task
        if args.dry_run:
            return log(f"--- {cat['slug']} / {judge['slug']} ---\n{messages[1]['content']}\n")
        if OUT_OF_CREDITS.is_set():
            return
        started = now_iso()
        try:
            answer, meta = client.chat(judge, messages, cfg.schemas["nominations"], "nominations",
                                       seed=a["voting"]["seed"], web=a["nomination"]["web_search"],
                                       mock_fn=lambda: mock_nominations(cat, judge))
            error = None
        except ModelError as exc:
            answer, meta, error = None, {}, str(exc)
        save_answer(out, {"category": cat["slug"], "judge": judge["slug"], "model": judge["model"],
                         "started_at": started, "finished_at": now_iso(), "messages": messages,
                         "answer": answer, "meta": meta, "error": error})
        n = len(answer["candidates"]) if answer else 0
        log(f"  {cat['slug']:22} {judge['slug']:10} {'ERROR ' + error[:80] if error else f'{n} candidates'}")

    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run, tasks))


# ── merge ────────────────────────────────────────────────────────────────

def affiliations_for(text: str, judges: list[dict]) -> list[str]:
    low = f" {text.lower()} "
    hits = []
    for j in judges:
        for kw in j.get("keywords", []):
            if re.search(r"(?<![a-z0-9])" + re.escape(kw.lower()) + r"(?![a-z0-9])", low):
                hits.append(j["slug"])
                break
    return hits


def cmd_merge(cfg: Config, args) -> None:
    n_cfg, top_k = cfg.awards["nomination"], cfg.awards["voting"]["top_k"]
    start, end = str(cfg.awards["period_start"]), str(cfg.awards["period_end"])
    merges = load_yaml("merges.yaml") if (ROOT / "merges.yaml").exists() else {}
    vendor_words = frozenset(name_key(" ".join(j["vendor"] for j in cfg.all_judges)).split())
    for cat in cfg.categories:
        out = DATA / "nominees" / f"{cat['slug']}.json"
        if out.exists() and read_json(out).get("reviewed") and not args.force:
            log(f"  {cat['slug']:22} skipped (already reviewed; --force to rebuild)")
            continue
        files = sorted((RAW / "nominations" / cat["slug"]).glob("*.json"))
        if not files:
            log(f"  {cat['slug']:22} no nominations yet, skipped")
            continue
        proposals = []
        declined = []
        for f in files:
            rec = read_json(f)
            ans = rec.get("answer")
            if not ans:
                continue
            if ans.get("declined"):
                declined.append({"judge": rec["judge"], "reason": ans.get("decline_reason")})
            for pos, c in enumerate(ans.get("candidates", [])):
                key = name_key(c["name"])
                if not key:
                    continue
                sources = [u for u in map(clean_source, c.get("sources", [])) if u]
                proposals.append({"judge": rec["judge"], "position": pos + 1, "key": key,
                                  **c, "sources": sources})

        merged = []
        groups = apply_merges(group_proposals(proposals, vendor_words), merges.get(cat["slug"], []), cat["slug"])
        for group in groups:
            judges = sorted({p["judge"] for p in group})
            names = [p["name"] for p in group]
            # The summary every judge will read comes from a model not tied to the nominee when possible,
            # so a vendor's model never writes the pitch for its own company, model or CEO.
            tied = set(affiliations_for(" ".join(names), cfg.all_judges))
            best = min(group, key=lambda p: (p["judge"] in tied, p["position"], p["judge"]))
            name = max(dict.fromkeys(p["name"] for p in sorted(group, key=lambda p: p["position"])),
                       key=names.count)                # most common name, ties to the best-placed
            name = next((p["show_as"] for p in group if "show_as" in p), name)
            sources = []
            for p in sorted(group, key=lambda p: p["position"]):
                for u in p["sources"]:
                    if u.lower() not in {x.lower() for x in sources}:
                        sources.append(u)
            merged.append({
                "name": name,
                "summary": clean_text(best["summary"]),
                "date": best.get("date"),
                "sources": sources[:5],
                "proposed_by": judges,
                "support": len(judges),
                "mean_position": round(mean(p["position"] for p in group), 2),
                "aliases": sorted(set(names) - {name}),
            })
        merged.sort(key=lambda m: (-m["support"], m["mean_position"]))
        kept = [m for m in merged if m["support"] >= n_cfg["min_support"] and m["sources"]]
        kept = kept[: n_cfg["max_nominees"]]
        used = set()
        for m in kept:
            base = slugify(m["name"])
            nid, i = base, 2
            while nid in used:
                nid, i = f"{base}-{i}", i + 1
            used.add(nid)
            m["id"] = nid
            # The name decides; summaries name rivals too ("refused Pentagon demands ... unlike OpenAI"),
            # so only their opening words are used, and only when the name ties to no vendor.
            m["affiliations"] = (affiliations_for(" ".join([m["name"], *m["aliases"]]), cfg.all_judges)
                                 or affiliations_for(m["summary"][:60], cfg.all_judges))
            m["verified"] = False
        dropped = [m for m in merged if m not in kept]
        write_json(out, {
            "category": cat["slug"],
            "title": cat["title"],
            "generated_at": now_iso(),
            "reviewed": False,
            "review_notes": "Check each nominee and its sources, fix names and summaries, set verified: true, "
                            "remove anything wrong, then set reviewed: true. affiliations lists judges whose "
                            "vendor is tied to the nominee (used for the self-preference check).",
            "nominees": [{k: m[k] for k in ("id", "name", "summary", "date", "sources", "proposed_by",
                                             "support", "aliases", "affiliations", "verified")} for m in kept],
            "dropped": [{k: m[k] for k in ("name", "support", "proposed_by")} for m in dropped][:30],
            "declined": declined,
        })
        log(f"  {cat['slug']:22} {len(kept):2} nominees, {len(dropped):3} dropped, {len(declined)} declined")
        if len(kept) <= top_k:
            log(f"    ! only {len(kept)} nominees for a top-{top_k} vote: every judge ranks all of them")
        for m in kept:
            if m["date"] and not start[:len(m["date"])] <= m["date"] <= end[:len(m["date"])]:
                log(f"    ! {m['name']}: date {m['date']} is outside {start} to {end}")


# ── vote ─────────────────────────────────────────────────────────────────

def ballot_schema(base: dict, ids: list[str]) -> dict:
    schema = json.loads(json.dumps(base))
    # Length and uniqueness are checked in code (check_ranking): not every provider
    # accepts maxItems or uniqueItems in strict mode.
    schema["properties"]["ranking"]["items"]["properties"]["id"] = {"type": "string", "enum": ids}
    schema.pop("$schema", None)
    schema.pop("description", None)
    schema.pop("title", None)
    return schema


def nominees_block(nominees: list[dict]) -> str:
    lines = []
    for n in nominees:
        lines.append(f"- id: `{n['id']}`")
        lines.append(f"  name: {n['name']}")
        if n.get("date"):
            lines.append(f"  date: {n['date']}")
        lines.append(f"  summary: {n['summary']}")
        if n.get("sources"):
            lines.append(f"  sources: {', '.join(n['sources'][:3])}")
    return "\n".join(lines)


def check_ranking(answer: dict, ids: list[str], top_k: int) -> None:
    if answer.get("declined"):
        return
    got = [r["id"] for r in answer["ranking"]]
    need = min(top_k, len(ids))
    if len(got) != need:
        raise ModelError(f"expected {need} ranked nominees, got {len(got)}")
    if len(set(got)) != len(got):
        raise ModelError("duplicate nominee in ranking")
    unknown = set(got) - set(ids)
    if unknown:
        raise ModelError(f"unknown nominee ids: {sorted(unknown)}")


def mock_ballot(ids: list[str], top_k: int, rng: random.Random) -> dict:
    # Mock judges share a bias towards the first ids so the tally has something to find.
    weights = [len(ids) - i + rng.random() * 4 for i in range(len(ids))]
    order = [i for _, i in sorted(zip(weights, ids), reverse=True)]
    return {"ranking": [{"id": i, "reason": "Mock reason."} for i in order[:top_k]],
            "declined": False, "decline_reason": None}


def vote_messages(cfg: Config, cat: dict, nominees: list[dict], judge: dict, run: int) -> tuple[list[str], list[dict]]:
    """The shuffled nominee ids and the prompt for one run; the same inputs always give the same prompt."""
    v = cfg.awards["voting"]
    order = nominees[:]
    random.Random(f"{v['seed']}:{cat['slug']}:{judge['slug']}:{run}").shuffle(order)
    user = render(cfg.prompts["vote"], **cfg.period,
                  category_title=cat["title"], category_question=cat["question"],
                  category_guidance=guidance_line(cat), nominees=nominees_block(order),
                  top_k=min(v["top_k"], len(order)))
    return [n["id"] for n in order], [{"role": "system", "content": cfg.system_prompt()},
                                      {"role": "user", "content": user}]


def cmd_vote(cfg: Config, args) -> None:
    client = Client(cfg, mock=args.mock)
    v = cfg.awards["voting"]
    top_k, runs = v["top_k"], args.runs or v["runs"]
    tasks = []
    for cat in cfg.categories:
        path = DATA / "nominees" / f"{cat['slug']}.json"
        if not path.exists():
            log(f"  {cat['slug']:22} no nominees file, skipped")
            continue
        nom = read_json(path)
        if not nom.get("reviewed") and not args.allow_unreviewed:
            log(f"  {cat['slug']:22} nominees not reviewed, skipped (--allow-unreviewed to vote anyway)")
            continue
        nominees = nom["nominees"]
        unverified = [n["id"] for n in nominees if not n.get("verified")]
        if unverified and not args.allow_unreviewed:
            log(f"  {cat['slug']:22} reviewed, but not verified: {', '.join(unverified)}; skipped")
            continue
        if len(nominees) < 2:
            log(f"  {cat['slug']:22} fewer than 2 nominees, skipped")
            continue
        for judge in cfg.judges:
            for run in range(1, runs + 1):
                out = RAW / "votes" / cat["slug"] / judge["slug"] / f"run-{run}.json"
                ids, messages = vote_messages(cfg, cat, nominees, judge, run)
                if needs_call(out, judge, messages, args):
                    tasks.append((cat, ids, messages, judge, run, out))
    log(f"vote: {len(tasks)} calls")

    def run_one(task):
        cat, ids, messages, judge, run, out = task
        seed = v["seed"] + run
        rng = random.Random(f"mock:{v['seed']}:{cat['slug']}:{judge['slug']}:{run}")
        if args.dry_run:
            return log(f"--- {cat['slug']} / {judge['slug']} / run {run} ---\n{messages[1]['content']}\n")
        schema = ballot_schema(cfg.schemas["ballot"], ids)
        if OUT_OF_CREDITS.is_set():
            return
        started = now_iso()
        answer, meta, error = None, {}, None
        for attempt in range(v["retries"] + 1):
            try:
                answer, meta = client.chat(judge, messages, schema, "ballot", seed=seed,
                                           mock_fn=lambda: mock_ballot(ids, top_k, rng))
            except ModelError as exc:          # the client already retried
                answer, error = None, str(exc)
                break
            try:
                check_ranking(answer, ids, top_k)
                error = None
                break
            except ModelError as exc:          # valid JSON, wrong ranking: ask again
                log(f"  ! {judge['slug']}: {exc} (attempt {attempt + 1})")
                answer, error = None, str(exc)
        save_answer(out, {"category": cat["slug"], "judge": judge["slug"], "model": judge["model"],
                         "run": run, "seed": seed, "order": ids, "started_at": started,
                         "finished_at": now_iso(), "messages": messages, "answer": answer,
                         "meta": meta, "error": error})
        status = "ERROR " + error[:80] if error else ("declined" if answer.get("declined")
                                                      else " > ".join(r["id"] for r in answer["ranking"][:3]))
        log(f"  {cat['slug']:22} {judge['slug']:10} run {run}  {status}")

    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run_one, tasks))
    if not args.dry_run:
        build_ballots(cfg, top_k, args.mock)


def build_ballots(cfg: Config, top_k: int, mock: bool = False) -> None:
    """Combine each judge's runs into one ballot: mean Borda points per nominee. Answers to an older
    prompt, nominee list or model do not count."""
    for cat in cfg.categories:
        cat_dir = RAW / "votes" / cat["slug"]
        nom_path = DATA / "nominees" / f"{cat['slug']}.json"
        if not cat_dir.exists() or not nom_path.exists():
            continue
        nominees = read_json(nom_path)["nominees"]
        for judge_dir in sorted(p for p in cat_dir.iterdir() if p.is_dir()):
            judge = next((j for j in cfg.all_judges if j["slug"] == judge_dir.name), None)
            if judge is None:
                continue
            runs = [r for r in map(read_json, sorted(judge_dir.glob("run-*.json")))
                    if r.get("answer") is None
                    or is_current(r, judge, vote_messages(cfg, cat, nominees, judge, r["run"])[1], mock)]
            valid = [r for r in runs if r.get("answer") and not r["answer"].get("declined")]
            declined = [r for r in runs if r.get("answer") and r["answer"].get("declined")]
            points: dict[str, float] = {}
            for r in valid:
                for pos, item in enumerate(r["answer"]["ranking"]):
                    points[item["id"]] = points.get(item["id"], 0) + (top_k - pos)
            if valid:
                points = {k: round(p / len(valid), 3) for k, p in points.items()}
            firsts = [r["answer"]["ranking"][0]["id"] for r in valid if r["answer"]["ranking"]]
            ranking = sorted(points, key=lambda k: (-points[k], -firsts.count(k)))
            sets = [set(i["id"] for i in r["answer"]["ranking"]) for r in valid]
            jacc = [len(a & b) / len(a | b) for i, a in enumerate(sets) for b in sets[i + 1:] if a | b]
            write_json(DATA / "ballots" / cat["slug"] / f"{judge_dir.name}.json", {
                "category": cat["slug"],
                "judge": judge_dir.name,
                "model": judge["model"],
                "runs_total": len(runs),
                "runs_valid": len(valid),
                "declined": len(declined) > len(valid),
                "decline_reasons": [r["answer"].get("decline_reason") for r in declined],
                "errors": [redact(r["error"]) for r in runs if r.get("error")],
                "points": points,
                "ranking": ranking[:top_k],
                "reasons": {item["id"]: item["reason"] for r in valid for item in r["answer"]["ranking"]},
                "stability": {
                    "top1_agreement": round(max(firsts.count(f) for f in firsts) / len(firsts), 3) if firsts else None,
                    "topk_jaccard": round(mean(jacc), 3) if jacc else None,
                },
            })


# ── tally ────────────────────────────────────────────────────────────────

def borda(ballots: list[dict]) -> dict[str, float]:
    total: dict[str, float] = {}
    for b in ballots:
        for nid, p in b["points"].items():
            total[nid] = total.get(nid, 0) + p
    return total


def cmd_tally(cfg: Config, args) -> None:
    judges = {j["slug"]: j for j in cfg.all_judges}
    summary, self_pref = [], []
    for cat in cfg.categories:            # always every category: summary.json covers the whole awards
        nom_path = DATA / "nominees" / f"{cat['slug']}.json"
        ballot_dir = DATA / "ballots" / cat["slug"]
        if not nom_path.exists() or not ballot_dir.exists():
            continue
        nom = read_json(nom_path)
        nominees = {n["id"]: n for n in nom["nominees"]}
        if not nom.get("reviewed"):
            log(f"  ! {cat['slug']}: nominees not reviewed, this result is a test")
        # Only judges on the panel count: a judge disabled after voting keeps its files but no vote.
        enabled = {j["slug"] for j in cfg.all_judges if j.get("enabled", True)}
        ballots = [b for b in map(read_json, sorted(ballot_dir.glob("*.json"))) if b["judge"] in enabled]
        gone = {nid for b in ballots for nid in b["points"]} - set(nominees)
        if gone:
            sys.exit(f"{cat['slug']}: ballots rank nominees that are no longer listed "
                     f"({', '.join(sorted(gone))}). Run vote again for this category.")
        counted = [b for b in ballots if not b["declined"] and b["points"]]
        totals = borda(counted)
        firsts = {nid: sum(1 for b in counted if b["ranking"] and b["ranking"][0] == nid) for nid in nominees}
        # Ties: more first places wins, then the nominee with broader nomination support.
        ranking = sorted(nominees, key=lambda nid: (-totals.get(nid, 0), -firsts[nid],
                                                    -nominees[nid].get("support", 0)))

        def group_winner(pred):
            group = [b for b in counted if pred(judges.get(b["judge"], {}))]
            pts = borda(group)
            g_firsts = {nid: sum(1 for b in group if b["ranking"] and b["ranking"][0] == nid) for nid in pts}
            best = min(pts, key=lambda nid: (-pts[nid], -g_firsts[nid], -nominees.get(nid, {}).get("support", 0)),
                       default=None)
            return {"winner": best, "judges": len(group)}

        rows = []
        for nid in ranking:
            given = [b["points"].get(nid, 0) for b in counted]
            rows.append({
                "id": nid,
                "name": nominees[nid]["name"],
                "points": round(totals.get(nid, 0), 3),
                "first_place_votes": firsts[nid],
                "ranked_by": sum(1 for b in counted if nid in b["points"]),
                "disagreement": round(pstdev(given), 3) if len(given) > 1 else 0,
                "per_judge": {b["judge"]: b["points"].get(nid, 0) for b in counted},
            })
        for nid, n in nominees.items():
            for j in n.get("affiliations", []):
                own = next((b for b in counted if b["judge"] == j), None)
                others = [b["points"].get(nid, 0) for b in counted if b["judge"] != j]
                if own and others:
                    self_pref.append({"category": cat["slug"], "nominee": nid, "judge": j,
                                      "own_points": own["points"].get(nid, 0),
                                      "others_mean": round(mean(others), 3),
                                      "delta": round(own["points"].get(nid, 0) - mean(others), 3)})
        regions = sorted({j["region"] for j in cfg.all_judges})
        result = {
            "category": cat["slug"],
            "title": cat["title"],
            "block": cat["block"],
            "method": f"Borda count: rank 1 earns {cfg.awards['voting']['top_k']} points, rank "
                      f"{cfg.awards['voting']['top_k']} earns 1; each judge's points are averaged over its runs.",
            "winner": ranking[0] if counted else None,
            "judges_counted": len(counted),
            "judges_declined": [b["judge"] for b in ballots if b["declined"]],
            "judges_failed": [b["judge"] for b in ballots if not b["declined"] and not b["points"]],
            "ranking": rows,
            "by_region": {r: group_winner(lambda j, r=r: j.get("region") == r) for r in regions},
            "by_tier": {t: group_winner(lambda j, t=t: j.get("tier") == t) for t in ("frontier", "regional")},
        }
        write_json(DATA / "results" / f"{cat['slug']}.json", result)
        top = rows[0] if counted else None
        second = rows[1] if counted and len(rows) > 1 else None
        region_winners = {r: g["winner"] for r, g in result["by_region"].items() if g["judges"]}
        summary.append({"category": cat["slug"], "title": cat["title"], "block": cat["block"],
                        "winner": result["winner"],
                        "winner_name": top["name"] if top else None,
                        "winner_points": top["points"] if top else None,
                        "winner_first_place_votes": top["first_place_votes"] if top else None,
                        "runner_up": second["id"] if second else None,
                        "runner_up_name": second["name"] if second else None,
                        "runner_up_points": second["points"] if second else None,
                        "judges_counted": len(counted),
                        "region_winners": region_winners,
                        "regional_split": len(set(region_winners.values())) > 1})
        log(f"  {cat['slug']:22} winner: {summary[-1]['winner_name']}  ({len(counted)} judges)")
    write_json(DATA / "results" / "summary.json", {"year": cfg.awards["year"], "generated_at": now_iso(),
                                                   "categories": summary})
    write_json(DATA / "results" / "self_preference.json",
               sorted(self_pref, key=lambda r: -r["delta"]))


# ── hash ─────────────────────────────────────────────────────────────────

def cmd_hash(cfg: Config, args) -> None:
    h = hashlib.sha256()
    files = sorted(p for d in ("results", "ballots") for p in (DATA / d).rglob("*.json"))
    for p in files:
        h.update(str(p.relative_to(DATA)).encode())
        h.update(p.read_bytes())
    print(f"sha256 {h.hexdigest()}  ({len(files)} files in data/results and data/ballots)")
    # data/hash.json is committed before the results themselves (only results/ and ballots/ are embargoed).
    write_json(DATA / "hash.json", {"sha256": h.hexdigest(), "files": len(files), "generated_at": now_iso(),
                                    "covers": ["data/results/**/*.json", "data/ballots/**/*.json"]})


# ── CLI ──────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="AIwarded: AI models pick the year's winners.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    def common(p, calls=False):
        p.add_argument("--category", action="append", help="only this category (repeatable)")
        p.add_argument("--judge", action="append", help="only this judge (repeatable)")
        if calls:
            p.add_argument("--mock", action="store_true", help="fake model answers, no API calls")
            p.add_argument("--dry-run", action="store_true", help="print prompts, make no calls")
            p.add_argument("--force", action="store_true", help="redo calls that are already cached")
            p.add_argument("--workers", type=int, default=8, help="parallel requests (default 8)")
        return p

    common(sub.add_parser("check", help="verify judges on OpenRouter"))
    common(sub.add_parser("estimate", help="estimate number of calls and cost"))
    common(sub.add_parser("nominate", help="collect nominations"), calls=True)
    m = common(sub.add_parser("merge", help="merge nominations for review"))
    m.add_argument("--force", action="store_true", help="rebuild even reviewed categories")
    vp = common(sub.add_parser("vote", help="run the vote"), calls=True)
    vp.add_argument("--runs", type=int, help="override runs per judge")
    vp.add_argument("--allow-unreviewed", action="store_true", help="vote on unreviewed nominees")
    sub.add_parser("tally", help="count the votes (always all categories)")
    sub.add_parser("hash", help="hash results for pre-commitment")

    args = parser.parse_args()
    cfg = Config(args)
    {"check": cmd_check, "estimate": cmd_estimate, "nominate": cmd_nominate, "merge": cmd_merge,
     "vote": cmd_vote, "tally": cmd_tally, "hash": cmd_hash}[args.cmd](cfg, args)


if __name__ == "__main__":
    main()
