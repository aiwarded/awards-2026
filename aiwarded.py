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
    text = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    text = re.sub(r"\(.*?\)", " ", text)               # drop parentheticals
    text = re.sub(r"[^a-z0-9]+", " ", text)
    words = [w for w in text.split() if w not in {"the", "a", "an", "of", "and"}]
    return " ".join(words)


def same_candidate(a: str, b: str) -> bool:
    """Two name keys refer to the same candidate if equal, or if every word of the
    shorter one appears in the longer one ("gpt 6 3 astra" vs "openai gpt 6 3 astra").
    Whole words only, so "example 1" never matches "example 14"."""
    if a == b:
        return True
    wa, wb = a.split(), b.split()
    short, long_ = (wa, wb) if len(wa) <= len(wb) else (wb, wa)
    if len(" ".join(short)) < 6:
        return False
    return set(short) <= set(long_)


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

class ModelError(Exception):
    pass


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
            "max_tokens": voting["max_tokens"],
            "temperature": 0,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "strict": True, "schema": schema},
            },
        }
        if seed is not None:
            payload["seed"] = seed
        if judge.get("reasoning"):
            payload["reasoning"] = judge["reasoning"]
        is_openrouter = judge.get("provider", "openrouter") == "openrouter"
        if web and is_openrouter:
            payload["plugins"] = [{"id": "web",
                                   "max_results": self.cfg.awards["nomination"]["web_max_results"]}]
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
                    raise ModelError(f"provider error: {body['error']}")
                choice = body["choices"][0]
                content = choice["message"].get("content") or ""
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
            except (json.JSONDecodeError, jsonschema.ValidationError, KeyError, IndexError,
                    ModelError) as exc:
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
            if resp.status_code >= 400:
                raise ModelError(f"HTTP {resp.status_code}: {resp.text[:300]}")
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
            if out.exists() and not args.force:
                continue
            tasks.append((cat, judge, out))
    log(f"nominate: {len(tasks)} calls ({len(cfg.categories)} categories x {len(nominators)} nominators)")

    def run(task):
        cat, judge, out = task
        user = render(cfg.prompts["nominate"], **cfg.period,
                      category_title=cat["title"], category_question=cat["question"],
                      nominee_type=cat["nominee_type"], category_guidance=guidance_line(cat),
                      max_per_model=a["nomination"]["max_per_model"])
        messages = [{"role": "system", "content": cfg.system_prompt()},
                    {"role": "user", "content": user}]
        if args.dry_run:
            return log(f"--- {cat['slug']} / {judge['slug']} ---\n{user}\n")
        started = now_iso()
        try:
            answer, meta = client.chat(judge, messages, cfg.schemas["nominations"], "nominations",
                                       seed=a["voting"]["seed"], web=a["nomination"]["web_search"],
                                       mock_fn=lambda: mock_nominations(cat, judge))
            error = None
        except ModelError as exc:
            answer, meta, error = None, {}, str(exc)
        write_json(out, {"category": cat["slug"], "judge": judge["slug"], "model": judge["model"],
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
    n_cfg = cfg.awards["nomination"]
    for cat in cfg.categories:
        out = DATA / "nominees" / f"{cat['slug']}.json"
        if out.exists() and read_json(out).get("reviewed") and not args.force:
            log(f"  {cat['slug']:22} skipped (already reviewed; --force to rebuild)")
            continue
        folder = RAW / "nominations" / cat["slug"]
        groups: dict[str, dict] = {}
        declined = []
        for f in sorted(folder.glob("*.json")) if folder.exists() else []:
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
                match = next((k for k in groups if same_candidate(k, key)), None)
                g = groups.setdefault(match or key, {"names": [], "proposals": []})
                g["names"].append(c["name"])
                g["proposals"].append({"judge": rec["judge"], "position": pos + 1, **c})

        merged = []
        for g in groups.values():
            judges = sorted({p["judge"] for p in g["proposals"]})
            best = min(g["proposals"], key=lambda p: p["position"])
            name = max(set(g["names"]), key=g["names"].count)
            sources = []
            for p in sorted(g["proposals"], key=lambda p: p["position"]):
                for s in p.get("sources", []):
                    if s not in sources and s.startswith("http"):
                        sources.append(s)
            merged.append({
                "name": name,
                "summary": best["summary"],
                "date": best.get("date"),
                "sources": sources[:5],
                "proposed_by": judges,
                "support": len(judges),
                "mean_position": round(mean(p["position"] for p in g["proposals"]), 2),
                "aliases": sorted(set(g["names"]) - {name}),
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
            m["affiliations"] = affiliations_for(f"{m['name']} {m['summary']}", cfg.all_judges)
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
                                             "support", "affiliations", "verified")} for m in kept],
            "dropped": [{k: m[k] for k in ("name", "support", "proposed_by")} for m in dropped][:30],
            "declined": declined,
        })
        log(f"  {cat['slug']:22} {len(kept):2} nominees, {len(dropped):3} dropped, {len(declined)} declined")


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
        if len(nominees) < 2:
            log(f"  {cat['slug']:22} fewer than 2 nominees, skipped")
            continue
        for judge in cfg.judges:
            for run in range(1, runs + 1):
                out = RAW / "votes" / cat["slug"] / judge["slug"] / f"run-{run}.json"
                if out.exists() and not args.force and read_json(out).get("answer") is not None:
                    continue
                tasks.append((cat, nominees, judge, run, out))
    log(f"vote: {len(tasks)} calls")

    def run_one(task):
        cat, nominees, judge, run, out = task
        seed = v["seed"] + run
        rng = random.Random(f"{v['seed']}:{cat['slug']}:{judge['slug']}:{run}")
        order = nominees[:]
        rng.shuffle(order)
        ids = [n["id"] for n in order]
        user = render(cfg.prompts["vote"], **cfg.period,
                      category_title=cat["title"], category_question=cat["question"],
                      category_guidance=guidance_line(cat), nominees=nominees_block(order),
                      top_k=min(top_k, len(ids)))
        messages = [{"role": "system", "content": cfg.system_prompt()},
                    {"role": "user", "content": user}]
        if args.dry_run:
            return log(f"--- {cat['slug']} / {judge['slug']} / run {run} ---\n{user}\n")
        schema = ballot_schema(cfg.schemas["ballot"], ids)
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
        write_json(out, {"category": cat["slug"], "judge": judge["slug"], "model": judge["model"],
                         "run": run, "seed": seed, "order": ids, "started_at": started,
                         "finished_at": now_iso(), "messages": messages, "answer": answer,
                         "meta": meta, "error": error})
        status = "ERROR " + error[:80] if error else ("declined" if answer.get("declined")
                                                      else " > ".join(r["id"] for r in answer["ranking"][:3]))
        log(f"  {cat['slug']:22} {judge['slug']:10} run {run}  {status}")

    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run_one, tasks))
    if not args.dry_run:
        build_ballots(cfg, top_k)


def build_ballots(cfg: Config, top_k: int) -> None:
    """Combine each judge's runs into one ballot: mean Borda points per nominee."""
    for cat in cfg.categories:
        cat_dir = RAW / "votes" / cat["slug"]
        if not cat_dir.exists():
            continue
        for judge_dir in sorted(p for p in cat_dir.iterdir() if p.is_dir()):
            judge = next((j for j in cfg.all_judges if j["slug"] == judge_dir.name), None)
            runs = [read_json(f) for f in sorted(judge_dir.glob("run-*.json"))]
            valid = [r for r in runs if r.get("answer") and not r["answer"].get("declined")]
            declined = [r for r in runs if r.get("answer") and r["answer"].get("declined")]
            points: dict[str, float] = {}
            for r in valid:
                for pos, item in enumerate(r["answer"]["ranking"]):
                    points[item["id"]] = points.get(item["id"], 0) + (top_k - pos)
            if valid:
                points = {k: round(p / len(valid), 3) for k, p in points.items()}
            ranking = sorted(points, key=lambda k: -points[k])
            firsts = [r["answer"]["ranking"][0]["id"] for r in valid if r["answer"]["ranking"]]
            sets = [set(i["id"] for i in r["answer"]["ranking"]) for r in valid]
            jacc = [len(a & b) / len(a | b) for i, a in enumerate(sets) for b in sets[i + 1:] if a | b]
            write_json(DATA / "ballots" / cat["slug"] / f"{judge_dir.name}.json", {
                "category": cat["slug"],
                "judge": judge_dir.name,
                "model": judge["model"] if judge else None,
                "runs_total": len(runs),
                "runs_valid": len(valid),
                "declined": len(declined) > len(valid),
                "decline_reasons": [r["answer"].get("decline_reason") for r in declined],
                "errors": [r["error"] for r in runs if r.get("error")],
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


def winner(points: dict[str, float]) -> str | None:
    return max(points, key=points.get) if points else None


def cmd_tally(cfg: Config, args) -> None:
    judges = {j["slug"]: j for j in cfg.all_judges}
    summary, self_pref = [], []
    for cat in cfg.categories:
        nom_path = DATA / "nominees" / f"{cat['slug']}.json"
        ballot_dir = DATA / "ballots" / cat["slug"]
        if not nom_path.exists() or not ballot_dir.exists():
            continue
        nominees = {n["id"]: n for n in read_json(nom_path)["nominees"]}
        ballots = [read_json(f) for f in sorted(ballot_dir.glob("*.json"))]
        counted = [b for b in ballots if not b["declined"] and b["points"]]
        totals = borda(counted)
        firsts = {nid: sum(1 for b in counted if b["ranking"] and b["ranking"][0] == nid) for nid in nominees}
        # Ties: more first places wins, then the nominee with broader nomination support.
        ranking = sorted(nominees, key=lambda nid: (-totals.get(nid, 0), -firsts[nid],
                                                    -nominees[nid].get("support", 0)))

        def group_winner(pred):
            pts = borda([b for b in counted if pred(judges.get(b["judge"], {}))])
            return {"winner": winner(pts), "judges": sum(1 for b in counted if pred(judges.get(b["judge"], {})))}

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
            "ranking": rows,
            "by_region": {r: group_winner(lambda j, r=r: j.get("region") == r) for r in regions},
            "by_tier": {t: group_winner(lambda j, t=t: j.get("tier") == t) for t in ("frontier", "regional")},
        }
        write_json(DATA / "results" / f"{cat['slug']}.json", result)
        summary.append({"category": cat["slug"], "title": cat["title"], "block": cat["block"],
                        "winner": result["winner"],
                        "winner_name": nominees[result["winner"]]["name"] if result["winner"] else None,
                        "judges_counted": len(counted)})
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
    common(sub.add_parser("tally", help="count the votes"))
    common(sub.add_parser("hash", help="hash results for pre-commitment"))

    args = parser.parse_args()
    cfg = Config(args)
    {"check": cmd_check, "estimate": cmd_estimate, "nominate": cmd_nominate, "merge": cmd_merge,
     "vote": cmd_vote, "tally": cmd_tally, "hash": cmd_hash}[args.cmd](cfg, args)


if __name__ == "__main__":
    main()
