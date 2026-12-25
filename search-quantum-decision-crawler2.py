#!/usr/bin/env python3
"""
search-quantum-decision-crawler2.py

Same Exa-seeded quantum-decision crawler as search-quantum-decision-crawler.py,
with a Rich terminal UI: colored panels for status, seeds, live log, and stats.
"""


from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import queue
import random
import re
import threading
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Iterable
from urllib.parse import urldefrag, urljoin, urlparse

import requests
from bs4 import BeautifulSoup

from rich.console import Console, Group
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.progress import BarColumn, Progress, TextColumn, TimeElapsedColumn

EXA_SEARCH_URL = "https://api.exa.ai/search"

HIGH_VALUE = {
    "docs", "doc", "api", "reference", "spec", "guide", "tutorial", "handbook",
    "research", "paper", "whitepaper", "report", "publication", "arxiv",
    "about", "company", "team", "blog", "news", "learn", "resources",
    "developers", "overview", "features", "changelog", "releases", "article",
}
LOW_VALUE = {
    "signout", "logout", "signin", "login", "cart", "checkout", "privacy",
    "terms", "cookie", "share", "wp-admin", "feed", "rss",
}
INDEX_PATHS = (
    "/docs", "/documentation", "/api", "/blog", "/news", "/research",
    "/papers", "/learn", "/guide", "/reference", "/sitemap", "/about",
    "/resources", "/wiki",
)


def now_ts() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def clamp01(x: float) -> float:
    return 0.0 if x < 0 else 1.0 if x > 1 else x


def norm_url(base: str, href: str) -> str | None:
    if not href:
        return None
    href = href.strip()
    if href.startswith(("mailto:", "javascript:", "tel:", "data:")):
        return None
    absolute = urljoin(base, href)
    absolute, _frag = urldefrag(absolute)
    parsed = urlparse(absolute)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return None
    # drop obvious tracking params only; keep the rest
    return absolute


def host_of(url: str) -> str:
    return urlparse(url).netloc.lower()


def path_of(url: str) -> str:
    return urlparse(url).path or "/"


def tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{3,}", (text or "").lower()))


def stable_unit(text: str) -> float:
    digest = hashlib.sha256(text.encode("utf-8", "ignore")).digest()
    return int.from_bytes(digest[:8], "big") / float(2**64 - 1)


@dataclass(order=True)
class FrontierItem:
    sort_key: tuple
    url: str = field(compare=False)
    depth: int = field(compare=False)
    parent: str | None = field(compare=False)
    anchor: str = field(compare=False)
    score: float = field(compare=False)
    meta: dict = field(compare=False, default_factory=dict)


class QuantumScorer:
    """5-feature goodness probability.

    Uses Qiskit Aer Sampler if importable; otherwise a small complex-state
    model that mirrors the repo pipeline: feature matrix -> row magnitudes
    and phases -> biased P(good).
    """

    def __init__(self, shots: int = 256, seed: int = 7):
        self.shots = shots
        self.seed = seed
        self.backend = "numpy"
        self._sampler = None
        self._circuit = None
        try:
            from qiskit import QuantumCircuit
            from qiskit.circuit import ParameterVector
            from qiskit.primitives import StatevectorSampler

            self._theta = ParameterVector("theta", 4)
            self._phi = ParameterVector("phi", 4)
            qc = QuantumCircuit(5, 1)
            for i in range(4):
                qc.ry(self._theta[i], i)
                qc.rz(self._phi[i], i)
            qc.cx(0, 1)
            qc.cx(1, 2)
            qc.cx(2, 3)
            for i in range(4):
                qc.cry(self._theta[i], i, 4)
            qc.measure(4, 0)
            self._circuit = qc
            self._sampler = StatevectorSampler(seed=seed)
            self.backend = "qiskit-statevector"
        except Exception:
            self._sampler = None

    def score(self, features: list[float]) -> float:
        feats = [clamp01(float(x)) for x in features[:8]]
        while len(feats) < 8:
            feats.append(0.5)
        mags = []
        phases = []
        for i in range(4):
            mags.append(math.pi * feats[i])
            phases.append(2 * math.pi * feats[i + 4])
        if self._sampler is not None:
            try:
                bound = self._circuit.assign_parameters(
                    {self._theta: mags, self._phi: phases}
                )
                job = self._sampler.run([bound], shots=self.shots)
                counts = job.result()[0].data.c.get_counts()
                total = sum(counts.values()) or 1
                return counts.get("1", 0) / total
            except Exception:
                pass
        # numpy fallback: amplitude of goodness from entangled feature state
        amp = 0j
        for i, (th, ph) in enumerate(zip(mags, phases)):
            amp += math.sin(th / 2) * complex(math.cos(ph), math.sin(ph)) / (i + 1)
        p = abs(amp) ** 2
        return clamp01(p / (p + 0.35))


class HybridScorer:
    def __init__(self, args, quantum: QuantumScorer):
        self.args = args
        self.quantum = quantum
        weights = [
            max(0.0, args.quantum_weight),
            max(0.0, args.heuristic_weight),
            max(0.0, args.relevance_weight),
            max(0.0, args.exploration_weight),
        ]
        s = sum(weights) or 1.0
        self.wq, self.wh, self.wr, self.we = [w / s for w in weights]
        self.keywords = [k.strip().lower() for k in args.relevance_keywords.split(",") if k.strip()]

    def temperature(self, pages_done: int) -> float:
        t0 = self.args.annealing_initial_temp
        t1 = self.args.annealing_final_temp
        span = max(1, self.args.max_pages)
        x = min(1.0, pages_done / span)
        schedule = self.args.annealing_schedule
        if self.args.crawl_type != "anneal" and not self.args.always_anneal:
            return self.args.exploration_temperature
        if schedule == "linear":
            t = t0 + (t1 - t0) * x
        elif schedule == "exponential":
            t = t1 + (t0 - t1) * math.exp(-4 * x)
        else:
            t = t1 + 0.5 * (t0 - t1) * (1 + math.cos(math.pi * x))
        return max(0.0, t)

    def heuristic(self, url: str, anchor: str, parent: str | None, depth: int, title: str) -> float:
        p = urlparse(url)
        path = p.path or "/"
        tokens = tokenize(path + " " + anchor + " " + title)
        score = 0.45
        score += 0.12 * (1.0 - min(len(url), 180) / 180)
        score += 0.08 * (1.0 - min(path.count("/"), 8) / 8)
        score += 0.10 * min(1.0, len(tokens & HIGH_VALUE) / 3)
        if parent and host_of(url) == host_of(parent):
            score += 0.12
        score -= 0.04 * min(depth, 6)
        if tokens & LOW_VALUE or any(bad in url.lower() for bad in LOW_VALUE):
            score *= 0.25
        return clamp01(score)

    def relevance(self, url: str, anchor: str, title: str, snippet: str) -> float:
        if not self.keywords:
            return 0.5
        blob = " ".join([url, anchor, title, snippet]).lower()
        hits = sum(1 for k in self.keywords if k in blob)
        return hits / len(self.keywords)

    def exploration(self, url: str, temperature: float) -> float:
        base = stable_unit(url)
        noise = random.random()
        mixed = (1 - temperature) * base + temperature * noise
        return clamp01(mixed)

    def quantum_features(self, url: str, anchor: str, parent: str | None, depth: int, title: str) -> list[float]:
        path = path_of(url)
        same = 1.0 if parent and host_of(url) == host_of(parent) else 0.0
        kw = min(1.0, len(tokenize(anchor + " " + path) & HIGH_VALUE) / 3)
        return [
            1.0 - min(len(url), 200) / 200,
            1.0 - min(len(path), 120) / 120,
            min(len(anchor), 80) / 80,
            kw,
            same,
            1.0 - min(depth, 8) / 8,
            min(len(title), 80) / 80,
            stable_unit(url + anchor),
        ]

    def score_candidate(self, url, anchor, parent, depth, title, snippet, pages_done) -> dict:
        feats = self.quantum_features(url, anchor, parent, depth, title)
        q = self.quantum.score(feats)
        h = self.heuristic(url, anchor, parent, depth, title)
        r = self.relevance(url, anchor, title, snippet)
        temp = self.temperature(pages_done)
        e = self.exploration(url, temp)
        mode = self.args.crawl_type
        if mode == "quantum":
            final = q
        elif mode == "heuristic":
            final = h
        elif mode in ("bfs", "dfs"):
            final = 0.5
        else:
            final = self.wq * q + self.wh * h + self.wr * r + self.we * e
        final = self._path_bias(final, url, parent, mode)
        return {
            "score": clamp01(final),
            "quantum": q,
            "heuristic": h,
            "relevance": r,
            "exploration": e,
            "temperature": temp,
        }

    def _path_bias(self, score: float, url: str, parent: str | None, mode: str) -> float:
        if not parent:
            return score
        child_path = path_of(url).rstrip("/") or "/"
        parent_path = path_of(parent).rstrip("/") or "/"
        same = host_of(url) == host_of(parent)
        if mode == "same-host":
            score = score * 0.35 + (0.65 if same else 0.05)
        elif mode == "path-prefix":
            extends = same and (child_path.startswith(parent_path) or parent_path == "/")
            score = score * 0.4 + (0.55 if extends else 0.08)
        elif mode == "path-climb":
            shorter = same and len(child_path) < len(parent_path)
            score = score * 0.5 + (0.4 if shorter else 0.1)
        elif mode == "sitemap":
            hit = any(child_path.lower().startswith(p) or p.strip("/") in child_path.lower() for p in INDEX_PATHS)
            score = score * 0.45 + (0.5 if hit else 0.1)
        elif mode == "hub-spoke":
            segs = [s for s in child_path.split("/") if s]
            hub = len(segs) <= 2
            score = score * 0.5 + (0.45 if hub else 0.12)
        return clamp01(score)


def fetch_exa_seeds(query: str, num: int, api_key: str, search_type: str, include_domains: list[str]) -> list[dict]:
    payload = {
        "query": query,
        "type": search_type,
        "numResults": num,
        "contents": {"highlights": True},
    }
    if include_domains:
        payload["includeDomains"] = include_domains
    resp = requests.post(
        EXA_SEARCH_URL,
        headers={
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "Authorization": f"Bearer {api_key}",
        },
        json=payload,
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()
    results = data.get("results") or []
    seeds = []
    for item in results:
        url = item.get("url")
        if not url:
            continue
        highlights = item.get("highlights") or []
        if highlights and isinstance(highlights[0], dict):
            snippet = " ".join(h.get("text", "") for h in highlights)
        else:
            snippet = " ".join(str(h) for h in highlights)
        seeds.append({
            "url": url,
            "title": item.get("title") or "",
            "snippet": snippet or (item.get("text") or "")[:400],
            "score": item.get("score"),
        })
    return seeds


def load_seed_file(path: str) -> list[str]:
    urls = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line and not line.startswith("#"):
                urls.append(line)
    return urls


def extract_links(base_url: str, html: str) -> tuple[str, str, list[tuple[str, str]]]:
    soup = BeautifulSoup(html, "html.parser")
    title = (soup.title.get_text(" ", strip=True) if soup.title else "")[:200]
    text = soup.get_text(" ", strip=True)
    snippet = text[:400]
    links = []
    seen = set()
    for a in soup.find_all("a", href=True):
        url = norm_url(base_url, a.get("href"))
        if not url or url in seen:
            continue
        seen.add(url)
        anchor = a.get_text(" ", strip=True)[:160]
        links.append((url, anchor))
        if len(links) >= 80:
            break
    return title, snippet, links


def fetch_page(url: str, timeout: float, user_agent: str) -> dict:
    started = time.time()
    try:
        resp = requests.get(
            url,
            timeout=timeout,
            headers={"User-Agent": user_agent, "Accept": "text/html,application/xhtml+xml"},
            allow_redirects=True,
        )
        ctype = resp.headers.get("Content-Type", "")
        html = resp.text if "html" in ctype.lower() or not ctype else ""
        title, snippet, links = ("", "", [])
        if html:
            title, snippet, links = extract_links(resp.url, html)
        return {
            "ok": True,
            "url": url,
            "final_url": resp.url,
            "http_status": resp.status_code,
            "content_type": ctype,
            "title": title,
            "snippet": snippet,
            "links": links,
            "fetch_seconds": round(time.time() - started, 3),
            "reason": "ok" if resp.status_code < 400 else f"http_{resp.status_code}",
        }
    except Exception as exc:
        return {
            "ok": False,
            "url": url,
            "final_url": url,
            "http_status": None,
            "content_type": "",
            "title": "",
            "snippet": "",
            "links": [],
            "fetch_seconds": round(time.time() - started, 3),
            "reason": type(exc).__name__,
        }


class Crawler:
    def __init__(self, args, scorer: HybridScorer, seeds: list[dict]):
        self.args = args
        self.scorer = scorer
        self.seeds = seeds
        self.visited = set()
        self.lock = threading.Lock()
        self.pages = 0
        self.records = []
        self.dead_ends = defaultdict(int)
        self.children_by_parent = defaultdict(list)
        self.rng = random.Random(args.seed)

    def _allow(self, url: str) -> bool:
        host = host_of(url)
        if self.args.allow_hosts:
            allowed = {h.strip().lower() for h in self.args.allow_hosts.split(",") if h.strip()}
            if host not in allowed and not any(host.endswith("." + h) for h in allowed):
                return False
        return True

    def run(self) -> list[dict]:
        mode = self.args.crawl_type
        if mode == "dfs":
            frontier: deque = deque()
            push = frontier.append
            pop = frontier.pop
        elif mode == "bfs":
            frontier = deque()
            push = frontier.append
            pop = frontier.popleft
        elif mode == "quantum-walk":
            return self._run_quantum_walk()
        else:
            frontier = []  # list of FrontierItem, max-heap via negative score
            push = None
            pop = None

        for seed in self.seeds:
            item = FrontierItem((0, 0), seed["url"], 0, None, seed.get("title") or "", 1.0, seed)
            if mode in ("bfs", "dfs"):
                push(item)
            else:
                import heapq
                heapq.heappush(frontier, FrontierItem((-1.0, 0), seed["url"], 0, None, "", 1.0, seed))

        seq = 0
        if mode in ("bfs", "dfs"):
            while frontier and self.pages < self.args.max_pages:
                item = pop()
                self._crawl_one(item, frontier, push, seq)
                seq += 1
        else:
            import heapq
            while frontier and self.pages < self.args.max_pages:
                item = heapq.heappop(frontier)
                if item.url in self.visited:
                    continue
                self._crawl_one(item, frontier, None, seq)
                seq += 1
        return self.records

    def _crawl_one(self, item: FrontierItem, frontier, push, seq: int):
        with self.lock:
            if item.url in self.visited or self.pages >= self.args.max_pages:
                return
            if item.depth > self.args.max_depth:
                return
            self.visited.add(item.url)
            self.pages += 1
            page_no = self.pages
        fetched = fetch_page(item.url, self.args.timeout, self.args.user_agent)
        links = fetched["links"] if fetched["ok"] else []
        enqueued = 0
        scored_children = []
        for url, anchor in links:
            if url in self.visited or not self._allow(url):
                continue
            if item.depth + 1 > self.args.max_depth:
                continue
            detail = self.scorer.score_candidate(
                url, anchor, fetched["final_url"], item.depth + 1,
                fetched["title"], fetched["snippet"], page_no,
            )
            child = FrontierItem(
                (-detail["score"], seq, enqueued),
                url,
                item.depth + 1,
                fetched["final_url"],
                anchor,
                detail["score"],
                detail,
            )
            scored_children.append(child)
        if self.args.crawl_type == "beam":
            scored_children.sort(key=lambda c: c.score, reverse=True)
            scored_children = scored_children[: self.args.beam_width]
        if self.args.crawl_type == "path-climb" and len(scored_children) < self.args.dead_end_threshold:
            self.dead_ends[item.parent or item.url] += 1
            # re-boost siblings already known
            for sib in self.children_by_parent.get(item.parent or "", []):
                sib.score = clamp01(sib.score + self.args.backtrack_boost)
                sib.sort_key = (-sib.score, seq, 0)
                scored_children.append(sib)
        self.children_by_parent[fetched["final_url"]] = scored_children
        if len(scored_children) < self.args.dead_end_threshold:
            self.dead_ends[fetched["final_url"]] += 1

        if self.args.crawl_type in ("bfs", "dfs"):
            for child in scored_children:
                push(child)
                enqueued += 1
        else:
            import heapq
            for child in scored_children:
                if self.dead_ends[item.parent or ""] >= self.args.dead_ends_before_boost:
                    child.score = clamp01(child.score + self.args.backtrack_boost)
                    child.sort_key = (-child.score, seq, enqueued)
                heapq.heappush(frontier, child)
                enqueued += 1

        record = {
            "url": item.url,
            "final_url": fetched["final_url"],
            "depth": item.depth,
            "status": "ok" if fetched["ok"] else "error",
            "reason": fetched["reason"],
            "http_status": fetched["http_status"],
            "content_type": fetched["content_type"],
            "fetch_seconds": fetched["fetch_seconds"],
            "title": fetched["title"],
            "snippet": fetched["snippet"],
            "out_links_found": len(links),
            "out_links_enqueued": enqueued,
            "priority": item.score,
            "crawl_type": self.args.crawl_type,
            "hybrid_branch_dead_ends": self.dead_ends[item.parent or item.url],
            "score_detail": item.meta if isinstance(item.meta, dict) else {},
            "ts": now_ts(),
        }
        with self.lock:
            self.records.append(record)
        if self.args.debug:
            print(f"[{page_no}] d={item.depth} p={item.score:.3f} {item.url} -> {enqueued} links")

    def _run_quantum_walk(self) -> list[dict]:
        """Biased quantum-walk style traversal.

        At each step the walker amplitudes prefer:
          child (extend path), sibling (same parent), parent (climb), stay.
        A measurement sample picks the next URL. This is a classical sampler
        over those four path moves, with amplitudes from the hybrid scorer.
        """
        if not self.seeds:
            return []
        current = FrontierItem((0,), self.seeds[0]["url"], 0, None, "", 1.0, {})
        parent_stack = []
        sibling_pool = []
        while self.pages < self.args.max_pages and current is not None:
            self._crawl_one_walk(current)
            # last record's children were stored
            children = self.children_by_parent.get(current.url, [])
            moves = []
            # stay
            moves.append(("stay", 0.08, current))
            if parent_stack:
                moves.append(("parent", 0.18, parent_stack[-1]))
            for sib in sibling_pool[:6]:
                if sib.url not in self.visited:
                    moves.append(("sibling", 0.15 + 0.2 * sib.score, sib))
            for child in children[:8]:
                if child.url not in self.visited:
                    moves.append(("child", 0.25 + 0.55 * child.score, child))
            if not any(name != "stay" for name, _, _ in moves):
                # jump to an unused Exa seed
                unused = [s for s in self.seeds if s["url"] not in self.visited]
                if not unused:
                    break
                current = FrontierItem((0,), unused[0]["url"], 0, None, "", 0.9, {})
                continue
            weights = [w for _, w, _ in moves]
            total = sum(weights) or 1.0
            pick = self.rng.random() * total
            acc = 0.0
            chosen = moves[0][2]
            chosen_name = moves[0][0]
            for name, w, node in moves:
                acc += w
                if pick <= acc:
                    chosen = node
                    chosen_name = name
                    break
            if chosen_name == "child":
                parent_stack.append(current)
                sibling_pool = children
            elif chosen_name == "parent" and parent_stack:
                current_parent = parent_stack.pop()
                chosen = current_parent
            if chosen_name != "stay":
                current = chosen
            else:
                # force progress: take best unvisited child if any
                fresh = [c for c in children if c.url not in self.visited]
                if fresh:
                    parent_stack.append(current)
                    sibling_pool = children
                    current = max(fresh, key=lambda c: c.score)
                else:
                    current = None
        return self.records

    def _crawl_one_walk(self, item: FrontierItem):
        dummy = []
        self._crawl_one(item, dummy, dummy.append, self.pages)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Exa-seeded quantum decision crawler")
    p.add_argument("--exa-query", default="", help="Exa natural-language query used to mint seed URLs")
    p.add_argument("--exa-num-results", type=int, default=8)
    p.add_argument("--exa-type", default="auto", choices=["auto", "neural", "keyword", "fast"])
    p.add_argument("--exa-include-domains", default="", help="Comma-separated domains for Exa includeDomains")
    p.add_argument("--exa-api-key", default="", help="Defaults to EXA_API_KEY")
    p.add_argument("--seeds", default="", help="Optional seeds file, one URL per line, merged with Exa")
    p.add_argument("--out", default="crawl.jsonl")
    p.add_argument("--seeds-out", default="", help="Write resolved seed URLs to this file")
    p.add_argument("--max-pages", type=int, default=40)
    p.add_argument("--max-depth", type=int, default=2)
    p.add_argument("--workers", type=int, default=4, help="Reserved; fetch is sequential per frontier pop to keep scoring deterministic")
    p.add_argument("--timeout", type=float, default=12.0)
    p.add_argument("--user-agent", default="search-quantum-decision-crawler/0.1")
    p.add_argument("--allow-hosts", default="", help="Comma-separated host allowlist")
    p.add_argument(
        "--crawl-type",
        default="hybrid",
        choices=[
            "hybrid", "quantum", "heuristic", "anneal",
            "bfs", "dfs", "beam", "quantum-walk",
            "hub-spoke", "same-host", "path-prefix", "path-climb", "sitemap",
        ],
    )
    p.add_argument("--beam-width", type=int, default=4)
    p.add_argument("--quantum-weight", type=float, default=0.40)
    p.add_argument("--heuristic-weight", type=float, default=0.30)
    p.add_argument("--relevance-weight", type=float, default=0.20)
    p.add_argument("--exploration-weight", type=float, default=0.10)
    p.add_argument("--exploration-temperature", type=float, default=0.25)
    p.add_argument("--always-anneal", action="store_true")
    p.add_argument("--annealing-schedule", default="cosine", choices=["linear", "cosine", "exponential"])
    p.add_argument("--annealing-initial-temp", type=float, default=0.8)
    p.add_argument("--annealing-final-temp", type=float, default=0.05)
    p.add_argument("--relevance-keywords", default="")
    p.add_argument("--dead-end-threshold", type=int, default=2)
    p.add_argument("--backtrack-boost", type=float, default=0.2)
    p.add_argument("--dead-ends-before-boost", type=int, default=2)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--shots", type=int, default=256)
    p.add_argument("--debug", action="store_true")
    return p.parse_args()




console = Console(force_terminal=True, force_interactive=True)

CRAWL_COLORS = {
    "hybrid": "cyan",
    "quantum": "magenta",
    "heuristic": "yellow",
    "anneal": "bright_red",
    "bfs": "green",
    "dfs": "blue",
    "beam": "bright_cyan",
    "quantum-walk": "bright_magenta",
    "hub-spoke": "orange3",
    "same-host": "green3",
    "path-prefix": "turquoise2",
    "path-climb": "gold1",
    "sitemap": "steel_blue1",
}


class UIState:
    def __init__(self, args):
        self.args = args
        self.phase = "boot"
        self.backend = "-"
        self.seeds = []
        self.log_lines = []
        self.last_title = ""
        self.last_url = ""
        self.last_score = 0.0
        self.pages = 0
        self.enqueued = 0
        self.errors = 0
        self.frontier = 0
        self.started = time.time()
        self.done = False
        self.error = ""

    def log(self, msg: str, style: str = "white"):
        stamp = time.strftime("%H:%M:%S")
        self.log_lines.append((stamp, style, msg))
        keep = max(8, (console.size.height or 24) - 16)
        self.log_lines = self.log_lines[-keep:]


class Fullscreen:
    """Force the layout to the live terminal size on every paint."""

    def __init__(self, state: "UIState"):
        self.state = state

    def __rich_console__(self, console, options):
        width = console.size.width or options.max_width or 80
        height = console.size.height or options.height or 24
        layout = build_layout(self.state, width, height)
        sized = options.update(width=width, height=height)
        yield from layout.__rich_console__(console, sized)


def build_layout(state: UIState, width: int | None = None, height: int | None = None) -> Layout:
    width = width or console.size.width or 80
    height = height or console.size.height or 24
    layout = Layout(size=height)
    layout.split_column(
        Layout(name="header", size=5),
        Layout(name="body", ratio=1),
        Layout(name="footer", size=3),
    )
    layout["body"].split_row(
        Layout(name="left", ratio=2),
        Layout(name="right", ratio=3),
    )
    layout["left"].split_column(
        Layout(name="stats", size=12),
        Layout(name="seeds", ratio=1),
    )
    layout["right"].split_column(
        Layout(name="current", size=8),
        Layout(name="log", ratio=1),
    )
    color = CRAWL_COLORS.get(state.args.crawl_type, "cyan")
    title = Text.assemble(
        (" SEARCH ", "bold white on " + color),
        (" quantum decision crawler ", "bold " + color),
        ("  ", ""),
        (state.phase.upper(), "bold yellow"),
    )
    meta = Text.from_markup(
        f"[dim]type[/] [bold {color}]{state.args.crawl_type}[/]  "
        f"[dim]backend[/] [bold]{state.backend}[/]  "
        f"[dim]depth[/] {state.args.max_depth}  "
        f"[dim]cap[/] {state.args.max_pages}  "
        f"[dim]out[/] {state.args.out}"
    )
    layout["header"].update(Panel(Group(title, meta), border_style=color, title="crawler2"))

    elapsed = int(time.time() - state.started)
    bar_width = 24
    frac = 0 if state.args.max_pages <= 0 else min(1.0, state.pages / state.args.max_pages)
    filled = int(bar_width * frac)
    bar = "█" * filled + "░" * (bar_width - filled)
    stats = Table.grid(padding=(0, 1))
    stats.add_column(style="dim", width=12)
    stats.add_column()
    stats.add_row("pages", f"[bold]{state.pages}[/]/{state.args.max_pages}  [{color}]{bar}[/]")
    stats.add_row("enqueued", str(state.enqueued))
    stats.add_row("frontier", str(state.frontier))
    stats.add_row("errors", f"[red]{state.errors}[/]" if state.errors else "0")
    stats.add_row("elapsed", f"{elapsed // 60:02d}:{elapsed % 60:02d}")
    stats.add_row("query", (state.args.exa_query or "-")[:42])
    layout["stats"].update(Panel(stats, title="status", border_style="bright_black"))

    seed_table = Table(expand=True, show_header=True, header_style="bold dim", box=None)
    seed_table.add_column("#", width=3)
    seed_table.add_column("seed URL", overflow="ellipsis")
    for i, seed in enumerate(state.seeds[:10], 1):
        seed_table.add_row(str(i), seed.get("url", ""))
    if len(state.seeds) > 10:
        seed_table.add_row("…", f"+{len(state.seeds) - 10} more")
    layout["seeds"].update(Panel(seed_table, title=f"seeds ({len(state.seeds)})", border_style="green"))

    cur = Text()
    cur.append(state.last_url or "waiting for first fetch", style="bold")
    cur.append("\n")
    cur.append(state.last_title or "", style="italic dim")
    cur.append("\n")
    cur.append(f"score {state.last_score:.3f}", style=color)
    layout["current"].update(Panel(cur, title="current page", border_style=color))

    log = Text()
    if not state.log_lines:
        log.append("log idle", style="dim")
    for stamp, style, msg in state.log_lines:
        log.append(stamp + " ", style="dim")
        log.append(msg + "\n", style=style)
    layout["log"].update(Panel(log, title="event log", border_style="white"))

    foot = "q is not captured in this live view — Ctrl-C stops the crawl"
    if state.error:
        foot = state.error
    layout["footer"].update(Panel(Text(foot, style="red" if state.error else "dim"), border_style="bright_black"))
    return layout


def run_with_ui(args, seeds, quantum, scorer) -> list[dict]:
    state = UIState(args)
    state.backend = quantum.backend
    state.seeds = seeds
    state.phase = "crawl"
    state.log("frontier opened", "cyan")
    for seed in seeds[:3]:
        state.log("seed " + seed["url"][:90], "green")

    records = []
    crawler = Crawler(args, scorer, seeds)

    def on_page(record, frontier_size):
        state.pages = len(records) + 1
        state.last_url = record.get("final_url") or record.get("url") or ""
        state.last_title = record.get("title") or ""
        state.last_score = float(record.get("priority") or 0)
        state.enqueued += int(record.get("out_links_enqueued") or 0)
        state.frontier = frontier_size
        if record.get("status") != "ok":
            state.errors += 1
            state.log(f"ERR {record.get('reason')} {state.last_url[:80]}", "red")
        else:
            state.log(
                f"d={record.get('depth')} p={state.last_score:.2f} +{record.get('out_links_enqueued')} {state.last_url[:72]}",
                "white",
            )
        records.append(record)

    with Live(Fullscreen(state), console=console, refresh_per_second=8, screen=True, transient=False, vertical_overflow="crop") as live:
        try:
            records = crawl_instrumented(crawler, on_page, live, state)
            state.phase = "done"
            state.done = True
            state.log(f"finished {len(records)} pages", "bold green")
            live.update(Fullscreen(state))
            time.sleep(0.6)
        except KeyboardInterrupt:
            state.phase = "stopped"
            state.log("interrupted", "yellow")
            live.update(Fullscreen(state))
            time.sleep(0.4)
        except Exception as exc:
            state.phase = "error"
            state.error = f"{type(exc).__name__}: {exc}"
            state.log(state.error, "red")
            live.update(Fullscreen(state))
            time.sleep(1.2)
            raise
    return records


def crawl_instrumented(crawler: "Crawler", on_page, live, state) -> list[dict]:
    """Same frontier policy as Crawler.run, but refreshes the UI after each page."""
    import heapq
    args = crawler.args
    mode = args.crawl_type
    records = []

    def note(frontier):
        state.frontier = len(frontier)
        live.update(Fullscreen(state))

    if mode == "quantum-walk":
        original = crawler._crawl_one
        def wrapped(item, frontier, push, seq):
            before = len(crawler.records)
            original(item, frontier, push, seq)
            if len(crawler.records) > before:
                rec = crawler.records[-1]
                on_page(rec, len(frontier) if frontier is not None else 0)
                live.update(Fullscreen(state))
        crawler._crawl_one = wrapped
        crawler._run_quantum_walk()
        return crawler.records

    if mode == "dfs":
        frontier = deque()
        push = frontier.append
        pop = frontier.pop
    elif mode == "bfs":
        frontier = deque()
        push = frontier.append
        pop = frontier.popleft
    else:
        frontier = []
        push = None
        pop = None

    seq = 0
    for seed in crawler.seeds:
        if mode in ("bfs", "dfs"):
            push(FrontierItem((0, 0), seed["url"], 0, None, seed.get("title") or "", 1.0, seed))
        else:
            heapq.heappush(frontier, FrontierItem((-1.0, 0), seed["url"], 0, None, "", 1.0, seed))
    note(frontier)

    while frontier and crawler.pages < args.max_pages:
        item = pop() if mode in ("bfs", "dfs") else heapq.heappop(frontier)
        if mode not in ("bfs", "dfs") and item.url in crawler.visited:
            continue
        before = len(crawler.records)
        crawler._crawl_one(item, frontier, push if push else (lambda *_: None), seq)
        seq += 1
        if len(crawler.records) > before:
            on_page(crawler.records[-1], len(frontier))
        note(frontier)
    return crawler.records


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    console.print(Panel.fit(
        "[bold cyan]search-quantum-decision-crawler2[/]\n[dim]resolving seeds…[/]",
        border_style="cyan",
    ))
    seeds: list[dict] = []
    if args.exa_query:
        key = args.exa_api_key or os.environ.get("EXA_API_KEY", "")
        if not key:
            console.print("[red]EXA_API_KEY is required for --exa-query[/]")
            raise SystemExit(1)
        domains = [d.strip() for d in args.exa_include_domains.split(",") if d.strip()]
        with console.status("[cyan]calling Exa /search[/]"):
            exa_seeds = fetch_exa_seeds(args.exa_query, args.exa_num_results, key, args.exa_type, domains)
        seeds.extend(exa_seeds)
        console.print(f"[green]exa seeds:[/] {len(exa_seeds)}")
    if args.seeds:
        for url in load_seed_file(args.seeds):
            seeds.append({"url": url, "title": "", "snippet": "", "score": None})
    uniq = []
    seen = set()
    for s in seeds:
        if s["url"] in seen:
            continue
        seen.add(s["url"])
        uniq.append(s)
    seeds = uniq
    if not seeds:
        console.print("[red]No seeds. Pass --exa-query and EXA_API_KEY, or --seeds.[/]")
        raise SystemExit(1)
    if args.seeds_out:
        with open(args.seeds_out, "w", encoding="utf-8") as fh:
            for s in seeds:
                fh.write(s["url"] + "\n")
    if not args.relevance_keywords and args.exa_query:
        args.relevance_keywords = args.exa_query
    quantum = QuantumScorer(shots=args.shots, seed=args.seed)
    scorer = HybridScorer(args, quantum)
    records = run_with_ui(args, seeds, quantum, scorer)
    with open(args.out, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    console.print(
        Panel(
            f"[bold]{len(records)}[/] pages written to [cyan]{args.out}[/]",
            title="done",
            border_style="green",
        )
    )


if __name__ == "__main__":
    main()
