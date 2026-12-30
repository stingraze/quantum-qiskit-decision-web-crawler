#!/usr/bin/env python3
"""
Divide-and-conquer recon web crawler.
ai& LLM-guided heuristics + Qiskit Grover sector selection + CTQW spatial
search ranking. Outputs: page log JSON, metadata CSV, telemetry JSON.
Checkpoint-saves after every round and on Ctrl+C.

pip install qiskit openai httpx beautifulsoup4 numpy scipy
Set AIAND_API_KEY (or pass --api-key).
"""
import os, json, math, heapq, random, asyncio, itertools, time
import csv, signal, argparse
from collections import defaultdict
from urllib.parse import urljoin, urldefrag, urlparse
from datetime import datetime, timezone

import numpy as np
from scipy.linalg import expm
import httpx
from bs4 import BeautifulSoup
from openai import OpenAI
from qiskit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Statevector

CONFIG = {"llm": None, "model": None, "telemetry": None}

# ================= ai& inference layer =================
async def llm_json(prompt, system="You are a terse web-analysis agent. Reply ONLY with JSON."):
    for _ in range(2):
        try:
            r = CONFIG["llm"].chat.completions.create(
                model=CONFIG["model"], temperature=0,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": prompt}])
            t = r.choices[0].message.content
            if CONFIG["telemetry"]:
                CONFIG["telemetry"].count("llm_calls")
            return json.loads(t[t.find("{"): t.rfind("}") + 1])
        except Exception:
            if CONFIG["telemetry"]:
                CONFIG["telemetry"].count("llm_failures")
            await asyncio.sleep(1)
    return None

async def sector_summary(goal, pages):
    """Compress a recon report into a strategic sector rating (INTEL REPORT)."""
    docs = [{"t": p["title"], "u": p["url"], "m": p["meta"][:160]}
            for p in pages[:12]]
    out = await llm_json(
        f"Crawl goal: {goal}\n"
        f"A scout explored this page cluster:\n{json.dumps(docs, ensure_ascii=False)}\n"
        'Rate the sector: reply {"h": <0.0-1.0 relevance of whole sector to goal>, '
        '"keep": [<top 3 urls to expand further>], "note": "<one line>"}')
    if not out:
        return {"h": 0.5, "keep": [p["url"] for p in pages[:3]], "note": ""}
    out.setdefault("keep", [])
    return out

async def link_scores(goal, title, links):
    if not links:
        return {}
    items = [{"i": i, "u": u, "a": a[:80]} for i, (u, a) in enumerate(links)]
    out = await llm_json(
        f"Crawl goal: {goal}\nFrom page '{title}'.\n{json.dumps(items, ensure_ascii=False)}\n"
        'Reply {"scores": [{"i": int, "s": 0.0-1.0}]}')
    sc = {d["i"]: float(d["s"]) for d in out.get("scores", [])} if out else {}
    return {u: min(1.0, max(0.0, sc.get(i, 0.3)))
            for i, (u, _) in enumerate(links)}

# ================= quantum engine =================
class QuantumEngine:
    """Grover mission selection + CTQW spatial search, exact statevector
    simulation (no hardware speedup claimed — testbed for Aer/real HW)."""

    # ---- Grover amplitude-amplified task selection ----
    @staticmethod
    def _grover_probs(n_qubits, marked):
        N = 2 ** n_qubits
        M = max(1, len(marked))
        iters = max(1, int(round(math.pi / 4 * math.sqrt(N / M) - 0.5))) \
                if M < N else 0
        qc = QuantumCircuit(n_qubits)
        qc.h(range(n_qubits))
        for _ in range(iters):
            for m in marked:
                bits = format(m, f"0{n_qubits}b")[::-1]
                zeros = [q for q, b in enumerate(bits) if b == "0"]
                if zeros:
                    qc.x(zeros)
                if n_qubits == 1:
                    qc.z(0)
                else:
                    qc.h(n_qubits - 1)
                    qc.mcx(list(range(n_qubits - 1)), n_qubits - 1)
                    qc.h(n_qubits - 1)
                if zeros:
                    qc.x(zeros)
            qc.h(range(n_qubits)); qc.x(range(n_qubits))
            if n_qubits == 1:
                qc.z(0)
            else:
                qc.h(n_qubits - 1)
                qc.mcx(list(range(n_qubits - 1)), n_qubits - 1)
                qc.h(n_qubits - 1)
            qc.x(range(n_qubits)); qc.h(range(n_qubits))
        return Statevector(qc).probabilities()

    def grover_sample(self, utilities, m, seed=None):
        """Sample m missions from the amplified distribution — one quantum
        query encodes the whole assignment instead of sequential pops."""
        k = len(utilities)
        if k <= 1:
            return list(range(k))[:m]
        n = max(1, math.ceil(math.log2(k)))
        thr = sorted(utilities)[max(0, k // 2 - 1)]
        marked = [i for i, u in enumerate(utilities) if u >= thr]
        probs = self._grover_probs(n, marked)[:k]
        s = sum(probs)
        w = [p / s for p in probs]
        rnd = random.Random(seed)
        picks, pool = [], list(range(k))
        for _ in range(min(m, k)):
            chosen = rnd.choices(range(len(pool)),
                                 weights=[w[i] for i in pool])[0]
            picks.append(pool.pop(chosen))
        return picks

    # ---- Continuous-time quantum walk spatial search (Childs-Goldstone) ----
    @staticmethod
    def _embed_graph(edges, root, cap):
        nodes, seen = [], {root}
        queue = [edges.get(root, [])[:cap]]
        for level in queue:
            for v in level:
                if v not in seen and len(nodes) < cap:
                    seen.add(v)
                    nodes.append(v)
                    if len(nodes) < cap:
                        queue.append(edges.get(v, [])[:cap])
        if not nodes:
            return None
        n = max(1, math.ceil(math.log2(1 + len(nodes))))
        N = 2 ** n
        index = {u: i for i, u in enumerate([root] + nodes)}
        A = np.zeros((N, N))
        for src, dsts in edges.items():
            if src not in index:
                continue
            for d in dsts:
                if d in index:
                    A[index[src], index[d]] = 1.0
                    A[index[d], index[src]] = 1.0   # undirected walk
        return A, index, n

    def walk_rank(self, edges, root, llm_scores,
                  max_vertices=8, gamma=None, t=None, oracle_weight=2.0):
        """H = -gamma*A - diag(w); evolve root state, measure vertex probs.
        Returns {url: probability}."""
        emb = self._embed_graph(edges, root, max_vertices)
        if emb is None:
            return {}
        A, index, n = emb
        N = A.shape[0]
        w = np.zeros(N)
        for u, i in index.items():
            if u != root:
                w[i] = oracle_weight * (1.0 - llm_scores.get(u, 0.5))
        if gamma is None:
            gamma = 1.0 / max(np.linalg.eigvalsh(A)[-1], 1e-6)
        H = -gamma * A - np.diag(w)
        if t is None:
            t = math.pi / 2 * math.sqrt(N) / max(len(edges.get(root, [])), 1)
        U = expm(-1j * H * t)

        qc = QuantumCircuit(n)
        for q, b in enumerate(format(index[root], f"0{n}b")[::-1]):
            if b == "1":
                qc.x(q)
        qc.append(UnitaryGate(U, label="walk"), range(n))
        probs = Statevector(qc).probabilities()

        inv = {i: u for u, i in index.items()}
        out = {inv[i]: float(probs[i]) for i in sorted(inv)}
        s = sum(out.values())
        return {u: p / s for u, p in out.items()} if s else {}

# ================= telemetry =================
class Telemetry:
    """Structured event log + counters; serialized to JSON on every save."""
    def __init__(self):
        self.t0 = time.monotonic()
        self.events = []
        self.counters = defaultdict(int)

    def now(self):
        return round(time.monotonic() - self.t0, 3)

    def record(self, kind, **fields):
        self.events.append({"t": self.now(),
                            "iso": datetime.now(timezone.utc).isoformat(),
                            "kind": kind, **fields})

    def count(self, key, n=1):
        self.counters[key] += n

    def snapshot(self):
        return {"counters": dict(self.counters), "events": self.events}

# ================= recon scout =================
class Scout:
    """DIVIDE-side worker: bounded mini-crawl of one sector, reports back."""
    def __init__(self, http, goal, sector_id, root, args, telemetry):
        self.http, self.goal, self.sid, self.root = http, goal, sector_id, root
        self.args, self.telemetry = args, telemetry
        self.pages = []
        self.edges = defaultdict(list)
        self.new_candidates = []

    async def _fetch(self, url):
        try:
            r = await self.http.get(url)
            self.telemetry.count("fetches")
            if "text/html" not in r.headers.get("content-type", ""):
                return None
            return BeautifulSoup(r.text, "html.parser")
        except Exception:
            self.telemetry.count("fetch_failures")
            return None

    async def probe(self):
        queue = [(self.root, 0)]
        local_seen = {self.root}
        while queue:
            url, d = queue.pop(0)
            if len(self.pages) >= self.args.scout_fanout:
                break
            soup = await self._fetch(url)
            if soup is None:
                continue
            title = (soup.title.string or "").strip() if soup.title else ""
            text = soup.get_text(" ", strip=True)[:200]
            self.pages.append({"url": url, "title": title,
                               "meta": text, "depth": d})
            await asyncio.sleep(self.args.delay)
            if d >= self.args.scout_depth:
                continue
            links, seen = [], set()
            for a in soup.find_all("a", href=True):
                u = urldefrag(urljoin(url, a["href"]))[0]
                if (u.startswith(("http://", "https://"))
                        and u not in seen and u not in local_seen):
                    seen.add(u)
                    links.append((u, a.get_text(" ", strip=True)))
            links = links[:25]
            for u, _ in links[:self.args.scout_fanout]:
                self.edges[url].append(u)
            if links:
                scores = await link_scores(self.goal, title, links)
                ranked = sorted(links, key=lambda x: -scores[x[0]])[
                    : self.args.scout_fanout - d]
                for u, a in ranked:
                    if u not in local_seen:
                        local_seen.add(u)
                        self.new_candidates.append(
                            {"url": u, "from": url,
                             "h": 1.0 - scores[u], "depth": d + 1})
                        if d + 1 <= self.args.scout_depth:
                            queue.append((u, d + 1))
        return self

    async def report(self):
        """CONQUER-side summarization: LLM compresses local findings."""
        summary = await sector_summary(self.goal, self.pages)
        return {"sector": self.sid, "root": self.root,
                "h": summary["h"], "note": summary["note"],
                "keep": summary["keep"],
                "pages": self.pages, "candidates": self.new_candidates,
                "edges": dict(self.edges)}

# ================= master: divide, dispatch, merge =================
class DivideConquerCrawler:
    def __init__(self, seeds, goal, args):
        self.goal, self.args = goal, args
        self.frontier, self.counter = [], itertools.count()
        self.visited, self.log, self.sector_h = set(), [], {}
        self.qengine = QuantumEngine()
        self.telemetry = Telemetry()
        self.stop_requested = False
        for s in seeds:
            self.push(s, g=0, h=args.seed_h)
        self.http = None
        self.telemetry.record("init", seeds=len(seeds), goal=goal)

    def push(self, url, g, h):
        if url in self.visited:
            return
        heapq.heappush(self.frontier,
                       (g + self.args.weight * h, next(self.counter), url, g, h))

    def divide(self):
        """DIVIDE: host-hashed sectors so scouts spread across the web graph."""
        buckets = [[] for _ in range(self.args.sectors)]
        tmp = []
        while self.frontier and len(tmp) < self.args.scouts * 3:
            item = heapq.heappop(self.frontier)
            if item[2] not in self.visited:
                buckets[hash(urlparse(item[2]).netloc) % self.args.sectors].append(item)
        for b in buckets:
            for item in b:
                heapq.heappush(self.frontier, item)
        return [b[0] for b in buckets if b]

    def select_missions(self, candidates):
        utilities = [1.0 / (1e-3 + c[0]) for c in candidates]
        return [candidates[i] for i in self.qengine.grover_sample(
            utilities, self.args.scouts, seed=self.args.grover_seed)]

    def merge(self, reports):
        """MERGE: fold recon intel into the global frontier (quantum blended)."""
        beta = self.args.qw_mix
        for rep in reports:
            self.sector_h[rep["sector"]] = rep["h"]
            keep = set(rep["keep"])
            llm_scores = {c["url"]: 1.0 - c["h"] for c in rep["candidates"]}

            qw = {}
            if self.args.qw:
                t_qw = time.monotonic()
                qw = self.qengine.walk_rank(rep["edges"], rep["root"], llm_scores,
                                            max_vertices=self.args.qw_vertices)
                self.telemetry.record("quantum_walk", sector=rep["sector"],
                                      vertices=len(qw),
                                      elapsed_s=round(time.monotonic() - t_qw, 3))
                self.telemetry.count("qw_runs")

            for p in rep["pages"]:
                if p["url"] in self.visited:
                    continue
                self.visited.add(p["url"])
                self.log.append({
                    "url": p["url"], "title": p["title"], "meta": p["meta"],
                    "sector": rep["sector"], "depth": p.get("depth", 0),
                    "h_llm": round(1.0 - llm_scores.get(p["url"], 0.5), 4),
                    "qw_prob": round(qw.get(p["url"], 0.0), 6),
                    "keep": p["url"] in keep,
                    "discovered_at": datetime.now(timezone.utc).isoformat(),
                })

            for c in rep["candidates"]:
                h_qw = 1.0 - qw.get(c["url"], 0.0)
                h = (1 - beta) * c["h"] + beta * h_qw if qw else c["h"]
                if c["url"] in keep:
                    h *= self.args.keep_discount
                self.push(c["url"], g=c["depth"], h=h)

            self.telemetry.record("merge", sector=rep["sector"],
                                  sector_h=rep["h"],
                                  pages_new=len(rep["pages"]),
                                  candidates=len(rep["candidates"]),
                                  frontier_after=len(self.frontier),
                                  note=rep["note"])

    def save_csv(self, path):
        if not self.log:
            return
        fields = ["url", "title", "meta", "sector", "depth",
                  "h_llm", "qw_prob", "keep", "discovered_at"]
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(self.log)

    def save_outputs(self):
        """Checkpoint: all three artifacts from current state."""
        json.dump(self.log, open(self.args.out, "w"), ensure_ascii=False, indent=2)
        self.save_csv(self.args.csv_out)
        tel = self.telemetry.snapshot()
        tel["summary"] = {"pages_visited": len(self.log),
                          "frontier_size": len(self.frontier),
                          "sector_h": {str(k): v for k, v in self.sector_h.items()},
                          "elapsed_s": self.telemetry.now()}
        json.dump(tel, open(self.args.telemetry_out, "w"),
                  ensure_ascii=False, indent=2)

    async def run(self):
        async with httpx.AsyncClient(
                timeout=self.args.timeout, follow_redirects=True,
                headers={"User-Agent": self.args.user_agent}) as http:
            self.http = http
            while (self.frontier
                   and len(self.log) < self.args.max_pages
                   and not self.stop_requested):
                candidates = self.divide()
                if not candidates:
                    break
                missions = self.select_missions(candidates)
                self.telemetry.record("dispatch", missions=[m[2] for m in missions])
                self.telemetry.count("rounds")
                self.telemetry.count("grover_queries")
                print(f"== dispatching {len(missions)} scouts: "
                      f"{[m[2][:50] for m in missions]}")
                scouts = [Scout(http, self.goal, sid, m[2],
                                self.args, self.telemetry)
                          for sid, m in enumerate(missions)]
                reports = await asyncio.gather(
                    *[s.report() for s in
                      await asyncio.gather(*[s.probe() for s in scouts])])
                self.merge(reports)
                self.save_outputs()   # checkpoint every round
                print(f"   merged: {len(self.log)} pages visited, "
                      f"frontier={len(self.frontier)}")
            self.telemetry.record(
                "stopped",
                reason="interrupt" if self.stop_requested else "budget_exhausted")
            return self.log

# ================= CLI =================
def load_seeds(path):
    """One URL per line; blanks and # comments skipped; bare domains get https://."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found — create it with one URL per line.")
    seeds = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if not line.startswith(("http://", "https://")):
                line = "https://" + line
            seeds.append(urldefrag(line)[0])
    if not seeds:
        raise ValueError(f"{path} contains no usable URLs.")
    return seeds

def parse_args():
    p = argparse.ArgumentParser(
        description="Divide-and-conquer recon web crawler: ai& LLM heuristics, "
                    "Qiskit Grover sector selection, CTQW spatial-search ranking.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    io = p.add_argument_group("I/O")
    io.add_argument("--seeds", default="seeds.txt",
                    help="seed file, one URL per line")
    io.add_argument("--goal", required=True,
                    help="crawl goal passed to the LLM heuristic")
    io.add_argument("--out", default="dc_crawl_results.json",
                    help="page log JSON output path")
    io.add_argument("--csv-out", default="dc_crawl_pages.csv", dest="csv_out",
                    help="per-page metadata CSV output path")
    io.add_argument("--telemetry-out", default="dc_telemetry.json",
                    dest="telemetry_out",
                    help="event/counter telemetry JSON output path")

    crawl = p.add_argument_group("crawl strategy")
    crawl.add_argument("--max-pages", type=int, default=60,
                       help="total page budget")
    crawl.add_argument("--sectors", type=int, default=4,
                       help="frontier partitions in the divide step")
    crawl.add_argument("--scouts", type=int, default=4,
                       help="concurrent scouts per round")
    crawl.add_argument("--scout-depth", type=int, default=2,
                       help="link depth each scout probes")
    crawl.add_argument("--scout-fanout", type=int, default=8,
                       help="max pages each scout visits")

    score = p.add_argument_group("scoring")
    score.add_argument("--weight", type=float, default=1.5,
                       help="A* weight w in f = g + w*h (higher = greedier)")
    score.add_argument("--seed-h", type=float, default=0.4,
                       help="initial heuristic h on seed URLs")
    score.add_argument("--keep-discount", type=float, default=0.7,
                       help="h multiplier for LLM 'keep' shortlisted URLs")
    score.add_argument("--grover-seed", type=int, default=None,
                       help="RNG seed for Grover sampling (reproducibility)")

    qwg = p.add_argument_group("quantum walk recon")
    qwg.add_argument("--qw", action="store_true",
                     help="enable CTQW spatial-search ranking on scout subgraphs")
    qwg.add_argument("--qw-mix", type=float, default=0.35, dest="qw_mix",
                     help="blend weight beta in h = (1-beta)*h_llm + beta*h_qw")
    qwg.add_argument("--qw-vertices", type=int, default=8, dest="qw_vertices",
                     help="max subgraph vertices per walk "
                          "(qubits = ceil(log2 vertices))")

    polite = p.add_argument_group("politeness & network")
    polite.add_argument("--delay", type=float, default=0.3,
                        help="seconds between fetches within a scout")
    polite.add_argument("--timeout", type=float, default=15.0,
                        help="per-request HTTP timeout (seconds)")
    polite.add_argument("--user-agent", default="DCReconCrawler/0.1 (research)")

    api = p.add_argument_group("ai& API")
    api.add_argument("--model", default="google/gemma-4-31b-it",
                     help="model in the ai& catalog")
    api.add_argument("--api-base", default="https://api.aiand.com/v1",
                     help="ai& API base URL")
    api.add_argument("--api-key", default=os.environ.get("AIAND_API_KEY"),
                     help="ai& API key (defaults to $AIAND_API_KEY)")
    return p.parse_args()

def main():
    args = parse_args()
    if not args.api_key:
        raise SystemExit("no API key: pass --api-key or set $AIAND_API_KEY")
    CONFIG["llm"] = OpenAI(base_url=args.api_base, api_key=args.api_key)
    CONFIG["model"] = args.model

    seeds = load_seeds(args.seeds)
    print(f"loaded {len(seeds)} seed(s) from {args.seeds}")
    crawler = DivideConquerCrawler(seeds, args.goal, args)
    CONFIG["telemetry"] = crawler.telemetry

    # Two-stage Ctrl+C: first = finish round and save; second = save & exit now.
    def sigint_handler(sig, frame):
        if crawler.stop_requested:
            print("\n[sigint] second interrupt — saving and exiting now.")
            crawler.telemetry.record("sigint", stage="hard")
            crawler.save_outputs()
            raise SystemExit(130)
        crawler.stop_requested = True
        crawler.telemetry.record("sigint", stage="graceful")
        print("\n[sigint] finishing current round, then saving. "
              "Ctrl+C again to force.")
    signal.signal(signal.SIGINT, sigint_handler)

    try:
        asyncio.run(crawler.run())
    except KeyboardInterrupt:
        crawler.telemetry.record("stopped", reason="keyboard_interrupt")
    finally:
        crawler.save_outputs()
        print(f"saved {len(crawler.log)} pages")
        print(f"  pages JSON : {args.out}")
        print(f"  pages CSV  : {args.csv_out}")
        print(f"  telemetry  : {args.telemetry_out}")

if __name__ == "__main__":
    main()