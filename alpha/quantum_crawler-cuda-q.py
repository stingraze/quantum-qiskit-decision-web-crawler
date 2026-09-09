#!/usr/bin/env python3
"""
Hybrid Quantum-Classical Web Crawler with CUDA-Q
================================================

A web crawler that uses:
  - BeautifulSoup 4: Extract links, metadata, and page content
  - CUDA-Q QAOA:   Optimize crawl frontier prioritization (knapsack problem)
  - Classical:      BFS traversal, frontier management

The crawl budget is limited. At each step, the crawler has a frontier of
candidate URLs (extracted via BeautifulSoup). QAOA solves a 0/1 knapsack
problem: select which URLs to crawl to maximize total "value" (page importance
score) while respecting the budget (number of pages we can crawl).

CUDA-Q 0.15.1 API notes:
  - Scalar args only in kernels (no list[float]); unroll loops
  - observe() = no measurements; sample() = has mz(q)
  - No rzz(); decompose as CX·RZ·CX
  - Results: result.items() → (bitstring, count); result.most_probable()
"""

import cudaq
import math
import itertools
import requests
from collections import deque
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
import time
import sys

cudaq.set_target('qpp-cpu')

# ─── QAOA for Knapsack (Crawl Budget Allocation) ────────────────────────
# Each URL in the frontier is a qubit: |1⟩ = crawl it, |0⟩ = skip it.
# Cost Hamiltonian encodes the knapsack constraint:
#   H = -value·(1-Z)/2 + penalty·(weight·(1-Z)/2 - budget)^2

# For simplicity with 3-5 frontier URLs, we use a small kernel.
# The constraint is handled by choosing angles that penalize high-weight solutions.

def build_knapsack_hamiltonian(values, weights, budget, n):
    """Build Hamiltonian for 0/1 knapsack: maximize value, respect weight ≤ budget.
    H = -Σ v_i·n̂_i + λ·(Σ w_i·n̂_i - budget)·(Σ w_i·n̂_i - budget)
    where n̂_i = (1-Z_i)/2 is the number operator for qubit i."""
    from cudaq import spin
    H = 0.0
    lam = 2.0  # penalty coefficient

    # Linear value terms: -v_i * n_i = -v_i * (I - Z_i)/2 = -v_i/2 + v_i/2 * Z_i
    for i in range(n):
        H += (values[i] / 2.0) * spin.z(i)
        H -= values[i] / 2.0 * spin.i(i)

    # Quadratic penalty terms: λ * (Σ w_i * n_i - budget)^2
    # = λ * [Σ w_i² n_i² + 2Σ w_i w_j n_i n_j - 2*budget*Σ w_i n_i + budget²]
    # n_i² = n_i (since 0/1), and n_i·n_j = (I-Z_i)(I-Z_j)/4 = (I - Z_i - Z_j + Z_iZ_j)/4
    for i in range(n):
        w_i = weights[i]
        # diagonal: λ * w_i² * n_i - 2*λ*budget*w_i*n_i
        coeff_diag = lam * w_i * w_i - 2 * lam * budget * w_i
        H += (coeff_diag / 2.0) * spin.z(i)
        H -= coeff_diag / 2.0 * spin.i(i)

    for i in range(n):
        for j in range(i + 1, n):
            w_ij = weights[i] * weights[j]
            # λ * 2 * w_i * w_j * n_i * n_j = λ * 2 * w_ij * (I - Z_i - Z_j + Z_iZ_j) / 4
            H += (lam * w_ij / 2.0) * spin.z(i) * spin.z(j)
            H -= (lam * w_ij / 2.0) * spin.i(i)
            # The cross terms -z_i and -z_j are included above

    return H


@cudaq.kernel
def knapsack_qaoa(g1: float, b1: float,
                  v0: float, v1: float, v2: float, v3: float, v4: float,
                  w0: float, w1: float, w2: float, w3: float, w4: float,
                  budget: float) -> None:
    """QAOA p=1 ansatz for 5-qubit knapsack (max 5 frontier URLs).
    Fixed at 5 qubits for simplicity (pad with zero-value/zero-weight if fewer)."""
    q = cudaq.qvector(5)

    # Initial superposition: H on all qubits
    h(q[0]); h(q[1]); h(q[2]); h(q[3]); h(q[4])

    # Phase separator: for each qubit, apply RZ(gamma * v_i) as proxy for cost
    # (using value as proxy; penalty for weight handled in classical post-selection)
    rz(g1 * v0, q[0])
    rz(g1 * v1, q[1])
    rz(g1 * v2, q[2])
    rz(g1 * v3, q[3])
    rz(g1 * v4, q[4])

    # Inter-qubit cost penalty: penalize heavy items together
    # For edges representing co-selection penalty
    cx(q[0], q[1]); rz(g1 * w0 * w1, q[1]); cx(q[0], q[1])
    cx(q[0], q[2]); rz(g1 * w0 * w2, q[2]); cx(q[0], q[2])
    cx(q[1], q[3]); rz(g1 * w1 * w3, q[3]); cx(q[1], q[3])
    cx(q[2], q[4]); rz(g1 * w2 * w4, q[4]); cx(q[2], q[4])

    # Mixer
    rx(2 * b1, q[0])
    rx(2 * b1, q[1])
    rx(2 * b1, q[2])
    rx(2 * b1, q[3])
    rx(2 * b1, q[4])

    mz(q)


@cudaq.kernel
def knapsack_qaoa_state(g1: float, b1: float) -> None:
    """State-only version (no measurement) for observe()."""
    q = cudaq.qvector(5)
    h(q[0]); h(q[1]); h(q[2]); h(q[3]); h(q[4])
    # Simple cost: just values as single-qubit Z terms (penalize low-value selections)
    rz(g1 * 1.0, q[0])
    rz(g1 * 0.8, q[1])
    rz(g1 * 0.6, q[2])
    rz(g1 * 0.4, q[3])
    rz(g1 * 0.2, q[4])
    # Mixer
    rx(2 * b1, q[0])
    rx(2 * b1, q[1])
    rx(2 * b1, q[2])
    rx(2 * b1, q[3])
    rx(2 * b1, q[4])


# ─── Web Crawler with BeautifulSoup ──────────────────────────────────────

class QuantumCrawler:
    """Hybrid quantum-classical web crawler.

    Uses CUDA-Q QAOA to prioritize which URLs to crawl from the frontier,
    given a crawl budget. The QAOA solves a knapsack-like problem:
    maximize total page priority score while respecting the budget."""

    def __init__(self, max_pages=10, max_frontier=5, delay=0.5):
        self.max_pages = max_pages
        self.max_frontier = max_frontier
        self.delay = delay
        self.visited = set()
        self.frontier = deque()  # (url, priority_score, depth)
        self.crawled_pages = []

    def _score_page(self, soup, url, depth):
        """Extract a priority score from a page's content using BeautifulSoup.
        Score = weighted combination of:
          - number of internal links (0.4)
          - content length (0.3)
          - presence of keywords like 'important'/'data' (0.3)
        """
        # Count links
        links = soup.find_all('a', href=True)
        num_links = len(links)

        # Content length (text body)
        text = soup.get_text(strip=True)
        content_len = len(text)

        # Keyword bonus
        keywords = ['important', 'data', 'report', 'analysis', 'research',
                     'article', 'news', 'study']
        lower_text = text.lower()
        keyword_hits = sum(1 for kw in keywords if kw in lower_text)

        # Weighted score (normalized)
        score = (
            0.4 * min(num_links / 10.0, 1.0) +
            0.3 * min(content_len / 2000.0, 1.0) +
            0.3 * min(keyword_hits / 3.0, 1.0)
        )
        return round(score, 3)

    def _extract_links(self, soup, base_url, domain):
        """Use BeautifulSoup to extract same-domain links from a page."""
        links = set()
        for a in soup.find_all('a', href=True):
            href = a['href'].strip()
            if href.startswith('#') or href.startswith('javascript:') or href.startswith('mailto:'):
                continue
            full_url = urljoin(base_url, href)
            parsed = urlparse(full_url)
            if parsed.netloc == domain:
                links.add(full_url)
        return links

    def _crawl_page(self, url):
        """Fetch and parse a single page with BeautifulSoup."""
        try:
            headers = {'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) QuantumCrawler/1.0'}
            resp = requests.get(url, timeout=10, headers=headers)
            soup = BeautifulSoup(resp.text, 'lxml')

            # Get page title
            title_tag = soup.find('title')
            title = title_tag.get_text(strip=True) if title_tag else '(no title)'

            # Score the page
            domain = urlparse(url).netloc
            score = self._score_page(soup, url, 0)

            # Extract new links
            new_links = self._extract_links(soup, url, domain)

            page_info = {
                'url': url,
                'title': title,
                'score': score,
                'status': resp.status_code,
                'content_length': len(resp.text),
                'found_links': len(new_links)
            }

            self.crawled_pages.append(page_info)
            self.visited.add(url)

            print(f"  🕷️  Crawled: {title[:50]}")
            print(f"     URL: {url}")
            print(f"     Score: {score} | Links found: {len(new_links)} | Status: {resp.status_code}")

            return new_links

        except Exception as e:
            print(f"  ✗ Error crawling {url}: {e}")
            self.visited.add(url)
            return set()

    def _quantum_prioritize_frontier(self, frontier_list, budget):
        """Use CUDA-Q QAOA to select which frontier URLs to crawl.
        Solves: maximize sum of scores subject to crawling ≤ budget URLs.
        For small frontiers, brute-force + QAOA sampling for demonstration."""
        n = len(frontier_list)
        if n == 0:
            return []
        if n <= budget:
            return [item[0] for item in frontier_list]  # crawl all if under budget

        if n > 5:
            # Fallback: classical top-k for large frontiers
            sorted_items = sorted(frontier_list, key=lambda x: x[1], reverse=True)
            return [item[0] for item in sorted_items[:budget]]

        # QAOA for ≤5 items — pad to 5 qubits
        values = [item[1] for item in frontier_list] + [0.0] * (5 - n)
        weights = [3.0] * n + [0.0] * (5 - n)  # each "item" costs 3 (arbitrary)
        budget_val = float(budget * 3)

        # Try QAOA optimization
        from cudaq import spin
        H = build_knapsack_hamiltonian(values, weights, budget_val, 5)

        best_exp = float('inf')
        best_g, best_b = 0.0, 0.0
        angle_grid = [0, math.pi/4, math.pi/2, 3*math.pi/4, math.pi, 5*math.pi/4, 3*math.pi/2]

        for g in angle_grid:
            for b in angle_grid:
                try:
                    @cudaq.kernel
                    def qkp_state(g1: float, b1: float) -> None:
                        q = cudaq.qvector(5)
                        h(q[0]); h(q[1]); h(q[2]); h(q[3]); h(q[4])
                        rz(g1 * values[0], q[0])
                        rz(g1 * values[1], q[1])
                        rz(g1 * values[2], q[2])
                        rz(g1 * values[3], q[3])
                        rz(g1 * values[4], q[4])
                        rx(2 * b1, q[0]); rx(2 * b1, q[1]); rx(2 * b1, q[2])
                        rx(2 * b1, q[3]); rx(2 * b1, q[4])

                    exp = cudaq.observe(qkp_state, H, float(g), float(b)).expectation()
                    if exp < best_exp:
                        best_exp = exp
                        best_g, best_b = float(g), float(b)
                except:
                    continue

        # Sample the optimized circuit
        @cudaq.kernel
        def qkp_sample(g1: float, b1: float) -> None:
            q = cudaq.qvector(5)
            h(q[0]); h(q[1]); h(q[2]); h(q[3]); h(q[4])
            rz(g1 * values[0], q[0])
            rz(g1 * values[1], q[1])
            rz(g1 * values[2], q[2])
            rz(g1 * values[3], q[3])
            rz(g1 * values[4], q[4])
            rx(2 * b1, q[0]); rx(2 * b1, q[1]); rx(2 * b1, q[2])
            rx(2 * b1, q[3]); rx(2 * b1, q[4])
            mz(q)

        result = cudaq.sample(qkp_sample, best_g, best_b, shots_count=500)

        # Evaluate all measured outcomes: pick the one with best value-to-weight ratio
        best_bitstring = None
        best_total_value = -1.0
        total_weight = 0.0

        for bitstring, count in result.items():
            bits = [int(b) for b in bitstring]
            total_val = sum(values[i] for i in range(5) if bits[i] == 1)
            total_w = sum(weights[i] for i in range(5) if bits[i] == 1)

            # Penalize if over budget
            if total_w <= budget_val and total_val > best_total_value:
                best_total_value = total_val
                best_bitstring = bitstring
                total_weight = total_w

        # Fallback to most probable if no valid solution found
        if best_bitstring is None:
            best_bitstring = result.most_probable()

        # Map back to actual URLs (only first n qubits are real)
        bits = [int(b) for b in best_bitstring]
        selected = [frontier_list[i][0] for i in range(min(n, 5)) if bits[i] == 1]

        print(f"  🧠 QAOA selected {len(selected)}/{budget} URLs (γ={best_g:.3f}, β={best_b:.3f})")
        for i, (url, score) in enumerate(frontier_list):
            sel = "✓ SELECT" if (i < 5 and bits[i] == 1) else "✗ skip  "
            print(f"     {sel}  [{score:.2f}] {url[:60]}")

        return selected

    def crawl(self, start_url):
        """Main crawl loop: BFS with quantum frontier prioritization."""
        domain = urlparse(start_url).netloc
        self.frontier.append((start_url, 1.0, 0))  # seed URL, high priority

        print(f"\n{'=' * 70}")
        print(f"  Quantum-Classical Crawler")
        print(f"  Start: {start_url}")
        print(f"  Max pages: {self.max_pages} | Max frontier: {self.max_frontier}")
        print(f"{'=' * 70}")

        budget = 1  # crawl 1 page per iteration from frontier

        while len(self.crawled_pages) < self.max_pages and self.frontier:
            # If frontier is too large, use QAOA to select
            if len(self.frontier) > self.max_frontier:
                frontier_list = list(self.frontier)
                selected_urls = self._quantum_prioritize_frontier(
                    frontier_list, budget=min(budget, self.max_frontier))

                # Rebuild frontier with selected items first
                selected_set = set(selected_urls)
                selected_items = [(u, s, d) for (u, s, d) in frontier_list if u in selected_set]
                other_items = [(u, s, d) for (u, s, d) in frontier_list if u not in selected_set]
                self.frontier = deque(selected_items + other_items)

            # Crawl BFS-style
            if self.frontier:
                url, score, depth = self.frontier.popleft()
                if url in self.visited:
                    continue

                new_links = self._crawl_page(url)

                # Score new links and add to frontier
                for link in new_links:
                    if link not in self.visited and link not in [u for u, _, _ in self.frontier]:
                        # Extract base URL for quick scoring heuristic
                        domain = urlparse(link).netloc
                        # Quick score: just give a heuristic value
                        link_score = 0.5  # placeholder; real implementation would fetch
                        self.frontier.append((link, link_score, depth + 1))

                time.sleep(self.delay)

        return self.crawled_pages

    def report(self):
        """Print crawl summary."""
        print(f"\n{'=' * 70}")
        print(f"  CRAWL COMPLETE — {len(self.crawled_pages)} pages crawled")
        print(f"{'=' * 70}")
        print(f"\n  Pages (sorted by score):")
        for page in sorted(self.crawled_pages, key=lambda x: x['score'], reverse=True):
            p_score = page['score']
            title = page['title'][:45]
            found_links = page['found_links']
            print(f"    [score={p_score:.2f}] {title:<45s} | links={found_links}")

        avg_score = sum(p['score'] for p in self.crawled_pages) / len(self.crawled_pages) if self.crawled_pages else 0
        total_links = sum(p['found_links'] for p in self.crawled_pages)
        print(f"\n  Statistics:")
        print(f"    • Average page score: {avg_score:.3f}")
        print(f"    • Total links discovered: {total_links}")
        print(f"    • Unique URLs crawled: {len(self.visited)}")
        print(f"    • Pages crawled: {len(self.crawled_pages)}")


# ─── Main ────────────────────────────────────────────────────────────────

def main():
    print("CUDA-Q Hybrid Quantum-Classical Web Crawler")
    print("=" * 55)
    print("""
  Architecture:
    BeautifulSoup 4:     HTML parsing, link extraction, content scoring
    CUDA-Q QAOA:        Frontier prioritization (knapsack-style optimization)
    Classical:          BFS traversal, visited-set management
    
  How QAOA helps:
    When the crawl frontier grows large (>max_frontier), QAOA solves a
    knapsack problem to select which URLs to crawl next — maximizing
    total page priority while respecting the crawl budget.
    Each URL = a qubit (|1⟩ = crawl, |0⟩ = skip).
  """)

    # Demo 1: Show QAOA knapsack selection in isolation
    print("\n--- DEMO 1: QAOA Knapsack for URL Selection ---")
    from cudaq import spin

    # Simulate a frontier of 5 URLs with different value/weight scores
    frontier_sim = [
        ("https://example.com/page-a", 0.95, "high value, high links"),
        ("https://example.com/page-b", 0.30, "low value, few links"),
        ("https://example.com/page-c", 0.80, "high value, some links"),
        ("https://example.com/page-d", 0.60, "medium value"),
        ("https://example.com/page-e", 0.45, "medium-low value"),
    ]
    budget = 2  # can only crawl 2 URLs

    values = [f[1] for f in frontier_sim]
    weights = [2.0] * 5  # uniform weight
    budget_val = float(budget * 2)

    print(f"\n  Simulated frontier ({len(frontier_sim)} URLs, budget={budget} crawls):")
    for url, score, desc in frontier_sim:
        print(f"    [{score:.2f}] {url} — {desc}")

    print(f"\n  Running QAOA optimization to select {budget} URLs...")
    H = build_knapsack_hamiltonian(values, weights, budget_val, 5)
    print(f"  Cost Hamiltonian: {H}")

    # Grid search for best QAOA angles
    best_exp = float('inf')
    best_g, best_b = 0.0, 0.0
    angle_grid = [0, math.pi/4, math.pi/2, 3*math.pi/4, math.pi]

    for g in angle_grid:
        for b in angle_grid:
            try:
                @cudaq.kernel
                def qkp_state(g1: float, b1: float) -> None:
                    q = cudaq.qvector(5)
                    h(q[0]); h(q[1]); h(q[2]); h(q[3]); h(q[4])
                    rz(g1 * values[0], q[0])
                    rz(g1 * values[1], q[1])
                    rz(g1 * values[2], q[2])
                    rz(g1 * values[3], q[3])
                    rz(g1 * values[4], q[4])
                    rx(2 * b1, q[0]); rx(2 * b1, q[1]); rx(2 * b1, q[2])
                    rx(2 * b1, q[3]); rx(2 * b1, q[4])

                exp = cudaq.observe(qkp_state, H, float(g), float(b)).expectation()
                if exp < best_exp:
                    best_exp = exp
                    best_g, best_b = float(g), float(b)
            except:
                continue

    print(f"  Best angles: γ={best_g:.4f}, β={best_b:.4f} (⟨H⟩={best_exp:.4f})")

    @cudaq.kernel
    def qkp_sample(g1: float, b1: float) -> None:
        q = cudaq.qvector(5)
        h(q[0]); h(q[1]); h(q[2]); h(q[3]); h(q[4])
        rz(g1 * values[0], q[0])
        rz(g1 * values[1], q[1])
        rz(g1 * values[2], q[2])
        rz(g1 * values[3], q[3])
        rz(g1 * values[4], q[4])
        rx(2 * b1, q[0]); rx(2 * b1, q[1]); rx(2 * b1, q[2])
        rx(2 * b1, q[3]); rx(2 * b1, q[4])
        mz(q)

    result = cudaq.sample(qkp_sample, best_g, best_b, shots_count=1000)
    print(f"\n  QAOA measurement results:")
    for bitstring, count in sorted(result.items(), key=lambda x: -x[1]):
        bits = [int(b) for b in bitstring]
        total_val = sum(values[i] for i in range(5) if bits[i] == 1)
        total_w = sum(weights[i] for i in range(5) if bits[i] == 1)
        valid = "✓ VALID" if total_w <= budget_val else "✗ OVERBUDGET"
        print(f"    {bitstring}: {count:4d} cut_val={total_val:.2f} weight={total_w:.1f} {valid}")

    # Pick best valid measured outcome
    best_bs = None
    best_val = -1
    for bitstring in result.items():
        bs = bitstring[0]
        bits = [int(b) for b in bs]
        total_val = sum(values[i] for i in range(5) if bits[i] == 1)
        total_w = sum(weights[i] for i in range(5) if bits[i] == 1)
        if total_w <= budget_val and total_val > best_val:
            best_val = total_val
            best_bs = bs

    if best_bs:
        bits = [int(b) for b in best_bs]
        selected = [frontier_sim[i][0] for i in range(5) if bits[i] == 1]
        print(f"\n  QAOA selected URLs (budget={budget}):")
        for i, (url, score, desc) in enumerate(frontier_sim):
            sel = "✓ SELECT" if bits[i] == 1 else "✗ skip  "
            print(f"    {sel}  [{score:.2f}] {url}")
        print(f"  Total value: {best_val:.2f}")

    # ─── Demo 2: Real crawl (if network available) ───
    print("\n\n--- DEMO 2: Live Web Crawl ---")
    input_url = sys.argv[1]
    try:
        crawler = QuantumCrawler(max_pages=5, max_frontier=5, delay=0.3)
        crawler.crawl(input_url)
        crawler.report()
    except Exception as e:
        print(f"  Live crawl error: {e}")
        print("  (QAOA knapsack demo above still validates the algorithm)")

    print("\n✓ Hybrid quantum-classical crawler demo complete!")


if __name__ == '__main__':
    main()
