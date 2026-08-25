"""
Spin Echo Web Crawler Control Algorithm
========================================
NMRのスピンエコー（Hahnエコー）シーケンスをWebクローラの制御アルゴリズムに応用。

対応関係 (NMR → Web Crawler):
  90°パルス           → クロール初期化（フロンティア活性化）
  自由進化τ            → クロール実行（品質劣化：T2* + T2）
  180°パルス           → リフォーカス：フロンティア再優先順位付け、再取得
  自由進化τ            → リフォーカス後クロール（品質回復：T2*再フォーカス）
  2τでのエコー         → 品質ピーク（T2損失のみ残存）

  T2* (可逆的):  キャッシュの古さ、レート制限、一時リダイレクト
  T2  (不可逆):  削除ページ、リンク切れ、永久に失われたコンテンツ

必要パッケージ:
  pip install qiskit qiskit-aer beautifulsoup4 requests matplotlib numpy

使用方法:
  python spin_echo_crawler.py              # モックページでシミュレーション
  python spin_echo_crawler.py --live URL    # 実際のURLからクロール
"""

import numpy as np
import argparse
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import matplotlib.pyplot as plt
from bs4 import BeautifulSoup

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, DensityMatrix, Operator, SparsePauliOp, SuperOp
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, phase_damping_error


# ============================================================
# 1. Mock HTML Pages (for offline simulation)
# ============================================================

MOCK_PAGES = {
    'paper_qc': '''<html><head><title>Quantum Computing: A Comprehensive Survey</title>
    <meta name="type" content="research"><meta name="update_freq" content="low">
    <meta name="content_lifetime" content="long"></head>
    <body><h1>Quantum Computing Survey</h1>
    <p>This paper presents a comprehensive survey of quantum computing architectures,
    covering superconducting qubits, trapped ions, and topological approaches.</p>
    <p>We analyze Shor's algorithm and Grover's search algorithm in detail.</p>
    <a href="paper_qiskit">Qiskit Implementation Guide</a>
    <a href="paper_nmr">NMR Quantum Computing</a>
    <a href="blog_quantum">Quantum Programming Blog</a>
    </body></html>''',

    'news_tech': '''<html><head><title>Tech News: Quantum Processor Breakthrough</title>
    <meta name="type" content="news"><meta name="update_freq" content="high">
    <meta name="content_lifetime" content="short"></head>
    <body><h1>Quantum Processor Breakthrough</h1>
    <p>Breaking: IBM announces new 127-qubit quantum processor with improved coherence.</p>
    <p>The processor demonstrates T2 times exceeding 500 microseconds in benchmarks.</p>
    <a href="paper_qc">Related Research</a>
    <a href="blog_quantum">Expert Analysis</a>
    </body></html>''',

    'blog_quantum': '''<html><head><title>Quantum Programming Tips</title>
    <meta name="type" content="blog"><meta name="update_freq" content="medium">
    <meta name="content_lifetime" content="medium"></head>
    <body><h1>Quantum Gate Decomposition Techniques</h1>
    <p>Today we discuss how to decompose arbitrary unitary operations into native gates.</p>
    <p>We cover the Solovay-Kitaev theorem and practical Qiskit implementations.</p>
    <a href="paper_qc">Reference Paper</a>
    <a href="news_tech">Latest News</a>
    <a href="paper_qiskit">Qiskit Docs</a>
    </body></html>''',

    'paper_qiskit': '''<html><head><title>Qiskit Documentation: Quantum Circuits</title>
    <meta name="type" content="docs"><meta name="update_freq" content="low">
    <meta name="content_lifetime" content="long"></head>
    <body><h1>Building Quantum Circuits with Qiskit</h1>
    <p>Learn how to construct quantum circuits using the QuantumCircuit class.</p>
    <p>The rx, ry, rz gates represent rotations around Bloch sphere axes.</p>
    <a href="paper_qc">Theory Background</a>
    <a href="blog_quantum">Tutorials</a>
    </body></html>''',

    'paper_nmr': '''<html><head><title>NMR Quantum Computing and Spin Echo</title>
    <meta name="type" content="research"><meta name="update_freq" content="low">
    <meta name="content_lifetime" content="long"></head>
    <body><h1>Spin Echo in NMR Quantum Computing</h1>
    <p>The Hahn echo sequence refocuses inhomogeneous broadening in NMR systems.</p>
    <p>We discuss spin echo techniques for quantum error correction.</p>
    <a href="paper_qc">Quantum Computing Survey</a>
    <a href="paper_qiskit">Implementation</a>
    </body></html>''',

    'product_gpu': '''<html><head><title>NVIDIA GPU Benchmark Results 2026</title>
    <meta name="type" content="product"><meta name="update_freq" content="high">
    <meta name="content_lifetime" content="short"></head>
    <body><h1>Latest GPU Benchmark Results</h1>
    <p>Benchmark results for CUDA kernel optimization on Maxwell and Kepler architectures.</p>
    <p>Performance comparison of distributed computing clusters.</p>
    <a href="news_tech">Tech News</a>
    <a href="blog_quantum">Related Blog</a>
    </body></html>''',

    'expired_old': '''<html><head><title>410 Gone</title>
    <meta name="type" content="error"><meta name="update_freq" content="none">
    <meta name="content_lifetime" content="expired"></head>
    <body><h1>Content Permanently Removed</h1>
    <p>This page has been permanently deleted and is no longer available.</p>
    </body></html>''',

    'forum_quantum': '''<html><head><title>Quantum Computing Forum</title>
    <meta name="type" content="forum"><meta name="update_freq" content="very_high">
    <meta name="content_lifetime" content="short"></head>
    <body><h1>Discussion: Quantum Algorithm Optimization</h1>
    <p>User discussions about optimizing quantum circuits and reducing gate depth.</p>
    <p>Thread: Best practices for quantum error mitigation in NISQ devices.</p>
    <a href="paper_qc">Reference</a>
    <a href="blog_quantum">Blog Post</a>
    <a href="product_gpu">Hardware</a>
    </body></html>''',
}


# ============================================================
# 2. Page Parsing with BeautifulSoup
# ============================================================

# Detuning map: update frequency → Δω (inhomogeneous dephasing rate)
DETUNING_MAP = {
    'low': 0.3,       # Research/docs: stable
    'medium': 1.0,    # Blog: moderate updates
    'high': 2.5,      # News/product: frequent updates
    'very_high': 4.0, # Forum: constant churn
    'none': 0.0,      # Error page
}

# T2 map: content lifetime → T2 (irreversible decay time)
T2_MAP = {
    'long': 20.0,     # Research: content persists
    'medium': 8.0,    # Blog: moderate lifetime
    'short': 3.0,     # News/product: quickly obsolete
    'expired': 0.5,   # Deleted: already gone
}


@dataclass
class ParsedPage:
    """A web page parsed by BeautifulSoup with quantum parameters."""
    url: str
    title: str
    h1: str
    page_type: str
    update_freq: str
    lifetime: str
    links: list
    text_length: int
    paragraph_count: int
    link_count: int
    quality: float       # Content quality score [0, 1]
    detuning: float      # Δω: inhomogeneous dephasing (update rate)
    T2: float            # T2: irreversible content decay (lifetime)


def parse_page(url: str, html: str) -> ParsedPage:
    """
    Parse HTML with BeautifulSoup and extract crawl-relevant metrics.
    Maps page characteristics to quantum parameters (detuning, T2).
    """
    soup = BeautifulSoup(html, 'html.parser')

    title_tag = soup.find('title')
    title = title_tag.get_text(strip=True) if title_tag else 'Untitled'

    h1_tag = soup.find('h1')
    h1 = h1_tag.get_text(strip=True) if h1_tag else ''

    paragraphs = soup.find_all('p')
    links = [a.get('href') for a in soup.find_all('a') if a.get('href')]
    text = soup.get_text(strip=True)

    meta_type = soup.find('meta', {'name': 'type'})
    page_type = meta_type.get('content') if meta_type else 'unknown'

    meta_freq = soup.find('meta', {'name': 'update_freq'})
    update_freq = meta_freq.get('content') if meta_freq else 'medium'

    meta_life = soup.find('meta', {'name': 'content_lifetime'})
    lifetime = meta_life.get('content') if meta_life else 'medium'

    # Content quality score (normalized 0-1)
    text_len = len(text)
    quality = min(
        (text_len / 1500.0) * 0.5 + (len(paragraphs) / 5.0) * 0.3 + (len(links) / 5.0) * 0.2,
        1.0
    )

    # Quantum parameters from metadata
    detuning = DETUNING_MAP.get(update_freq, 1.0)
    t2 = T2_MAP.get(lifetime, 5.0)

    return ParsedPage(
        url=url, title=title, h1=h1, page_type=page_type,
        update_freq=update_freq, lifetime=lifetime,
        links=links, text_length=text_len,
        paragraph_count=len(paragraphs), link_count=len(links),
        quality=quality, detuning=detuning, T2=t2,
    )


def fetch_live_page(url: str) -> Optional[str]:
    """Fetch a live web page (requires internet)."""
    try:
        import requests
        resp = requests.get(url, timeout=10, headers={'User-Agent': 'SpinEchoCrawler/1.0'})
        resp.raise_for_status()
        return resp.text
    except Exception as e:
        print(f"  Warning: Failed to fetch {url}: {e}")
        return None


# ============================================================
# 3. Qiskit Circuit Construction
# ============================================================

def build_crawler_circuit(delta_omega: float, tau: float, n_echoes: int = 0) -> QuantumCircuit:
    """
    Build the Qiskit quantum circuit for the spin echo crawler control sequence.

    Sequence: 90° → [τ → 180° → τ] × n_echoes → measure
    - n_echoes=0: FID (naive crawl, no refocusing)
    - n_echoes=1: Single Hahn echo
    - n_echoes>1: CPMG multi-echo

    Gates:
      rx(π/2):  90° pulse (crawl initialization)
      rz(Δω·τ): Free evolution (crawl phase, phase accumulation)
      rx(π):    180° pulse (refocus: re-prioritize frontier)
    """
    n_steps = n_echoes + 1 if n_echoes > 0 else 1
    qc = QuantumCircuit(1, name=f'SpinEchoCrawler_n{n_echoes}')

    # 90° pulse: Initialize crawl
    qc.rx(np.pi / 2, 0)

    if n_echoes == 0:
        # FID: single free evolution (naive crawl)
        qc.rz(delta_omega * tau, 0)
    else:
        # Echo sequence: [free evolution → 180° → free evolution] × n_echoes
        for _ in range(n_echoes):
            qc.rz(delta_omega * tau, 0)  # Free evolution (dephasing)
            qc.rx(np.pi, 0)              # 180° refocus pulse
            qc.rz(delta_omega * tau, 0)  # Free evolution (rephasing)

    return qc


def build_cpmg_circuit(delta_omega: float, tau: float, n_echoes: int) -> QuantumCircuit:
    """Build CPMG-style multi-echo crawler circuit."""
    return build_crawler_circuit(delta_omega, tau, n_echoes)


# ============================================================
# 4. Spin Echo Crawler Controller
# ============================================================

class SpinEchoCrawler:
    """
    Web crawler controlled by the spin echo (Hahn echo) sequence.

    The crawler's quality state is modeled as a single qubit:
      |ψ⟩ evolves through the spin echo gate sequence.
      ⟨Y⟩ measures the overall crawl quality.

    Control strategy:
      1. 90° pulse: Start crawl (activate frontier)
      2. Free evolution τ: Crawl pages (quality degrades)
      3. 180° pulse: Refocus (re-prioritize, re-fetch stale pages)
      4. Free evolution τ: Quality recovers (T2* refocused)
      5. Echo at 2τ: Quality peak (only T2 loss remains)
    """

    def __init__(self, pages: dict, seed_urls: list):
        self.pages = pages
        self.frontier = deque(seed_urls)
        self.visited = set()
        self.crawl_log = []

        # Quantum parameters from parsed pages
        self.detunings = np.array([p.detuning for p in pages.values()])
        self.t2_values = np.array([p.T2 for p in pages.values()])
        self.qualities = np.array([p.quality for p in pages.values()])
        self.n_pages = len(pages)

        # Quantum state (Qiskit Statevector)
        self.state = Statevector([1, 0])  # |0⟩: crawler idle
        self.Y_op = SparsePauliOp.from_list([('Y', 1.0)])

    def initialize_90_pulse(self) -> QuantumCircuit:
        """90° pulse: Activate crawler, start crawl from seed URLs."""
        qc = build_crawler_circuit(0, 0, n_echoes=0)  # Just rx(π/2)
        self.state = self.state.evolve(qc)

        # Crawl initial pages, discover links via BeautifulSoup
        initial = list(self.frontier)
        for url in initial:
            self.visited.add(url)
            self.frontier.popleft()
            if url in self.pages:
                for link in self.pages[url].links:
                    if link not in self.visited and link in self.pages:
                        self.frontier.append(link)
        return qc

    def crawl_free_evolution(self, tau: float) -> tuple:
        """
        Free evolution: Crawl for time tau.
        Quality degrades due to inhomogeneous broadening (T2*) and T2 relaxation.

        For each page i:
          - Phase: rz(Δω_i · τ) — different staleness rates
          - T2 decay: exp(-τ / T2_i) — irreversible content loss
        """
        signals = []
        page_details = []

        for i, (url, page) in enumerate(self.pages.items()):
            dw = page.detuning
            t2 = page.T2

            # Build evolution circuit for this page's detuning
            qc_evo = QuantumCircuit(1)
            qc_evo.rz(dw * tau, 0)
            psi_evolved = self.state.evolve(qc_evo)

            # Measure quality: <Y> × T2_decay × page_quality
            y_signal = psi_evolved.expectation_value(self.Y_op).real
            t2_decay = np.exp(-tau / t2)
            signal = y_signal * t2_decay * page.quality

            signals.append(signal)
            page_details.append({
                'url': url, 'type': page.page_type,
                'detuning': dw, 'T2': t2,
                'y_signal': y_signal, 't2_decay': t2_decay,
                'quality': signal,
            })

        # Ensemble average (NMR signal = average over all spins)
        crawl_quality = np.mean(signals)

        # Update quantum state (apply average detuning evolution)
        avg_dw = np.mean(self.detunings)
        qc_avg = QuantumCircuit(1)
        qc_avg.rz(avg_dw * tau, 0)
        self.state = self.state.evolve(qc_avg)

        return crawl_quality, page_details

    def apply_180_refocus(self) -> int:
        """
        180° pulse: Refocus the crawler.
        - Re-prioritize frontier (re-sort by quality)
        - Re-fetch stale high-priority pages
        - Reset rate limiters
        - Inverts phase accumulation (refocuses T2*, not T2)
        """
        qc_180 = QuantumCircuit(1)
        qc_180.rx(np.pi, 0)
        self.state = self.state.evolve(qc_180)

        # Re-prioritize: re-add high-quality pages to frontier
        refetched = 0
        for url, page in self.pages.items():
            if page.page_type != 'error' and page.quality > 0.2:
                if url not in self.frontier:
                    self.frontier.append(url)
                    refetched += 1
        return refetched

    def run_naive_crawl(self, tau_values: np.ndarray) -> np.ndarray:
        """Naive crawl: No refocusing (FID-like monotonic decay)."""
        self.state = Statevector([1, 0])
        self.visited = set()
        self.frontier = deque([u for u in self.pages if u in [
            'paper_qc', 'news_tech', 'blog_quantum'
        ]])
        self.initialize_90_pulse()

        qualities = []
        elapsed = 0
        for tau in tau_values:
            step = tau - elapsed if tau > elapsed else 0.01
            elapsed = tau
            q, _ = self.crawl_free_evolution(step)
            qualities.append(q)
        return np.array(qualities)

    def run_spin_echo_crawl(self, tau_echo: float, dt: float = 0.05) -> tuple:
        """Spin echo crawl: 180° refocus at τ, echo at 2τ."""
        full_time = np.arange(dt, 2 * tau_echo + dt, dt)

        self.state = Statevector([1, 0])
        self.visited = set()
        self.frontier = deque([u for u in self.pages if u in [
            'paper_qc', 'news_tech', 'blog_quantum'
        ]])
        self.initialize_90_pulse()

        qualities = []
        elapsed = 0
        refocused = False

        for t in full_time:
            step = min(dt, t - elapsed + dt) if t > elapsed else dt
            elapsed = t

            if not refocused and elapsed >= tau_echo:
                self.apply_180_refocus()
                refocused = True

            q, _ = self.crawl_free_evolution(step)
            qualities.append(q)

        return np.array(qualities), full_time

    def run_cpmg_crawl(self, tau_echo: float, n_echoes: int, dt: float = 0.05) -> tuple:
        """CPMG multi-echo crawl: Multiple refocusing pulses."""
        total_time = 2 * n_echoes * tau_echo
        full_time = np.arange(dt, total_time + dt, dt)

        self.state = Statevector([1, 0])
        self.visited = set()
        self.frontier = deque([u for u in self.pages if u in [
            'paper_qc', 'news_tech', 'blog_quantum'
        ]])
        self.initialize_90_pulse()

        qualities = []
        elapsed = 0
        echo_count = 0

        for t in full_time:
            step = min(dt, t - elapsed + dt) if t > elapsed else dt
            elapsed = t

            next_refocus = (2 * echo_count + 1) * tau_echo
            if elapsed >= next_refocus and echo_count < n_echoes:
                self.apply_180_refocus()
                echo_count += 1

            q, _ = self.crawl_free_evolution(step)
            qualities.append(q)

        return np.array(qualities), full_time, echo_count


# ============================================================
# 5. Qiskit Aer Noise Model (T2 Relaxation)
# ============================================================

def simulate_t2_noise(qc: QuantumCircuit, T2: float, tau: float) -> float:
    """
    Simulate circuit with Qiskit Aer phase_damping_error for T2 relaxation.
    Returns <Y> expectation value.
    """
    # phase_damping_error(gamma): off-diagonal scaled by sqrt(1-gamma)
    # For T2: sqrt(1-gamma) = exp(-tau/T2) → gamma = 1 - exp(-2*tau/T2)
    gamma = 1 - np.exp(-2 * tau / T2)

    noise_model = NoiseModel()
    error = phase_damping_error(gamma)
    noise_model.add_quantum_error(error, ['rz'], [0])

    # Use DensityMatrix for noisy simulation
    rho0 = DensityMatrix([1, 0])
    rho = rho0.evolve(Operator(qc))

    # Apply phase damping via SuperOp
    pd_super = SuperOp(phase_damping_error(gamma))
    rho = rho.evolve(pd_super)

    Y_op = SparsePauliOp.from_list([('Y', 1.0)])
    return rho.expectation_value(Y_op).real


# ============================================================
# 6. Plotting
# ============================================================

def plot_results(pages, naive_q, echo_q, echo_t, cpmg_q, cpmg_t,
                 tau_echo, n_echoes):
    """Generate comprehensive comparison plots."""

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # (a) Naive vs Spin Echo
    ax = axes[0, 0]
    tau_range = np.linspace(0.05, 8.0, len(naive_q))
    ax.plot(tau_range, np.abs(naive_q), 'b-', linewidth=2.5,
            label='Naive crawl (no refocus)')
    ax.plot(echo_t, np.abs(echo_q), 'r-', linewidth=2.5,
            label='Spin echo crawl (refocus at tau)')
    ax.axvline(x=tau_echo, color='green', linewidth=2, linestyle='--', alpha=0.7,
               label=f'180 refocus (tau={tau_echo})')
    ax.axvline(x=2*tau_echo, color='orange', linewidth=2, linestyle='--', alpha=0.7,
               label=f'Echo peak (2tau={2*tau_echo})')
    ax.set_xlabel('Crawl time')
    ax.set_ylabel('Crawl quality |<Y>|')
    ax.set_title('(a) Naive Crawl vs Spin Echo Crawl')
    ax.legend(fontsize=9)
    ax.set_xlim(0, max(echo_t))
    ax.grid(True, alpha=0.3)

    # (b) CPMG Multi-echo
    ax = axes[0, 1]
    ax.plot(cpmg_t, np.abs(cpmg_q), 'purple', linewidth=2.5,
            label=f'CPMG crawl ({n_echoes} refocus pulses)')
    for i in range(n_echoes):
        ax.axvline(x=(2*i+1)*tau_echo, color='green', linewidth=1.5, linestyle='--', alpha=0.5)
        ax.axvline(x=2*(i+1)*tau_echo, color='orange', linewidth=1, linestyle=':', alpha=0.4)
    ax.set_xlabel('Crawl time')
    ax.set_ylabel('Crawl quality |<Y>|')
    ax.set_title('(b) CPMG Multi-Echo Crawl')
    ax.legend(fontsize=10)
    ax.set_xlim(0, max(cpmg_t))
    ax.grid(True, alpha=0.3)

    # (c) Per-page quality at echo
    ax = axes[1, 0]
    page_names = list(pages.keys())
    naive_pq = [abs(np.cos(p.detuning * 2 * tau_echo)) * np.exp(-2*tau_echo/p.T2) * p.quality
                for p in pages.values()]
    echo_pq = [np.exp(-2*tau_echo/p.T2) * p.quality for p in pages.values()]
    x = np.arange(len(page_names))
    w = 0.35
    ax.bar(x - w/2, naive_pq, w, label='Naive', color='steelblue', alpha=0.8)
    ax.bar(x + w/2, echo_pq, w, label='Spin echo', color='coral', alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{u}\n({p.page_type})" for u, p in pages.items()],
                       fontsize=8, rotation=35, ha='right')
    ax.set_ylabel('Quality at 2tau')
    ax.set_title('(c) Per-Page Quality: Naive vs Echo')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')

    # (d) Recovery ratio vs tau
    ax = axes[1, 1]
    taus = np.linspace(0.5, 6.0, 50)
    naive_ts = [np.mean([abs(np.cos(p.detuning * 2 * t)) * np.exp(-2*t/p.T2) * p.quality
                         for p in pages.values()]) for t in taus]
    echo_ts = [np.mean([np.exp(-2*t/p.T2) * p.quality for p in pages.values()]) for t in taus]
    ax.plot(taus, naive_ts, 'b-', linewidth=2.5, label='Naive crawl quality')
    ax.plot(taus, echo_ts, 'r-', linewidth=2.5, label='Spin echo quality')
    ax.fill_between(taus, naive_ts, echo_ts, alpha=0.15, color='green',
                    label='Recovery gain (T2* refocused)')
    ax.set_xlabel('tau (refocus interval)')
    ax.set_ylabel('Crawl quality at 2tau')
    ax.set_title('(d) Quality Recovery vs Refocus Interval')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.suptitle('Spin Echo Web Crawler Control Algorithm\n'
                 '(NMR Hahn Echo -> Crawler Quality Refocusing)',
                 fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig('spin_echo_crawler_results.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("Plot saved: spin_echo_crawler_results.png")


# ============================================================
# 7. Main Execution
# ============================================================

def main():
    parser = argparse.ArgumentParser(description='Spin Echo Web Crawler')
    parser.add_argument('--live', type=str, default=None,
                        help='Live URL to crawl (default: use mock pages)')
    parser.add_argument('--tau', type=float, default=2.0,
                        help='Refocus interval tau (default: 2.0)')
    parser.add_argument('--echoes', type=int, default=3,
                        help='Number of CPMG echoes (default: 3)')
    args = parser.parse_args()

    print("=" * 70)
    print("  Spin Echo Web Crawler Control Algorithm")
    print("  NMR Hahn Echo -> Crawler Quality Refocusing")
    print("=" * 70)

    # --- Parse pages with BeautifulSoup ---
    if args.live:
        print(f"\nFetching live page: {args.live}")
        html = fetch_live_page(args.live)
        if html:
            pages = {'live_page': parse_page('live_page', html)}
        else:
            print("Falling back to mock pages.")
            pages = {url: parse_page(url, html) for url, html in MOCK_PAGES.items()}
    else:
        print("\nUsing mock HTML pages (offline simulation).")
        pages = {url: parse_page(url, html) for url, html in MOCK_PAGES.items()}

    # Display parsed pages
    print("\n" + "-" * 80)
    print(f"{'URL':<18} {'Type':<10} {'dw':<6} {'T2':<6} {'Quality':<8} {'Links':<6} Title")
    print("-" * 80)
    for url, p in pages.items():
        print(f"{url:<18} {p.page_type:<10} {p.detuning:<6.1f} {p.T2:<6.1f} "
              f"{p.quality:<8.3f} {p.link_count:<6} {p.title[:40]}")

    # --- Display Qiskit circuits ---
    print("\n" + "=" * 70)
    print("Qiskit Circuits")
    print("=" * 70)

    print("\n--- FID Circuit (naive crawl, no refocus) ---")
    print(build_crawler_circuit(1.0, args.tau, n_echoes=0).draw())

    print("\n--- Hahn Echo Circuit (single refocus) ---")
    print(build_crawler_circuit(1.0, args.tau, n_echoes=1).draw())

    print(f"\n--- CPMG Circuit ({args.echoes} refocus pulses) ---")
    print(build_crawler_circuit(1.0, args.tau, n_echoes=args.echoes).draw())

    # --- Run simulations ---
    seed_urls = list(pages.keys())[:3]
    crawler = SpinEchoCrawler(pages, seed_urls)

    sigma = np.std([p.detuning for p in pages.values()])
    T2_avg = np.mean([p.T2 for p in pages.values()])

    print(f"\n{'=' * 70}")
    print(f"Simulation Parameters")
    print(f"{'=' * 70}")
    print(f"  sigma (detuning spread) = {sigma:.2f}")
    print(f"  T2_avg = {T2_avg:.2f}")
    print(f"  T2* ~ 1/sigma = {1/sigma:.2f}")
    print(f"  tau_echo = {args.tau}")
    print(f"  n_echoes (CPMG) = {args.echoes}")

    # Naive crawl
    print("\nRunning naive crawl (FID)...")
    tau_values = np.linspace(0.05, 8.0, 200)
    naive_quality = crawler.run_naive_crawl(tau_values)
    print(f"  Final quality: {naive_quality[-1]:.4f}")

    # Spin echo crawl
    print("Running spin echo crawl (Hahn echo)...")
    echo_quality, echo_time = crawler.run_spin_echo_crawl(args.tau)
    print(f"  Echo peak quality: {np.max(np.abs(echo_quality)):.4f}")

    # CPMG crawl
    print(f"Running CPMG crawl ({args.echoes} echoes)...")
    cpmg_quality, cpmg_time, n_echo = crawler.run_cpmg_crawl(args.tau, args.echoes)
    print(f"  Max quality: {np.max(np.abs(cpmg_quality)):.4f}")

    # --- Results ---
    naive_at_echo = np.mean([
        abs(np.cos(p.detuning * 2 * args.tau)) * np.exp(-2*args.tau/p.T2) * p.quality
        for p in pages.values()
    ])
    echo_at_peak = np.mean([
        np.exp(-2*args.tau/p.T2) * p.quality for p in pages.values()
    ])

    print(f"\n{'=' * 70}")
    print(f"RESULTS (at 2*tau = {2*args.tau})")
    print(f"{'=' * 70}")
    print(f"  Naive crawl quality:    {naive_at_echo:.4f}")
    print(f"  Spin echo quality:      {echo_at_peak:.4f}")
    print(f"  Recovery ratio:         {echo_at_peak/(naive_at_echo+1e-10):.2f}x")
    print(f"  Quality recovered:      {(echo_at_peak - naive_at_echo):.4f}")
    print(f"  -> 180 refocus recovers T2* degradation (reversible)")
    print(f"  -> Only T2 loss remains (irreversible: deleted/stale pages)")
    print(f"{'=' * 70}")

    # --- Plot ---
    plot_results(pages, naive_quality, echo_quality, echo_time,
                 cpmg_quality, cpmg_time, args.tau, n_echo)


if __name__ == '__main__':
    main()
