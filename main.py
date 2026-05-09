import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from pyqubo import Array, Constraint
from sklearn.covariance import LedoitWolf
import neal

# config

DATA_PATH   = Path("SP500_data.csv")
RANDOM_SEED = 42
TARGET_K    = 10       # stocks per portfolio
N_RANDOM    = 1_000
SA_ITERS    = 5_000
QUBO_READS  = 500
OUTPUT_FIG  = Path("optimization_comparison.png")

# risk-appetite profiles: (label, alpha=return weight, beta=risk weight)
# ordered low-risk to high-risk so the frontier draws left-to-right correctly
RISK_PROFILES = [
    ("Risk-Averse",  0.1, 1.0),
    ("Conservative", 0.5, 1.0),
    ("Balanced",     1.0, 1.0),
    ("Growth",       1.0, 0.5),
    ("Aggressive",   1.0, 0.1),
]

# data

def load_weekly_returns(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """
    load prices, compute weekly log-returns, and return (mu, sigma)

    covariance is regularised with the ledoit-wolf shrinkage estimator,
    a standard ml technique that reduces noise in short return histories
    """
    if not path.exists():
        print(f"[ERROR] Data file not found: {path}")
        sys.exit(1)

    prices = np.genfromtxt(path, delimiter=",", skip_header=1)[:, 1:]
    T, N   = prices.shape
    W      = T // 5

    returns = np.array([
        np.log(prices[w*5 + 4] / prices[w*5])
        for w in range(W)
    ])  # shape (w, n)

    mu    = returns.mean(axis=0)
    sigma = LedoitWolf().fit(returns).covariance_  # ml-regularised covariance

    print(f"Data loaded  : {W} weeks × {N} companies")
    print(f"Covariance   : Ledoit-Wolf shrinkage applied (sklearn)")
    return mu, sigma


# portfolio evaluation

def evaluate(indices: list[int], mu: np.ndarray, sigma: np.ndarray
             ) -> tuple[float, float, float]:
    """return (expected_return, variance, sharpe_ratio) for a stock index list"""
    if not indices:
        return 0.0, 0.0, 0.0
    ret = sum(mu[i]       for i in indices)
    var = sum(sigma[i, j] for i in indices for j in indices)
    sr  = ret / np.sqrt(var) if var > 0 else 0.0
    return ret, var, sr


# baseline: random portfolios

def random_portfolios(mu, sigma, k, n, rng):
    N = len(mu)
    results = []
    for _ in range(n):
        idx = list(rng.choice(N, k, replace=False))
        results.append(evaluate(idx, mu, sigma))
    return results   # list of (ret, var, sharpe)


# solver 1: classical simulated annealing

def classical_sa(mu, sigma, k, rng, n_iters=SA_ITERS, T0=1.0, cool=0.99):
    """
    swap-move sa: at each step remove one held stock, add one not held
    objective: minimise variance minus expected_return (markowitz)
    """
    N       = len(mu)
    current = list(rng.choice(N, k, replace=False))

    def energy(p):
        r, v, _ = evaluate(p, mu, sigma)
        return v - r

    e_cur        = energy(current)
    best, e_best = current.copy(), e_cur
    T            = T0

    for _ in range(n_iters):
        remove    = int(rng.choice(current))
        available = list(set(range(N)) - set(current))
        add       = int(rng.choice(available))

        nbr = current.copy()
        nbr.remove(remove)
        nbr.append(add)

        e_nbr = energy(nbr)
        delta = e_nbr - e_cur

        if delta < 0 or rng.random() < np.exp(-delta / max(T, 1e-8)):
            current, e_cur = nbr, e_nbr
            if e_cur < e_best:
                best, e_best = current.copy(), e_cur

        T = max(T * cool, 1e-8)

    return best


# solver 2: qubo (quantum-inspired / quantum-ready)

def solve_qubo(mu, sigma, k, alpha_w, beta_w, num_reads=QUBO_READS):
    """
    cast the markowitz problem as a qubo hamiltonian and solve with neal

    h = alpha * h_return + beta * h_risk + lambda * h_cardinality

        h_return      = -sum_i mu_i * x_i
        h_risk        = sum_ij sigma_ij * x_i * x_j
        h_cardinality = (sum_i x_i - k)^2

    returns and covariances are max-normalised so alpha/beta are dimensionless
    knobs. lambda = 2 * max(alpha, beta) keeps cardinality dominant

    the bqm produced here is hardware-ready. swap the sampler for d-wave
    """
    N  = len(mu)
    x  = Array.create("stock", shape=N, vartype="BINARY")

    mu_hat  = mu    / (np.max(np.abs(mu))    + 1e-12)
    sig_hat = sigma / (np.max(np.abs(sigma)) + 1e-12)

    H_ret  = -sum(mu_hat[i] * x[i]            for i in range(N))
    H_risk =  sum(sig_hat[i, j] * x[i] * x[j] for i in range(N) for j in range(N))
    H_card = Constraint((sum(x[i] for i in range(N)) - k) ** 2, label="cardinality")

    lam   = max(alpha_w, beta_w) * 2.0
    model = (alpha_w * H_ret + beta_w * H_risk + lam * H_card).compile()
    bqm   = model.to_bqm()

    sampler   = neal.SimulatedAnnealingSampler()
    sampleset = sampler.sample(bqm, num_reads=num_reads)

    # prefer lowest-energy sample that satisfies cardinality exactly
    for sample, _ in sampleset.data(["sample", "energy"]):
        selected = [i for i in range(N) if sample[f"stock[{i}]"] == 1]
        if len(selected) == k:
            return selected

    # fallback: best sample regardless of cardinality
    best = sampleset.first.sample
    return [i for i in range(N) if best[f"stock[{i}]"] == 1]


# visualisation

ACCENT_BLUE = "#2563eb"
ACCENT_GOLD = "#d97706"
ACCENT_RED  = "#dc2626"
BG_COLOR    = "#f9fafb"
TEXT_COLOR  = "#111827"
GRID_COLOR  = "#e5e7eb"


def plot_results(randoms, sa_eval, qubo_evals, output=OUTPUT_FIG):
    fig, ax = plt.subplots(figsize=(12, 7))
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    for spine in ax.spines.values():
        spine.set_edgecolor("#d1d5db")
    ax.tick_params(colors="#6b7280")

    # random cloud
    rand_risks = [v for _, v, _ in randoms]
    rand_rets  = [r for r, _, _ in randoms]
    ax.scatter(rand_risks, rand_rets, alpha=0.18, s=12, color="#9ca3af",
               label="Random Portfolios (n=1 000)", zorder=1)

    # classical sa
    sa_ret, sa_var, sa_sr = sa_eval
    ax.scatter(sa_var, sa_ret, color=ACCENT_BLUE, marker="D", s=200,
               edgecolors="white", linewidths=1.0, zorder=4,
               label=f"Classical SA  (Sharpe {sa_sr:+.3f})")

    # qubo frontier
    valid = [
        (r, v, label)
        for (r, v, _), (label, *_) in zip(qubo_evals, RISK_PROFILES)
        if r != 0.0
    ]
    if valid:
        frontier = sorted(valid, key=lambda x: x[1])  # sort by variance
        qx = [v for _, v, _ in frontier]
        qy = [r for r, _, _ in frontier]

        ax.plot(qx, qy, color=ACCENT_RED, linestyle="--", linewidth=2.0,
                alpha=0.9, zorder=3, label="QUBO Efficient Frontier")
        ax.scatter(qx, qy, color=ACCENT_GOLD, marker="*", s=300,
                   edgecolors="white", linewidths=0.6, zorder=5,
                   label="QUBO Risk Profiles")

        for r, v, label in frontier:
            ax.annotate(label, xy=(v, r), xytext=(5, 5),
                        textcoords="offset points",
                        fontsize=8, color="#92400e")

    ax.set_title(
        "Portfolio Optimisation: Classical SA vs QUBO Efficient Frontier",
        fontsize=13, fontweight="bold", color=TEXT_COLOR, pad=12,
    )
    ax.set_xlabel("Portfolio Variance (Risk)", fontsize=11, color=TEXT_COLOR)
    ax.set_ylabel("Expected Weekly Log-Return", fontsize=11, color=TEXT_COLOR)
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.4f"))
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.4f"))
    ax.grid(True, color=GRID_COLOR, linewidth=0.8)
    ax.legend(loc="lower right", fontsize=10, framealpha=0.9,
              edgecolor="#d1d5db")

    fig.text(0.99, 0.01, "QUBO · D-Wave Neal · PyQUBO · Ledoit-Wolf",
             ha="right", va="bottom", fontsize=7, color="#9ca3af")

    plt.tight_layout()
    plt.savefig(output, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"\nFigure saved → {output}")


# main

def main():
    rng = np.random.default_rng(RANDOM_SEED)

    mu, sigma = load_weekly_returns(DATA_PATH)

    # random baseline
    print(f"\nSampling {N_RANDOM} random portfolios …")
    randoms = random_portfolios(mu, sigma, TARGET_K, N_RANDOM, rng)

    # classical sa
    print("Running Classical Simulated Annealing …")
    sa_idx  = classical_sa(mu, sigma, TARGET_K, rng)
    sa_eval = evaluate(sa_idx, mu, sigma)
    print(f"  → return={sa_eval[0]:.4f}  variance={sa_eval[1]:.4f}  Sharpe={sa_eval[2]:.3f}")

    # qubo frontier
    print(f"\nTracing QUBO efficient frontier ({len(RISK_PROFILES)} profiles) …")
    qubo_evals = []
    for label, alpha_w, beta_w in RISK_PROFILES:
        idx = solve_qubo(mu, sigma, TARGET_K, alpha_w, beta_w)
        evl = evaluate(idx, mu, sigma)
        qubo_evals.append(evl)
        print(f"  {label:<14} return={evl[0]:.4f}  variance={evl[1]:.4f}  "
              f"Sharpe={evl[2]:.3f}  |k|={len(idx)}")

    # summary table
    print("\n" + "─" * 58)
    print(f"{'Method':<22}{'Return':>10}{'Variance':>11}{'Sharpe':>9}")
    print("─" * 58)
    for evl, (label, *_) in zip(qubo_evals, RISK_PROFILES):
        print(f"  QUBO ({label:<13}){evl[0]:>10.4f}{evl[1]:>11.4f}{evl[2]:>9.3f}")
    print(f"  {'Classical SA':<20}{sa_eval[0]:>10.4f}{sa_eval[1]:>11.4f}{sa_eval[2]:>9.3f}")
    print("─" * 58)

    plot_results(randoms, sa_eval, qubo_evals)


if __name__ == "__main__":
    main()