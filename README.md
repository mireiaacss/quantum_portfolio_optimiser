# Quantum-Classical Portfolio Optimisation

> S&P 500 portfolio construction via QUBO and classical simulated annealing,
> with covariance regularisation using Ledoit-Wolf shrinkage (scikit-learn).

## Overview

This project benchmarks three portfolio-construction strategies on S&P 500
weekly log-returns under a fixed cardinality constraint (*k* stocks):

| Strategy | Method | Role |
|---|---|---|
| **Baseline** | Random Sampling | Feasible-region cloud (1 000 portfolios) |
| **Classical SA** | Simulated Annealing | Binary swap-move optimiser on Markowitz objective |
| **QUBO** | Quantum-Inspired SA (Neal) | Markowitz as a QUBO Hamiltonian; traces efficient frontier |


## Why QUBO

Portfolio selection with a fixed cardinality is **NP-hard**. QUBO
(Quadratic Unconstrained Binary Optimisation) is the native problem format
for quantum annealers (D-Wave Advantage) and quantum-inspired hardware
(Fujitsu Digital Annealer, Toshiba SBM).

In this project the QUBO is solved using **D-Wave Neal**, which runs
classical simulated annealing on the Binary Quadratic Model — a faithful
software proxy for quantum annealing hardware.

**The point of the project is not for QUBO to outperform classical SA on
a laptop.** Neal and classical SA are both heuristics running on the same
CPU. The contribution is:

1. **Problem formulation** — translating Markowitz mean-variance
   optimisation into a valid QUBO Hamiltonian with a provably dominant
   cardinality penalty.

2. **Hardware readiness** — the BQM produced by PyQUBO can be sent to a
   real D-Wave Advantage system with a one-line sampler swap (see below).
   On real quantum annealing hardware, quantum tunnelling allows the solver
   to escape local minima that trap classical SA, which is where the
   performance advantage materialises.

3. **Frontier exploration** — sweeping α/β risk-appetite weights traces an
   efficient frontier across five investor profiles, something classical SA
   (single-objective) cannot do natively.



## Ledoit-Wolf Covariance Shrinkage

The sample covariance matrix is a notoriously noisy estimator when the
number of observations *T* is not much larger than the number of assets *N*, 
a common regime in finance. This project applies the **Ledoit-Wolf
shrinkage estimator** (scikit-learn) to regularise the covariance matrix
before it enters the QUBO Hamiltonian.

Shrinkage pulls the sample covariance toward a structured target
(scaled identity), reducing estimation error and improving out-of-sample
portfolio performance. This is standard practice in production quant systems
and a direct application of machine learning to financial modelling.

```python
from sklearn.covariance import LedoitWolf
sigma = LedoitWolf().fit(returns).covariance_
```

## Methodology

### Objective Function

The Markowitz mean-variance problem:

```
minimise   β · xᵀΣx  −  α · μᵀx
subject to Σᵢ xᵢ = k,   xᵢ ∈ {0,1}
```

is lifted to an unconstrained QUBO Hamiltonian:

```
H = α · H_return  +  β · H_risk  +  λ · H_cardinality

H_return      = −Σᵢ  μ̂ᵢ xᵢ
H_risk        =  Σᵢⱼ Σ̂ᵢⱼ xᵢ xⱼ
H_cardinality = (Σᵢ xᵢ − k)²
```

Returns (μ̂) and covariances (Σ̂) are max-normalised so α and β are
dimensionless knobs on [0, 1]. The penalty coefficient λ = 2·max(α, β)
ensures the cardinality constraint dominates.

### Risk Profiles

| Profile | α (Return) | β (Risk) | Investor type |
|---|---|---|---|
| Risk-Averse | 0.1 | 1.0 | Capital preservation |
| Conservative | 0.5 | 1.0 | Income-focused |
| Balanced | 1.0 | 1.0 | Equal weighting |
| Growth | 1.0 | 0.5 | Return-tilted |
| Aggressive | 1.0 | 0.1 | Max return |


## Setup

```bash
git clone https://github.com/mireiaacss/quantum-portfolio-optimiser
cd quantum-portfolio-optimiser
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Place `SP500_data.csv` in the project root (rows = trading days,
columns = adjusted-close prices, first column = date label).

```bash
python quantum_portfolio_optimizer.py
```


## Project Structure

```
quantum-portfolio-optimiser/
├── quantum_portfolio_optimizer.py   # Solvers, QUBO formulation, visualisation
├── requirements.txt
├── optimization_comparison.png      # Generated output
└── README.md
```


## Requirements

```
numpy>=1.24
matplotlib>=3.7
pyqubo>=1.4
dwave-neal>=0.6
scikit-learn>=1.3
```


## Extending This Project

| Idea | Notes |
|---|---|
| Real D-Wave hardware | One-line sampler swap — BQM already compatible |
| Live data via `yfinance` | Replace CSV loader |
| Transaction costs in Hamiltonian | Add linear penalty term |
| QAOA on Qiskit / Cirq | Gate-model comparison |
| CVaR objective | Replace variance with conditional value-at-risk |
| PCA for return factor model | Additional ML / dimensionality reduction |

