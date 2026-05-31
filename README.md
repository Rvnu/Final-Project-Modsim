# Emergency Room Queue Simulation — Streamlit App

Stochastic Modeling & Simulation Project  
**M/M/c Queue with Priority Triage | Discrete-Event Simulation Engine**

---

## Quick Start (Local)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the app
streamlit run er_simulation_app.py
```

Then open http://localhost:8501 in your browser.

---

## Deploy to Streamlit Community Cloud (Free)

1. Push your files to a **GitHub repository**:
   ```
   er_simulation_app.py
   requirements.txt
   README.md
   ```

2. Go to https://share.streamlit.io and sign in with GitHub.

3. Click **New app** → select your repo → set:
   - Branch: `main`
   - Main file path: `er_simulation_app.py`

4. Click **Deploy** — your app will be live at a public URL in ~2 minutes.

---

## Features

| Feature | Description |
|---------|-------------|
| **M/M/c Theory** | Erlang-C formula — real-time ρ, Lq, Wq, W |
| **DES Engine** | Full discrete-event simulation with Poisson arrivals + Exponential service |
| **Priority Triage** | P1/P2/P3 patients with priority queue (START protocol) |
| **Monte Carlo** | Run 1–50 replications for confidence intervals |
| **Sensitivity Analysis** | Wait time vs. doctor count table and chart |
| **Time-series charts** | Queue dynamics, utilization, wait distributions |
| **Box plots** | Per-priority wait time distributions |

---

## Parameters

| Parameter | Range | Default | Description |
|-----------|-------|---------|-------------|
| λ (arrival rate) | 1–25 /hr | 8 | Poisson process rate |
| c (doctors) | 1–10 | 3 | Parallel servers |
| μ⁻¹ (service time) | 5–90 min | 20 | Mean exponential service duration |
| Nurses | 1–6 | 2 | Triage capacity |
| Sim duration | 1–48 hrs | 8 | Total simulated time |
| Monte Carlo runs | 1–50 | 10 | Independent replications |
| P1 fraction | 5–50% | 20% | Critical patient share |
| P2 fraction | 5–variable | 50% | Urgent patient share |

---

## Theoretical Background

The simulation implements the **M/M/c queue** (Kendall notation):
- **M** — Markovian (memoryless) inter-arrival times → Poisson process
- **M** — Markovian service times → Exponential distribution  
- **c** — number of parallel servers (doctors)

Stability condition: **ρ = λ/(c·μ) < 1**

Erlang-C probability (all servers busy):
```
C(c, ρ) = [(cρ)^c / c! · 1/(1−ρ)] / [Σₙ₌₀^{c-1} (cρ)ⁿ/n! + (cρ)^c/c! · 1/(1−ρ)]
```

Expected queue length: `Lq = C(c,ρ) · ρ / (1−ρ)`  
Expected wait time:    `Wq = Lq / λ`

---

## References

- Kendall, D.G. (1953). Stochastic Processes in the Theory of Queues.
- Green, L.V. (2006). Queueing Analysis in Healthcare. Springer.
- Gross & Harris (1998). Fundamentals of Queueing Theory. Wiley.
