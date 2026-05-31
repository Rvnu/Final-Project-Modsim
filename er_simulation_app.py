"""
Emergency Room Queue Simulation
Stochastic Modeling & Simulation Project
M/M/c Queue with Priority Triage

Requirements:
    pip install streamlit numpy pandas matplotlib scipy plotly
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import math
from dataclasses import dataclass, field
from typing import List, Optional
import time

# ─────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="ER Queue Simulation",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; padding-bottom: 1rem; }
    .stMetric { background: #f8f9fa; border-radius: 8px; padding: 0.5rem; }
    h1 { font-size: 1.6rem !important; }
    h2 { font-size: 1.2rem !important; }
    h3 { font-size: 1rem !important; }
    .status-ok   { color: #27ae60; font-weight: 600; }
    .status-warn { color: #f39c12; font-weight: 600; }
    .status-bad  { color: #e74c3c; font-weight: 600; }
    .triage-p1 { background:#fdecea; color:#c0392b; padding:3px 10px;
                 border-radius:4px; font-size:12px; font-weight:600; }
    .triage-p2 { background:#fef5e4; color:#935116; padding:3px 10px;
                 border-radius:4px; font-size:12px; font-weight:600; }
    .triage-p3 { background:#eafaf1; color:#1e8449; padding:3px 10px;
                 border-radius:4px; font-size:12px; font-weight:600; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────
@dataclass
class Patient:
    id: int
    priority: str          # 'P1', 'P2', 'P3'
    arrival_time: float    # minutes
    triage_start: float = 0.0
    triage_end:   float = 0.0
    treat_start:  float = 0.0
    treat_end:    float = 0.0

    @property
    def wait_time(self) -> float:
        """Time from arrival to treatment start (minutes)."""
        return self.treat_start - self.arrival_time

    @property
    def total_time(self) -> float:
        """Time from arrival to discharge (minutes)."""
        return self.treat_end - self.arrival_time


@dataclass
class SimState:
    time: float = 0.0
    patients: List[Patient] = field(default_factory=list)
    events: list = field(default_factory=list)  # (time, type, patient_id)
    doctor_free_at: List[float] = field(default_factory=list)
    nurse_free_at:  List[float] = field(default_factory=list)
    wait_queue:     List[Patient] = field(default_factory=list)
    triage_queue:   List[Patient] = field(default_factory=list)
    next_patient_id: int = 0


# ─────────────────────────────────────────────
# Math: M/M/c Erlang-C
# ─────────────────────────────────────────────
def erlang_c(c: int, lam: float, mu: float) -> dict:
    """
    Compute M/M/c steady-state metrics.
    lam = arrival rate (patients/hr)
    mu  = service rate (patients/hr)
    """
    rho = lam / (c * mu)
    if rho >= 1.0:
        return {"rho": rho, "utilization": 1.0, "Lq": float("inf"),
                "Wq": float("inf"), "L": float("inf"), "W": float("inf"),
                "stable": False}

    u = c * rho
    # P0 denominator
    sum_terms = sum((u ** n) / math.factorial(n) for n in range(c))
    last_term = (u ** c) / (math.factorial(c) * (1 - rho))
    p0 = 1.0 / (sum_terms + last_term)

    # Erlang-C probability
    Pc = (u ** c / (math.factorial(c) * (1 - rho))) * p0

    Lq = Pc * rho / (1 - rho)
    Wq = Lq / lam          # hours
    L  = Lq + lam / mu
    W  = Wq + 1 / mu

    return {
        "rho":        rho,
        "utilization": rho,
        "Pc":         Pc,
        "Lq":         Lq,
        "Wq":         Wq * 60,   # convert to minutes
        "L":          L,
        "W":          W * 60,    # convert to minutes
        "stable":     True,
    }


def erlang_c_table(lambda_hr: float, mu_hr: float, max_c: int = 10) -> pd.DataFrame:
    """Generate sensitivity table: varying c from 1 to max_c."""
    rows = []
    min_c = math.ceil(lambda_hr / mu_hr) + 1
    for c in range(1, max_c + 1):
        metrics = erlang_c(c, lambda_hr, mu_hr)
        if not metrics["stable"]:
            rows.append({"Doctors (c)": c, "ρ (traffic)": round(metrics["rho"], 3),
                          "Utilization (%)": ">100", "Avg Queue (Lq)": "∞",
                          "Avg Wait (min)": "∞", "Avg Time in System (min)": "∞",
                          "Status": "Unstable ⚠️"})
        else:
            rows.append({
                "Doctors (c)":             c,
                "ρ (traffic)":             round(metrics["rho"], 3),
                "Utilization (%)":         round(metrics["utilization"] * 100, 1),
                "Avg Queue (Lq)":          round(metrics["Lq"], 2),
                "Avg Wait (min)":          round(metrics["Wq"], 1),
                "Avg Time in System (min)":round(metrics["W"], 1),
                "Status": "✅ Stable" if metrics["rho"] < 0.8 else
                          "⚠️ High load" if metrics["rho"] < 0.95 else "🔴 Near limit"
            })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────
# Discrete-event simulation engine
# ─────────────────────────────────────────────
def run_simulation(
    lambda_hr: float,    # arrival rate patients/hr
    c_doctors: int,      # number of doctors
    mu_mins: float,      # mean treatment time (minutes)
    n_nurses: int,       # number of triage nurses
    sim_hours: float,    # total sim duration
    p1_frac: float,      # fraction P1
    p2_frac: float,      # fraction P2
    seed: int = 42,
) -> dict:
    """
    Runs a discrete-event simulation of the ER queue.
    Returns statistics and time-series data.
    """
    rng = np.random.default_rng(seed)
    p3_frac = 1.0 - p1_frac - p2_frac

    sim_mins = sim_hours * 60
    mu_hr = 60.0 / mu_mins
    triage_mean = 5.0  # minutes

    # Servers: track when each becomes free
    doc_free  = [0.0] * c_doctors
    nurse_free = [0.0] * n_nurses

    # Queues (list of Patient, sorted by priority later)
    wait_q   = []   # waiting for triage
    triage_q = []   # triaged, waiting for doctor
    discharged: List[Patient] = []

    PRIORITY_ORDER = {"P1": 0, "P2": 1, "P3": 2}

    def sample_priority():
        r = rng.random()
        if r < p1_frac: return "P1"
        elif r < p1_frac + p2_frac: return "P2"
        return "P3"

    def pick_nurse(t):
        """Return index of earliest-free nurse if available now, else -1."""
        idx = int(np.argmin(nurse_free))
        return idx if nurse_free[idx] <= t else -1

    def pick_doctor(t):
        """Return index of earliest-free doctor if available now, else -1."""
        idx = int(np.argmin(doc_free))
        return idx if doc_free[idx] <= t else -1

    # Event-driven simulation
    # Events: list of (time, event_type, patient)
    # event_type: 'arrive' | 'triage_done' | 'treat_done'
    events = []

    # Schedule first arrival
    next_arrival = rng.exponential(60.0 / lambda_hr)
    pat_id = 0

    # Time-series snapshots every 5 minutes
    snapshot_times = np.arange(0, sim_mins + 5, 5)
    ts_waitq   = []
    ts_triageq = []
    ts_treating = []
    ts_p1_waiting = []
    ts_util    = []

    # Pending triage/treat assignments per patient
    # We'll simulate using a simple time-stepping + event approach
    current_time = 0.0
    arrival_time = next_arrival
    all_patients: List[Patient] = []

    snap_idx = 0

    # We advance time by processing next event in chronological order
    # Heap would be ideal; for clarity, use sorted list
    import heapq
    heap = []

    heapq.heappush(heap, (arrival_time, "arrive", pat_id, None))

    def schedule_arrival(t_current):
        nonlocal pat_id
        pat_id += 1
        iat = rng.exponential(60.0 / lambda_hr)
        arr_t = t_current + iat
        if arr_t < sim_mins:
            heapq.heappush(heap, (arr_t, "arrive", pat_id, None))

    # Process initial arrival placeholder already pushed above
    # (we rebuild cleanly below)
    heap = []
    pat_id = 0

    # Schedule all arrivals upfront via Poisson process
    t = rng.exponential(60.0 / lambda_hr)
    while t < sim_mins:
        heapq.heappush(heap, (t, "arrive", pat_id, None))
        pat_id += 1
        t += rng.exponential(60.0 / lambda_hr)

    total_patients = pat_id
    patients_map = {}
    snap_ptr = 0

    def take_snapshot(t):
        nonlocal snap_ptr
        while snap_ptr < len(snapshot_times) and snapshot_times[snap_ptr] <= t:
            ts_waitq.append(len(wait_q))
            ts_triageq.append(len(triage_q))
            busy_docs = sum(1 for ft in doc_free if ft > snapshot_times[snap_ptr])
            ts_treating.append(busy_docs)
            ts_util.append(busy_docs / c_doctors)
            p1_w = sum(1 for p in wait_q + triage_q if p.priority == "P1")
            ts_p1_waiting.append(p1_w)
            snap_ptr += 1

    while heap:
        event_time, etype, pid, patient = heapq.heappop(heap)
        if event_time > sim_mins:
            break

        take_snapshot(event_time)
        current_time = event_time

        if etype == "arrive":
            pri = sample_priority()
            p = Patient(id=pid, priority=pri, arrival_time=current_time)
            patients_map[pid] = p
            all_patients.append(p)
            wait_q.append(p)

            # Try to assign to triage immediately
            ni = pick_nurse(current_time)
            if ni >= 0 and wait_q:
                wait_q.sort(key=lambda x: PRIORITY_ORDER[x.priority])
                p2 = wait_q.pop(0)
                p2.triage_start = current_time
                triage_dur = rng.exponential(triage_mean)
                triage_end = current_time + triage_dur
                nurse_free[ni] = triage_end
                heapq.heappush(heap, (triage_end, "triage_done", p2.id, p2))

        elif etype == "triage_done":
            patient.triage_end = current_time
            triage_q.append(patient)

            # Free nurse — try to assign next from wait_q
            if wait_q:
                ni2 = pick_nurse(current_time)
                if ni2 >= 0:
                    wait_q.sort(key=lambda x: PRIORITY_ORDER[x.priority])
                    next_p = wait_q.pop(0)
                    next_p.triage_start = current_time
                    tdur = rng.exponential(triage_mean)
                    tend = current_time + tdur
                    nurse_free[ni2] = tend
                    heapq.heappush(heap, (tend, "triage_done", next_p.id, next_p))

            # Try to assign to doctor
            di = pick_doctor(current_time)
            if di >= 0 and triage_q:
                triage_q.sort(key=lambda x: PRIORITY_ORDER[x.priority])
                next_p = triage_q.pop(0)
                next_p.treat_start = current_time
                treat_dur = rng.exponential(mu_mins)
                treat_end = current_time + treat_dur
                doc_free[di] = treat_end
                heapq.heappush(heap, (treat_end, "treat_done", next_p.id, next_p))

        elif etype == "treat_done":
            patient.treat_end = current_time
            discharged.append(patient)

            # Doctor free — assign next from triage_q
            di2 = pick_doctor(current_time)
            if di2 >= 0 and triage_q:
                triage_q.sort(key=lambda x: PRIORITY_ORDER[x.priority])
                next_p = triage_q.pop(0)
                next_p.treat_start = current_time
                tdur2 = rng.exponential(mu_mins)
                tend2 = current_time + tdur2
                doc_free[di2] = tend2
                heapq.heappush(heap, (tend2, "treat_done", next_p.id, next_p))

    # Pad snapshots to length
    while snap_ptr < len(snapshot_times):
        ts_waitq.append(len(wait_q))
        ts_triageq.append(len(triage_q))
        busy_docs = sum(1 for ft in doc_free if ft > snapshot_times[snap_ptr])
        ts_treating.append(busy_docs)
        ts_util.append(busy_docs / c_doctors)
        p1_w = sum(1 for p in wait_q + triage_q if p.priority == "P1")
        ts_p1_waiting.append(p1_w)
        snap_ptr += 1

    completed = [p for p in discharged]
    wait_times = [p.wait_time for p in completed]
    total_times = [p.total_time for p in completed]

    by_priority = {}
    for pri in ["P1", "P2", "P3"]:
        pts = [p for p in completed if p.priority == pri]
        by_priority[pri] = {
            "count":    len(pts),
            "avg_wait": np.mean([p.wait_time for p in pts]) if pts else 0,
            "p90_wait": np.percentile([p.wait_time for p in pts], 90) if pts else 0,
        }

    return {
        "total_arrived":   len(all_patients),
        "total_completed": len(completed),
        "avg_wait":        np.mean(wait_times) if wait_times else 0,
        "p90_wait":        np.percentile(wait_times, 90) if wait_times else 0,
        "avg_total":       np.mean(total_times) if total_times else 0,
        "avg_util":        np.mean(ts_util) if ts_util else 0,
        "remaining_queue": len(wait_q) + len(triage_q),
        "by_priority":     by_priority,
        "ts_time":         snapshot_times[:len(ts_waitq)],
        "ts_waitq":        ts_waitq,
        "ts_triageq":      ts_triageq,
        "ts_treating":     ts_treating,
        "ts_util":         ts_util,
        "ts_p1_waiting":   ts_p1_waiting,
        "patients":        completed,
    }


# ─────────────────────────────────────────────
# Sidebar — Parameters
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏥 ER Simulation Parameters")
    st.markdown("---")

    st.markdown("### Arrival & Staffing")
    lambda_hr = st.slider("Arrival rate λ (patients/hour)", 1, 25, 8, 1,
                           help="Average number of patients arriving per hour (Poisson process)")
    c_doctors = st.slider("Number of doctors (c)", 1, 10, 3, 1,
                           help="Parallel servers in the M/M/c model")
    n_nurses = st.slider("Triage nurses", 1, 6, 2, 1,
                          help="Number of nurses conducting triage (avg 5 min each)")

    st.markdown("### Service Time")
    mu_mins = st.slider("Avg treatment time μ⁻¹ (minutes)", 5, 90, 20, 5,
                         help="Mean of the Exponential service time distribution")

    st.markdown("### Triage Severity Mix")
    p1_pct = st.slider("P1 Critical (%)", 5, 50, 20, 5,
                        help="Life-threatening: cardiac arrest, severe trauma")
    p2_max = 95 - p1_pct
    p2_pct = st.slider("P2 Urgent (%)", 5, p2_max, min(50, p2_max), 5,
                        help="Serious but stable: fractures, high fever")
    p3_pct = 100 - p1_pct - p2_pct
    st.markdown(
        f'<span class="triage-p1">P1 {p1_pct}%</span> '
        f'<span class="triage-p2">P2 {p2_pct}%</span> '
        f'<span class="triage-p3">P3 {p3_pct}%</span>',
        unsafe_allow_html=True
    )

    st.markdown("### Simulation Settings")
    sim_hours = st.slider("Simulation duration (hours)", 1, 48, 8, 1)
    n_runs = st.slider("Monte Carlo runs", 1, 50, 10, 1,
                        help="Run multiple simulations with different random seeds for confidence intervals")
    seed = st.number_input("Random seed", value=42, step=1)

    run_btn = st.button("▶  Run Simulation", type="primary", use_container_width=True)

    st.markdown("---")
    st.markdown("**M/M/c Theoretical Metrics**")
    mu_hr = 60.0 / mu_mins
    theory = erlang_c(c_doctors, lambda_hr, mu_hr)
    rho = theory["rho"]
    if theory["stable"]:
        rho_color = "status-ok" if rho < 0.8 else ("status-warn" if rho < 0.95 else "status-bad")
        st.markdown(f'Traffic ρ = <span class="{rho_color}">{rho:.3f}</span>', unsafe_allow_html=True)
        st.markdown(f'Utilization = **{theory["utilization"]*100:.1f}%**')
        st.markdown(f'Avg queue Lq = **{theory["Lq"]:.2f}** patients')
        st.markdown(f'Avg wait Wq = **{theory["Wq"]:.1f}** min')
        st.markdown(f'Avg system time W = **{theory["W"]:.1f}** min')
    else:
        st.error(f"⚠️ System UNSTABLE (ρ = {rho:.2f} ≥ 1.0).\nQueue grows without bound!")

    st.markdown("---")
    st.caption("Stochastic Modeling & Simulation Project\nM/M/c Queue • Priority Triage • DES Engine")


# ─────────────────────────────────────────────
# Main content
# ─────────────────────────────────────────────
st.markdown("# 🏥 Emergency Room Queue Simulation")
st.markdown(
    "Interactive stochastic simulation using **M/M/c queueing theory** with "
    "priority-based triage. Adjust parameters in the sidebar and click **Run Simulation**."
)

if not run_btn:
    # Show theory-only view before first run
    st.markdown("---")
    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("## 📐 Theoretical Analysis (M/M/c)")
        st.markdown(
            "The table below shows predicted performance as doctor count varies, "
            "keeping all other parameters fixed at their current sidebar values."
        )
        df_table = erlang_c_table(lambda_hr, mu_hr, max_c=10)
        st.dataframe(df_table, use_container_width=True, hide_index=True)

    with col2:
        st.markdown("## 📈 Sensitivity: Wait Time vs. Doctors")
        stable_rows = df_table[df_table["Avg Wait (min)"] != "∞"].copy()
        stable_rows["Avg Wait (min)"] = pd.to_numeric(stable_rows["Avg Wait (min)"])
        fig_sens = go.Figure()
        fig_sens.add_trace(go.Scatter(
            x=stable_rows["Doctors (c)"],
            y=stable_rows["Avg Wait (min)"],
            mode="lines+markers",
            line=dict(color="#2980b9", width=2),
            marker=dict(
                color=["#e74c3c" if c == c_doctors else "#2980b9"
                       for c in stable_rows["Doctors (c)"]],
                size=[10 if c == c_doctors else 6
                      for c in stable_rows["Doctors (c)"]],
            ),
            name="Avg wait time",
            hovertemplate="Doctors: %{x}<br>Avg wait: %{y:.1f} min<extra></extra>"
        ))
        fig_sens.update_layout(
            xaxis_title="Number of doctors (c)",
            yaxis_title="Avg wait time (min)",
            height=320,
            margin=dict(l=40, r=20, t=30, b=40),
            showlegend=False,
        )
        fig_sens.add_vline(x=c_doctors, line_dash="dash",
                           line_color="#e74c3c", annotation_text=f"Current: c={c_doctors}")
        st.plotly_chart(fig_sens, use_container_width=True)

        st.markdown("## 🔴 System Flow")
        st.markdown("""
```
Poisson(λ) → [Waiting Area] → Triage (Exp 5min) → [Priority Queue] → Doctor (Exp μ) → Discharge
                                    ↑ Nurses
        P1 (critical) gets highest priority in queue
        P2 (urgent) → next
        P3 (non-urgent) → last
```
        """)

    st.info("👈 Click **Run Simulation** in the sidebar to run the Monte Carlo DES engine.")
    st.stop()

# ─────────────────────────────────────────────
# Run simulation
# ─────────────────────────────────────────────
p1_frac = p1_pct / 100
p2_frac = p2_pct / 100

with st.spinner(f"Running {n_runs} simulation(s)..."):
    results = []
    for i in range(n_runs):
        r = run_simulation(
            lambda_hr=lambda_hr,
            c_doctors=c_doctors,
            mu_mins=mu_mins,
            n_nurses=n_nurses,
            sim_hours=sim_hours,
            p1_frac=p1_frac,
            p2_frac=p2_frac,
            seed=int(seed) + i,
        )
        results.append(r)

primary = results[0]  # first run used for time-series plots

# ─────────────────────────────────────────────
# KPI metrics
# ─────────────────────────────────────────────
st.markdown("---")
st.markdown("## 📊 Simulation Results")

avg_waits   = [r["avg_wait"]   for r in results]
p90_waits   = [r["p90_wait"]   for r in results]
avg_totals  = [r["avg_total"]  for r in results]
avg_utils   = [r["avg_util"]   for r in results]
completions = [r["total_completed"] for r in results]

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Patients arrived",    f"{primary['total_arrived']:,}")
col2.metric("Avg wait time",       f"{np.mean(avg_waits):.1f} min",
            delta=f"±{np.std(avg_waits):.1f} min (σ)" if n_runs > 1 else None)
col3.metric("90th pct wait",       f"{np.mean(p90_waits):.1f} min")
col4.metric("Doctor utilization",  f"{np.mean(avg_utils)*100:.1f}%")
col5.metric("Avg total time",      f"{np.mean(avg_totals):.1f} min")

# Theoretical vs simulation comparison
if theory["stable"]:
    th_wq = theory["Wq"]
    sim_wq = np.mean(avg_waits)
    delta_pct = (sim_wq - th_wq) / max(th_wq, 0.001) * 100
    st.caption(
        f"📐 Theoretical Wq (Erlang-C) = **{th_wq:.1f} min** | "
        f"Simulated avg Wq = **{sim_wq:.1f} min** | "
        f"Deviation = **{delta_pct:+.1f}%** "
        f"({'within normal stochastic variation' if abs(delta_pct) < 20 else 'larger deviation — increase sim duration or runs'})"
    )

# ─────────────────────────────────────────────
# Priority breakdown table
# ─────────────────────────────────────────────
st.markdown("### Priority Breakdown")
bp = primary["by_priority"]
priority_df = pd.DataFrame([
    {"Priority": "🔴 P1 Critical", "Patients": bp["P1"]["count"],
     "Avg Wait (min)": round(bp["P1"]["avg_wait"], 1),
     "P90 Wait (min)": round(bp["P1"]["p90_wait"], 1)},
    {"Priority": "🟡 P2 Urgent",   "Patients": bp["P2"]["count"],
     "Avg Wait (min)": round(bp["P2"]["avg_wait"], 1),
     "P90 Wait (min)": round(bp["P2"]["p90_wait"], 1)},
    {"Priority": "🟢 P3 Non-urgent","Patients": bp["P3"]["count"],
     "Avg Wait (min)": round(bp["P3"]["avg_wait"], 1),
     "P90 Wait (min)": round(bp["P3"]["p90_wait"], 1)},
])
st.dataframe(priority_df, use_container_width=True, hide_index=True)

# ─────────────────────────────────────────────
# Time-series charts
# ─────────────────────────────────────────────
st.markdown("---")
st.markdown("## 📈 Time-Series Analysis")

tab1, tab2, tab3, tab4 = st.tabs(
    ["Queue Dynamics", "Doctor Utilization", "Wait Time Distribution", "Sensitivity Analysis"]
)

with tab1:
    ts = primary["ts_time"]
    fig_ts = make_subplots(rows=2, cols=1, shared_xaxes=True,
                           subplot_titles=("Patient counts over time", "P1 critical patients waiting"),
                           vertical_spacing=0.12)
    fig_ts.add_trace(go.Scatter(x=ts, y=primary["ts_waitq"],   name="Waiting for triage",
                                line=dict(color="#2980b9", width=1.5),
                                fill="tozeroy", fillcolor="rgba(41,128,185,0.1)"), row=1, col=1)
    fig_ts.add_trace(go.Scatter(x=ts, y=primary["ts_treating"], name="In treatment",
                                line=dict(color="#27ae60", width=1.5),
                                fill="tozeroy", fillcolor="rgba(39,174,96,0.1)"), row=1, col=1)
    fig_ts.add_trace(go.Scatter(x=ts, y=primary["ts_triageq"], name="In triage",
                                line=dict(color="#f39c12", width=1.5, dash="dot")), row=1, col=1)
    fig_ts.add_trace(go.Scatter(x=ts, y=primary["ts_p1_waiting"], name="P1 waiting",
                                line=dict(color="#e74c3c", width=2),
                                fill="tozeroy", fillcolor="rgba(231,76,60,0.15)"), row=2, col=1)
    fig_ts.update_xaxes(title_text="Time (minutes)", row=2, col=1)
    fig_ts.update_yaxes(title_text="Patients", row=1, col=1)
    fig_ts.update_yaxes(title_text="P1 patients", row=2, col=1)
    fig_ts.update_layout(height=420, margin=dict(l=40, r=20, t=60, b=40))
    st.plotly_chart(fig_ts, use_container_width=True)

with tab2:
    fig_util = go.Figure()
    # Multiple runs as light traces
    for i, r in enumerate(results):
        fig_util.add_trace(go.Scatter(
            x=r["ts_time"], y=[v * 100 for v in r["ts_util"]],
            line=dict(color="rgba(41,128,185,0.2)", width=1),
            showlegend=False
        ))
    # Primary run highlighted
    fig_util.add_trace(go.Scatter(
        x=primary["ts_time"], y=[v * 100 for v in primary["ts_util"]],
        line=dict(color="#2980b9", width=2.5), name="Run 1 (primary)"
    ))
    fig_util.add_hline(y=80, line_dash="dash", line_color="#f39c12",
                       annotation_text="80% warning threshold")
    fig_util.add_hline(y=95, line_dash="dash", line_color="#e74c3c",
                       annotation_text="95% critical threshold")
    if theory["stable"]:
        fig_util.add_hline(y=theory["utilization"] * 100, line_dash="dot",
                           line_color="#27ae60",
                           annotation_text=f"Theoretical ({theory['utilization']*100:.1f}%)")
    fig_util.update_layout(
        xaxis_title="Time (minutes)", yaxis_title="Doctor utilization (%)",
        yaxis=dict(range=[0, 105]), height=360,
        margin=dict(l=40, r=20, t=30, b=40)
    )
    st.plotly_chart(fig_util, use_container_width=True)

    if n_runs > 1:
        st.caption(
            f"Showing {n_runs} Monte Carlo runs. "
            f"Avg utilization: **{np.mean(avg_utils)*100:.1f}%** "
            f"(σ = {np.std(avg_utils)*100:.1f}%)"
        )

with tab3:
    all_patients_all_runs = [p for r in results for p in r["patients"]]
    if all_patients_all_runs:
        wt_p1 = [p.wait_time for p in all_patients_all_runs if p.priority == "P1"]
        wt_p2 = [p.wait_time for p in all_patients_all_runs if p.priority == "P2"]
        wt_p3 = [p.wait_time for p in all_patients_all_runs if p.priority == "P3"]

        fig_hist = go.Figure()
        if wt_p1:
            fig_hist.add_trace(go.Histogram(x=wt_p1, name="P1 Critical",
                                            marker_color="#e74c3c", opacity=0.7, nbinsx=40))
        if wt_p2:
            fig_hist.add_trace(go.Histogram(x=wt_p2, name="P2 Urgent",
                                            marker_color="#f39c12", opacity=0.7, nbinsx=40))
        if wt_p3:
            fig_hist.add_trace(go.Histogram(x=wt_p3, name="P3 Non-urgent",
                                            marker_color="#27ae60", opacity=0.7, nbinsx=40))
        fig_hist.update_layout(
            barmode="overlay",
            xaxis_title="Wait time (minutes)",
            yaxis_title="Number of patients",
            height=340, margin=dict(l=40, r=20, t=30, b=40)
        )
        st.plotly_chart(fig_hist, use_container_width=True)

        # Box plots
        fig_box = go.Figure()
        for pri, wts, col in [("P1 Critical", wt_p1, "#e74c3c"),
                               ("P2 Urgent",   wt_p2, "#f39c12"),
                               ("P3 Non-urgent", wt_p3, "#27ae60")]:
            if wts:
                fig_box.add_trace(go.Box(y=wts, name=pri, marker_color=col))
        fig_box.update_layout(
            yaxis_title="Wait time (minutes)",
            height=280, margin=dict(l=40, r=20, t=20, b=40)
        )
        st.plotly_chart(fig_box, use_container_width=True)

with tab4:
    st.markdown("**How does average wait time change as we vary the number of doctors?**")
    df_sens = erlang_c_table(lambda_hr, mu_hr, max_c=10)

    fig_sens2 = go.Figure()
    stable_s = df_sens[df_sens["Avg Wait (min)"] != "∞"].copy()
    stable_s["Avg Wait (min)"] = pd.to_numeric(stable_s["Avg Wait (min)"])

    fig_sens2.add_trace(go.Scatter(
        x=stable_s["Doctors (c)"],
        y=stable_s["Avg Wait (min)"],
        mode="lines+markers",
        line=dict(color="#2980b9", width=2.5),
        marker=dict(
            color=["#e74c3c" if c == c_doctors else "#2980b9"
                   for c in stable_s["Doctors (c)"]],
            size=[12 if c == c_doctors else 7
                  for c in stable_s["Doctors (c)"]],
        ),
        name="Theoretical Wq",
        hovertemplate="Doctors: %{x}<br>Avg wait: %{y:.1f} min<extra></extra>"
    ))
    fig_sens2.add_vline(x=c_doctors, line_dash="dash", line_color="#e74c3c",
                        annotation_text=f"Current c={c_doctors}")
    fig_sens2.update_layout(
        xaxis_title="Number of doctors (c)",
        yaxis_title="Avg wait time (minutes, theory)",
        height=320, margin=dict(l=40, r=20, t=30, b=40)
    )
    st.plotly_chart(fig_sens2, use_container_width=True)

    st.markdown("**Theoretical sensitivity table**")
    st.dataframe(df_sens, use_container_width=True, hide_index=True)

# ─────────────────────────────────────────────
# Monte Carlo CI section
# ─────────────────────────────────────────────
if n_runs > 1:
    st.markdown("---")
    st.markdown("## 🎲 Monte Carlo Confidence Intervals")
    st.markdown(f"Results aggregated across **{n_runs} independent simulation runs** (different random seeds).")

    ci_df = pd.DataFrame({
        "Metric": ["Avg wait time (min)", "P90 wait time (min)", "Avg total time (min)", "Doctor utilization (%)"],
        "Mean":   [round(np.mean(avg_waits), 2), round(np.mean(p90_waits), 2),
                   round(np.mean(avg_totals), 2), round(np.mean(avg_utils) * 100, 2)],
        "Std":    [round(np.std(avg_waits), 2), round(np.std(p90_waits), 2),
                   round(np.std(avg_totals), 2), round(np.std(avg_utils) * 100, 2)],
        "Min":    [round(min(avg_waits), 2), round(min(p90_waits), 2),
                   round(min(avg_totals), 2), round(min(avg_utils) * 100, 2)],
        "Max":    [round(max(avg_waits), 2), round(max(p90_waits), 2),
                   round(max(avg_totals), 2), round(max(avg_utils) * 100, 2)],
        "95% CI Lower": [round(np.mean(avg_waits) - 1.96*np.std(avg_waits)/np.sqrt(n_runs), 2),
                         round(np.mean(p90_waits) - 1.96*np.std(p90_waits)/np.sqrt(n_runs), 2),
                         round(np.mean(avg_totals) - 1.96*np.std(avg_totals)/np.sqrt(n_runs), 2),
                         round((np.mean(avg_utils) - 1.96*np.std(avg_utils)/np.sqrt(n_runs))*100, 2)],
        "95% CI Upper": [round(np.mean(avg_waits) + 1.96*np.std(avg_waits)/np.sqrt(n_runs), 2),
                         round(np.mean(p90_waits) + 1.96*np.std(p90_waits)/np.sqrt(n_runs), 2),
                         round(np.mean(avg_totals) + 1.96*np.std(avg_totals)/np.sqrt(n_runs), 2),
                         round((np.mean(avg_utils) + 1.96*np.std(avg_utils)/np.sqrt(n_runs))*100, 2)],
    })
    st.dataframe(ci_df, use_container_width=True, hide_index=True)

# ─────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<small>Stochastic Modeling & Simulation Project · M/M/c Queue · "
    "Priority Triage (START Protocol) · Discrete-Event Simulation · "
    "Universitas Gadjah Mada</small>",
    unsafe_allow_html=True
)
