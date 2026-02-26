# Wealth Advisory Market Simulator — System Design Document

> Synthesized from three rounds of architect/devil's-advocate deliberation.
> Companion to `coding_agent_implementation_memo.docx` and `readme.md`.

---

## 0. Purpose of This Document

The implementation memo (`coding_agent_implementation_memo.docx`) defines *what* to build.
This document defines *how* to build it — resolving ambiguities, specifying numerical
contracts, and flagging corrections required before implementation begins. Every section
references the memo section it refines or overrides.

**Where this document and the memo conflict, this document governs.**

---

## 1. Architecture Decision

### 1.1 Option Evaluated

Three architectures were considered:

| Option | Description | Verdict |
|--------|-------------|---------|
| A. OOP Agents | Each entity is a live object with `.best_response()` methods | Rejected: method-level mutation makes reproducibility fragile |
| B. Columnar Arrays | Flat numpy arrays per field; pure-function transforms | **Selected** |
| C. Pipeline DAG | Prefect/Dask task graph with cached intermediates | Rejected: over-engineered for 45-scenario grid |

### 1.2 Architecture: Option B — Columnar Arrays with Discipline

All mutable state lives in typed numpy arrays grouped into a single `MarketState` dataclass.
Every transform is a pure function: `f(state, params) → state′`. No in-place mutation of
the input state object.

**Core invariant:** The simulation loop is `reduce(step, range(T), initial_state)`.
Any period's state can be reconstructed by replaying from `initial_state` with the same seed.

### 1.3 State Representation

```python
@dataclasses.dataclass(frozen=False)
class MarketState:
    """All mutable simulation state. Immutable params live in Params."""
    period: int

    # ── Household arrays (shape: [n_hh]) ──
    hh_trust_ai: np.ndarray        # float64, [0, 1]
    hh_trust_human: np.ndarray     # float64, [0, 1]
    hh_satisfaction: np.ndarray    # float64, lagged one period
    hh_current_advisor: np.ndarray # int8, enum {0=none, 1=ria, 2=hybrid, 3=ai_only}
    hh_tenure: np.ndarray          # int16, quarters with current advisor
    hh_switching_cost: np.ndarray  # float64, dollar-equivalent

    # ── RIA arrays (shape: [n_ria]) ──
    ria_fee_bps: np.ndarray        # float64
    ria_pricing_model: np.ndarray  # int8, enum {0=aum, 1=subscription, 2=hybrid}
    ria_subscription_fee: np.ndarray  # float64
    ria_ai_level: np.ndarray       # int8, {0, 1, 2} — one-way ratchet
    ria_clients: np.ndarray        # int32, count
    ria_sold: np.ndarray           # bool
    ria_on_platform: np.ndarray    # bool
    ria_profit: np.ndarray         # float64

    # ── AI Provider arrays (shape: [n_ai]) ──
    ai_price_monthly: np.ndarray   # float64
    ai_compliance_spend: np.ndarray # float64
    ai_users: np.ndarray           # int32

    # ── Platform scalars ──
    platform_take_rate_bps: float
    platform_seat_fee: float
    platform_feature_investment: float
    platform_moat: float           # [0, 1]
    platform_ria_count: int

    # ── Consolidation tracking ──
    consol_deals_this_period: int
    consol_total_deals: int
    consol_budget_remaining: float
    consol_avg_multiple: float
    consol_total_deployed: float

    # ── Post-acquisition retention (shape: [n_acquired_cohorts]) ──
    acquired_cohort_quarter: list   # quarter of acquisition
    acquired_cohort_clients: list   # remaining client count per cohort

    # ── Exogenous (updated each period) ──
    q_ai: np.ndarray               # float64, shape [n_tasks], current AI quality per task
    reg_friction: float            # current regulatory friction level

    # ── RNG state ──
    rng: np.random.Generator       # per-run, seeded
```

**Mutation contract:** Every function that modifies state returns a *new* `MarketState`.
The caller replaces the old reference. No function both reads from and writes to the
same `MarketState` instance. This is enforced by convention and by integration tests
that snapshot state before/after each substep and verify the input was not mutated.

### 1.4 Static Parameters

All immutable configuration lives in a `Params` dataclass (frozen=True) loaded from
`config.yaml` + research data files at startup. See Section 10 for the full field inventory.

---

## 2. The Quarterly Simulation Loop

**Reference:** Memo Section 4.

Each call to `run_single_period(state, params) → MarketState` executes these substeps
in strict order:

```
┌─────────────────────────────────────────────┐
│  1. EXOGENOUS UPDATE                        │
│     - Advance AI quality curves             │
│     - Apply regulatory friction schedule    │
│     - Apply macro AUM growth                │
│     - Apply shock schedule (trust shocks)   │
├─────────────────────────────────────────────┤
│  2. SUPPLY BEST RESPONSE (inner loop)       │
│     - RIA: fee × pricing_model × ai_level   │
│     - AI provider: price × compliance       │
│     - Platform: take_rate × investment      │
│     - Damped updates, convergence check     │
│     - Fallback: time-averaged strategies    │
├─────────────────────────────────────────────┤
│  3. DEMAND CHOICE                           │
│     - Nested logit: households pick nest,   │
│       then option within nest               │
│     - Vectorized matrix computation         │
├─────────────────────────────────────────────┤
│  4. MARKET CLEARING                         │
│     - Assign households to firms            │
│     - Compute profits, update AUM           │
├─────────────────────────────────────────────┤
│  5. POST-ACQUISITION ATTRITION  [NEW]       │
│     - For each acquired cohort, apply       │
│       retention curve decay                 │
│     - Released clients re-enter choice set  │
│       next period                           │
├─────────────────────────────────────────────┤
│  6. CONSOLIDATION                           │
│     - Sell/stay decisions for eligible RIAs │
│     - Budget-constrained market clearing    │
│     - Record deal metrics                   │
├─────────────────────────────────────────────┤
│  7. PLATFORM UPDATE                         │
│     - Moat decay and recovery               │
│     - RIA platform adoption decisions       │
├─────────────────────────────────────────────┤
│  8. TRUST DYNAMICS                          │
│     - AR(1) update with lagged satisfaction │
│     - Clamp to [0, 1]                       │
├─────────────────────────────────────────────┤
│  9. RECORD                                  │
│     - Append period snapshot to output log  │
└─────────────────────────────────────────────┘
```

**New substep 5 (Post-Acquisition Attrition):** The memo loads `retention_curves.yaml`
but provides no mechanism to consume it. This step applies the retention curve to each
acquired-RIA cohort, decrementing their client count each quarter. Clients lost to
attrition re-enter the household choice set as `current_advisor = none` in the
following period. This is critical for the PE client's roll-up thesis evaluation.

### 2.1 Fast-Run Configuration

For development iteration, a `dev` configuration profile:

```yaml
profiles:
  dev:
    n_households: 500
    n_rias: 10
    n_periods: 8
    equilibrium.max_inner_iterations: 5
    supply.fee_grid: [40, 60, 80, 100]
    supply.ai_price_grid: [20, 40, 60]
```

Target: < 5 seconds per run in dev mode. This enables rapid edit-run-debug cycles.

---

## 3. Demand Model — Nested Logit

**Reference:** Memo Section 5.

### 3.1 Nest Structure

```
Outside option (No Advisor)          σ₀ = 1.0
├── Nest 1: Human-Touch              σ₁ = from conjoint (default 0.65)
│   ├── RIA_1 (pure human)
│   ├── RIA_2 (hybrid, AI level 1)
│   └── ...
└── Nest 2: Digital-First            σ₂ = from conjoint (default 0.72)
    ├── AI_Provider_1
    ├── AI_Provider_2
    └── ...
```

### 3.2 Utility Specification

```
V_ij = α_i · Value_ij − β_i · NormPrice_ij − SC_ij + γ_i · Trust_ij + Intercept_ij
```

Where all terms are defined below.

### 3.3 CRITICAL FIX: Price Normalization

**Problem identified:** The conjoint β_price coefficients (e.g., −2.1 for price_driven
segment) were estimated against a normalized/coded price variable. But `effective_price()`
returns raw annual dollar costs ($8,000 for $1M AUM at 80 bps). Applying
`β/1000 × $8,000 = −16.0` while the trust term contributes only 0.3–0.9 makes price
dominate by 20–50× and renders trust/quality irrelevant.

**Fix:** Normalize effective price to [0, 1] before applying β:

```python
def normalized_price(effective_price: float, params: Params) -> float:
    """Normalize annual advisory cost to [0, 1] for utility computation."""
    # price_floor and price_ceiling from config or derived from fee_benchmarks
    return (effective_price - params.price_floor) / (params.price_ceiling - params.price_floor)
```

Set `price_floor = 0` and `price_ceiling` = the maximum annual cost observed in
`fee_benchmarks.parquet` (e.g., 150 bps × max AUM band midpoint). This ensures the
price term operates on the same scale as conjoint estimation.

**Calibration note:** If conjoint documentation specifies the exact coding scheme,
use the inverse of that scheme instead of this min-max normalization.

### 3.4 CRITICAL FIX: Alpha Parameter

**Problem identified:** The utility equation includes α_i (value sensitivity) but no
parameter source exists in either `conjoint_params.yaml` or `config.yaml`.

**Fix:** Add to `config.yaml`:

```yaml
demand:
  synthetic_priors:
    alpha_value: {distribution: lognormal, mu: 0.0, sigma: 0.3}  # mean ~1.0
```

After Day 10, if conjoint data provides value-sensitivity coefficients, lock α to those
estimates. Otherwise, α remains a free calibration parameter. This makes the model's
sensitivity to AI quality changes (the core disruption mechanism) controllable and
calibratable rather than an implicit artifact of hardcoding 1.0.

### 3.5 Advisory Model Intercepts

**Placement rule:** Intercepts from conjoint (e.g., relationship_driven: human=1.5,
hybrid=1.2, ai_only=−0.3) enter *inside* the deterministic utility V_ij, before
dividing by the nesting parameter σ. They do NOT modify the inclusive value (IV).

```python
# CORRECT: intercept inside V, divided by sigma with everything else
V_ij = alpha * Value - beta * NormPrice - SC + gamma * Trust + intercept
exp_V_over_sigma = np.exp(V_ij / sigma_nest)

# WRONG: intercept modifying IV or added outside the nest
```

This ensures nested logit probabilities sum to 1 and intercepts do not fight the
nesting parameters.

### 3.6 Switching Cost Specification

Asymmetric:
- **Staying with current advisor:** `SC = 0` (no cost to maintain status quo)
- **Switching away:** `SC = sc_base + tenure_bonus × tenure_quarters`
- After Day 10, `sc_base` draws from `stated_switching_cost` in conjoint data

### 3.7 Vectorization Strategy

For n_hh households and n_options total options:

```python
# V: shape [n_hh, n_options]  — deterministic utility matrix
# sigma: shape [n_options]    — nesting parameter per option
# Compute within-nest and across-nest probabilities via numpy broadcasting
exp_V_sigma = np.exp(V / sigma[np.newaxis, :])           # [n_hh, n_options]
nest_sums = segment_sum(exp_V_sigma, nest_ids)            # [n_hh, n_nests]
IV = sigma_nest * np.log(nest_sums + 1e-30)              # [n_hh, n_nests]
# ... standard nested logit probability computation
```

No per-household Python loops. Target: O(n_hh × n_options) numpy operations.

---

## 4. Supply Model — Best Response

**Reference:** Memo Section 6.

### 4.1 RIA Best Response

Each RIA solves:

```
max_{fee, pricing_model, ai_level}  profit(fee, model, ai_level | state, params)
```

Subject to:
- `ai_level >= current_ai_level` (one-way ratchet)
- Behavioral gate: `random() < adoption_propensity[size][level]`
- Grid search over `fee_grid × pricing_models × feasible_ai_levels`

Damped update:
```python
new_fee = λ * br_fee + (1 - λ) * old_fee    # λ = 0.5 default
```

Discrete variables (pricing_model, ai_level) update without damping.

### 4.2 AI Provider Best Response

Grid search over `price_grid × compliance_grid`. Profit:

```python
profit = (price * 3 - marginal_cost * 3 - compliance) * n_users
```

Trust boost from compliance: `trust_boost = min(0.1, compliance / 300_000)`

### 4.3 Platform Best Response

Moat dynamics each quarter:
```python
moat_new = moat * (1 - commoditization_rate) + moat_investment_effect * feature_investment
moat_new = np.clip(moat_new, 0.0, 1.0)
```

Grid search over `take_rate_grid × investment_grid`. Revenue:
```python
revenue = (take_rate_bps / 10000) * aum_on_platform + seat_fee * n_rias_on_platform
cost = fixed_support + per_ria_support * n_rias + feature_investment
```

### 4.4 Platform Switching Difficulty

**Problem identified:** `ria_behavioral_params.yaml` includes `platform_switching_difficulty`
(median 7 on 1–10 scale) but the memo's `estimate_platform_adoption()` has no friction mechanism.

**Fix:** Implement platform adoption as a threshold comparison:

```python
def estimate_platform_adoption(ria_profit_on: float, ria_profit_off: float,
                                switching_difficulty: float, rng) -> bool:
    """RIA decides whether to join/stay on platform."""
    profit_gain_pct = (ria_profit_on - ria_profit_off) / max(ria_profit_off, 1.0)
    # switching_difficulty normalized to [0, 1] from 1-10 scale
    friction = switching_difficulty / 10.0
    # Must clear a profit-gain hurdle proportional to switching difficulty
    adopt = profit_gain_pct > friction * 0.2  # 20% profit gain needed at max difficulty
    return adopt
```

---

## 5. Equilibrium Solver

**Reference:** Memo Section 7.

### 5.1 Inner Loop Protocol

```python
def solve_equilibrium(state: MarketState, params: Params) -> MarketState:
    history = []  # last 3 iterations for fallback averaging

    for iteration in range(params.max_inner_iterations):
        old_strategies = snapshot_strategies(state)

        # Randomize RIA order each iteration
        ria_order = state.rng.permutation(params.n_rias)
        for i in ria_order:
            if not state.ria_sold[i]:
                state = ria_best_response(state, params, i)

        for j in range(params.n_ai_providers):
            state = ai_best_response(state, params, j)

        state = platform_best_response(state, params)

        # Convergence check
        new_strategies = snapshot_strategies(state)
        max_delta = compute_max_delta(old_strategies, new_strategies)

        # Log diagnostics EVERY iteration
        log_convergence(period=state.period, iteration=iteration,
                       max_delta=max_delta, epsilon=params.convergence_epsilon)

        history.append(new_strategies)
        if len(history) > 3:
            history.pop(0)

        if max_delta < params.convergence_epsilon:
            break
    else:
        # FALLBACK: time-averaged strategies from last 3 iterations
        state = apply_averaged_strategies(state, history)
        log_warning(f"Period {state.period}: no convergence after "
                    f"{params.max_inner_iterations} iterations, "
                    f"using time-averaged strategies. Residual: {max_delta:.6f}")

    return state
```

### 5.2 Convergence Diagnostics

Every period records:
- `n_iterations`: how many inner-loop iterations were used
- `final_residual`: max_delta at termination
- `fallback_used`: whether time-averaging was triggered
- `fee_range`: (min, max) of RIA fees at equilibrium

These are written to a `diagnostics.parquet` output alongside the main timeseries.

### 5.3 Cycle Detection

If the same strategy profile (discretized to 1 bps resolution) appears twice in the
history window, the solver terminates early and uses the average of the cycle.

---

## 6. Trust Dynamics

**Reference:** Memo Section 8.

### 6.1 AR(1) Update

```python
# satisfaction is LAGGED one period (uses previous period's outcome)
trust_new = rho * trust_old + (1 - rho) * satisfaction_prev - shock

# Clamp to [0, 1]
trust_new = np.clip(trust_new, 0.0, 1.0)
```

### 6.2 Satisfaction Computation

```python
# Computed at end of period, consumed NEXT period
satisfaction = realized_quality / max(expected_quality, 0.01) - 1.0
satisfaction = np.clip(satisfaction, -1.0, 1.0)  # bound extreme ratios
```

`satisfaction_scaling` (calibrated free parameter) multiplies the `(1-rho)` term:

```python
trust_new = rho * trust_old + (1 - rho) * satisfaction_scaling * satisfaction_prev - shock
```

### 6.3 Shock Schedule

Populated from `ai_capability_curves.yaml` regulatory events and scenario overrides:

```python
shock_schedule = [
    {"period": 8, "target": "trust_ai", "magnitude": -0.30},  # AI scandal (bear)
]
```

### 6.4 Caveat for Extreme Scenarios

The γ_trust parameter calibrated to baseline (where trust barely moves) may produce
implausibly large demand shifts when multiplying a −0.30 scandal shock. The implementer
should add a **demand-shift cap**: if the trust shock causes any nest's predicted share
to move by more than 20 percentage points in a single period, log a warning and consider
capping the effective trust change. This is a guardrail, not a structural fix — the
fundamental issue is that calibrated scale parameters may not extrapolate well to extreme
scenarios.

---

## 7. Consolidation Module

**Reference:** Memo Section 9.

### 7.1 Sell/Stay Decision

```python
V_stay = npv_independent(ria, state, params) - succession_risk(ria)
V_sell = effective_multiple * revenue - integration_disutility

# Sell if V_sell > V_stay and consolidator has budget
```

### 7.2 Budget-Constrained Market Clearing

```python
eligible = [i for i in range(n_rias)
            if ria_retirement_urgency[i] > params.retirement_threshold
            and not ria_sold[i]]

# Sort by urgency (most urgent first)
eligible.sort(key=lambda i: -ria_retirement_urgency[i])

budget_remaining = state.consol_budget_remaining
for i in eligible:
    deal_size = effective_multiple(i, state, params) * ria_revenue(i, state)
    if deal_size <= budget_remaining:
        state = execute_deal(state, params, i, deal_size)
        budget_remaining -= deal_size
```

### 7.3 Endogenous Multiple Compression

```python
pipeline_vol = len(eligible)
budget_factor = min(1.0, budget_remaining / max(pipeline_vol * avg_deal_size, 1.0))
effective_mult = base_multiple * budget_factor
```

### 7.4 Post-Acquisition Attrition (New Mechanism)

**Problem addressed:** `retention_curves.yaml` was loaded but had no insertion point.

Each quarter, for every previously-acquired cohort:

```python
for cohort in state.acquired_cohort_list:
    quarters_since = state.period - cohort.acquisition_period
    if quarters_since < len(retention_curve):
        retention_rate = retention_curve[quarters_since]
    else:
        retention_rate = retention_curve[-1]  # terminal retention

    lost_clients = int(cohort.clients * (1 - retention_rate))
    cohort.clients -= lost_clients
    # lost_clients re-enter choice set as current_advisor = none
    state = release_clients(state, lost_clients)
```

This runs between market clearing (step 4) and consolidation (step 6) so that the
consolidator's pipeline evaluation can account for the attrition already happening
in previously-acquired books.

---

## 8. Research Data Integration

**Reference:** Memo Section 10.

### 8.1 File Inventory

| File | Arrival | Format | Records | Key Fields |
|------|---------|--------|---------|------------|
| `fee_benchmarks.parquet` | Day 3 | Parquet | ~50 rows | aum_band, provider_type, fee_bps_equivalent, percentile |
| `ai_capability_curves.yaml` | Day 5 | YAML | 4 tasks × 3 curves | current, y2, y5 per task per scenario |
| `consolidation_params.yaml` | Day 7 | YAML | ~20 fields | base_multiple, synergy, earnout, pipeline_trend |
| `retention_curves.yaml` | Day 7 | YAML | 8 quarters | retention_median, retention_low, retention_high |
| `conjoint_params.yaml` | Day 10 | YAML | 3 segments | beta_price, gamma_trust, intercepts, nesting sigmas |
| `ria_behavioral_params.yaml` | Day 10 | YAML | ~15 fields | adoption_propensity by size/level, reservation_multiple |

### 8.2 Loader Contract

```python
def load_research_data(data_dir: str, params: Params) -> Params:
    """Load all available research files, validate schemas, return updated Params.

    Missing files: use synthetic priors from config.yaml, log warning.
    Schema violations: raise ValueError with file name and field.
    """
```

Each file has a dedicated validator:

```python
def validate_fee_benchmarks(df: pd.DataFrame) -> None:
    assert "fee_bps_equivalent" in df.columns
    assert (df["fee_bps_equivalent"] > 0).all()
    assert set(df["percentile"].unique()) <= {10, 25, 50, 75, 90}
```

### 8.3 CRITICAL FIX: MaxDiff 10-Item to 4-Task Mapping

**Problem identified:** MaxDiff importance scores have 10 items but the simulation's
`TASKS` list has 4 entries: `["alloc", "tax", "estate", "behavioral"]`. The mapping
is unspecified.

**Fix:** Define an explicit mapping matrix:

```python
# MaxDiff items → TASKS mapping (rows: 10 MaxDiff items, cols: 4 tasks)
# Each row sums to 1.0 (item's importance distributed across tasks)
MAXDIFF_TO_TASKS = {
    "portfolio_performance":  {"alloc": 1.0, "tax": 0.0, "estate": 0.0, "behavioral": 0.0},
    "tax_optimization":       {"alloc": 0.0, "tax": 1.0, "estate": 0.0, "behavioral": 0.0},
    "estate_planning":        {"alloc": 0.0, "tax": 0.0, "estate": 1.0, "behavioral": 0.0},
    "behavioral_coaching":    {"alloc": 0.0, "tax": 0.0, "estate": 0.0, "behavioral": 1.0},
    "low_fees":               {"alloc": 0.0, "tax": 0.0, "estate": 0.0, "behavioral": 0.0},  # price, not task
    "digital_access":         {"alloc": 0.0, "tax": 0.0, "estate": 0.0, "behavioral": 0.0},  # channel, not task
    "human_access":           {"alloc": 0.0, "tax": 0.0, "estate": 0.0, "behavioral": 0.0},  # channel, not task
    "sec_regulation":         {"alloc": 0.0, "tax": 0.0, "estate": 0.0, "behavioral": 0.0},  # trust, not task
    "transparent_pricing":    {"alloc": 0.0, "tax": 0.0, "estate": 0.0, "behavioral": 0.0},  # price, not task
    "holistic_planning":      {"alloc": 0.25,"tax": 0.25,"estate": 0.25,"behavioral": 0.25},
}
```

Items that map to zero across all tasks (low_fees, digital_access, human_access,
sec_regulation, transparent_pricing) influence other model parameters instead:
- `low_fees` + `transparent_pricing` → weight the β_price sensitivity
- `digital_access` + `human_access` → inform the advisory model intercepts
- `sec_regulation` → inform γ_trust weight

The needs_vector for each household is computed by:
1. Draw MaxDiff importance scores per segment
2. Apply the mapping matrix to get 4-task raw weights
3. Normalize to sum to 1.0 (no Dirichlet — use ratio-scaled values directly)

**Rationale for dropping Dirichlet:** Dirichlet sampling discards absolute magnitude
information. A household that cares "a lot about everything" becomes indistinguishable
from one that cares "very little about everything" because Dirichlet draws always sum
to 1.0. Using ratio-scaled normalized values preserves the relative structure from
MaxDiff without adding uninformative noise.

### 8.4 AI Capability Curve Interpolation

```python
def interpolate_ai_quality(task: str, quarter: int, scenario: str,
                           curves: dict) -> float:
    """Logistic interpolation between current, y2, y5 waypoints."""
    current = curves[task]["current"] / 100.0
    y2 = curves[task]["curves"][scenario]["y2"] / 100.0
    y5 = curves[task]["curves"][scenario]["y5"] / 100.0

    # Fit logistic through (0, current), (8, y2), (20, y5)
    # Use scipy.optimize.curve_fit with logistic form
    # Cache the fitted parameters per (task, scenario) tuple
    return logistic(quarter, *fitted_params)
```

Quality delivered after regulatory friction:
```python
q_delivered = q_ai[task] * (1.0 - reg_friction)
```

---

## 9. Calibration Architecture

**Reference:** Memo Section 11.

### 9.1 Moment Targets

| Moment | Target | Source | Tolerance | Weight |
|--------|--------|--------|-----------|--------|
| RIA penetration | 0.175 | Cerulli | ±0.03 | 2.0 |
| AI/robo adoption | 0.10 | Backend Benchmarking | ±0.02 | 2.0 |
| No-advisor share | 0.60 | SCF | ±0.05 | 1.0 |
| Median RIA fee | 80 bps | fee_benchmarks | ±5 bps | 2.0 |
| AI monthly price | $30 | fee_benchmarks | ±$10 | 1.0 |
| Annual churn | 0.04 | Industry | ±0.01 | 1.5 |
| Acquisition multiple | from data | consolidation_params | ±0.3x | 1.0 |
| DCE predicted shares | from data | conjoint_params | ±0.03 | 2.0 |

### 9.2 Free Parameters by Phase

| Phase | Free Parameters | Source for Locked Params |
|-------|----------------|------------------------|
| Before Day 10 | β_price, γ_trust, α_value, sc_base, σ_nests, ρ, satisfaction_scaling | synthetic priors |
| After Day 10 | ρ, satisfaction_scaling | conjoint locks β, γ, σ; fee_benchmarks locks sc_base |

**Important distinction:** Survey-estimated parameters (β, γ, σ from conjoint) are
*structural* taste parameters — safe to hold fixed across scenarios. Optimizer-fitted
parameters (ρ, satisfaction_scaling) are reduced-form absorbers of model misspecification
— they may not be invariant to large scenario changes. Document this distinction for
the client.

### 9.3 Loss Function

```python
def calibration_loss(theta: np.ndarray, params: Params) -> float:
    """Weighted sum of squared normalized deviations."""
    params_trial = inject_free_params(params, theta)
    state = run_baseline(params_trial)
    moments = compute_moments(state)

    loss = 0.0
    for name, target in params.calibration_targets.items():
        sim_val = moments[name]
        deviation = (sim_val - target["value"]) / target["tolerance"]
        loss += target["weight"] * deviation ** 2

    return loss
```

Optimizer: `scipy.optimize.minimize(calibration_loss, x0, method="Nelder-Mead",
options={"maxiter": 200, "xatol": 0.01})`

### 9.4 Calibration Convergence Diagnostics

After calibration completes, output:
- Final loss value
- Per-moment: simulated value, target, deviation in tolerance units
- Number of optimizer iterations
- Whether optimizer converged (fun < threshold) or hit maxiter

If any moment exceeds 2× its tolerance, log a warning. If the optimizer hits maxiter
without convergence, log an error and suggest increasing maxiter or loosening tolerances.

---

## 10. Output Architecture

**Reference:** Memo Section 12.

### 10.1 Output Files

| File | Granularity | Key Columns |
|------|------------|-------------|
| `timeseries.parquet` | scenario × period | market shares, fees, profits, consolidation metrics |
| `by_segment.parquet` | scenario × period × segment | household-side cuts by persona/wealth/age |
| `by_ria_cohort.parquet` | scenario × period × cohort | **NEW:** supply-side cuts by RIA size/AI level/platform status |
| `scenario_comparison.parquet` | scenario × metric | terminal values, deltas from baseline |
| `diagnostics.parquet` | scenario × period | convergence iterations, residuals, fallback flags |
| `calibration_report.json` | single | loss, per-moment fit, optimizer status |

### 10.2 NEW: Supply-Side Output (`by_ria_cohort.parquet`)

**Problem addressed:** The memo only has household-side segmentation. A PE analyst needs
per-RIA economics.

```
Columns:
  scenario_id: str
  period: int
  cohort: str          # e.g., "small_no_ai", "mid_ai_level1", "large_platform"
  cohort_type: str     # "size_bucket" | "ai_level" | "platform_status"
  n_rias: int
  mean_revenue: float
  mean_profit: float
  mean_fee_bps: float
  mean_clients: int
  pct_subscription: float
  pct_sold: float
```

Cohort definitions:
- **By size:** small (<$250M AUM), mid ($250M–$1B), large (>$1B)
- **By AI level:** no_ai (level 0), basic_ai (level 1), advanced_ai (level 2)
- **By platform status:** on_platform, off_platform

### 10.3 ENHANCED: Scenario Comparison Terminal Metrics

Add these consolidation and platform metrics to `scenario_comparison.parquet`:

```
# Consolidation metrics
cumulative_deals: int
avg_effective_multiple: float
total_capital_deployed: float
budget_utilization_rate: float       # total_deployed / total_budget_available

# Platform metrics
terminal_platform_adoption: float   # pct of active RIAs on platform
terminal_platform_moat: float
terminal_take_rate_revenue: float

# Post-acquisition
terminal_retained_client_pct: float  # across all acquired cohorts
```

---

## 11. Scenario Grid

**Reference:** Memo Section 13.

### 11.1 Scenario Count: 45

| Category | Count | Description |
|----------|-------|-------------|
| Named | 4 | baseline, bull, bear, AI stall |
| Tornado | 14 | 7 axes × 2 directions |
| Core grid | 27 | 3 × 3 × 3 (AI speed × Regulation × Trust) |
| **Total** | **45** | |

### 11.2 CRITICAL FIX: AI Stall Scenario Definition

**Problem identified:** The memo mentions 4 named scenarios but only defines 3.

**Definition:**

```yaml
ai_stall:
  ai_curve: slow                     # same as bear
  reg_friction: 0.15                 # baseline (differs from bear's 0.30)
  shocks: none                       # no scandal (differs from bear's ai_scandal_q8)
  adoption_level: low                # cautious RIA adoption
  fee_pressure: stable               # no compression
  consolidator_budget_qtr: 125000000 # baseline budget
  commoditization_rate: 0.01         # slower than baseline 0.02
```

**Rationale:** AI Stall differs from Bear in that regulation and trust are at baseline
levels — the problem is purely that AI capabilities plateau. This isolates the
"AI doesn't deliver" thesis from the "regulatory backlash" thesis.

### 11.3 Tornado Analysis

Each tornado arm perturbs one axis from baseline:

| Axis | Low | High |
|------|-----|------|
| AI capability | slow curve | fast curve |
| Regulation | reg_friction = 0.05 | reg_friction = 0.30 |
| Trust shocks | none | ai_scandal_q8 |
| RIA AI adoption | cautious | aggressive |
| Fee pressure | stable | compressing |
| Consolidator budget | $50M/qtr | $200M/qtr |
| Platform commoditization | rate = 0.01 | rate = 0.10 |

### 11.4 Tornado Sensitivity Caveat

Tornado sensitivities are partial derivatives evaluated at the baseline-calibrated
parameter point. Because calibrated parameters (ρ, satisfaction_scaling) were fitted
to the baseline world, the tornado arms use demand parameters that are optimal for
baseline, not for the perturbed world. This means tornado magnitudes may understate
true sensitivities because the calibrated tuning absorbs some variation.

**Mitigation options (ranked by effort):**
1. **(Low effort)** Document the caveat in output notebooks
2. **(Medium effort)** Re-run lightweight calibration (only ρ, satisfaction_scaling) per tornado arm
3. **(High effort)** Full re-calibration per scenario (not recommended for MVP)

Recommend option 2 for the final delivery.

---

## 12. Params Dataclass — Full Field Inventory

All 87+ fields organized by module:

```python
@dataclasses.dataclass(frozen=True)
class Params:
    # ── Simulation control ──
    n_periods: int = 20
    burn_in: int = 4
    seed: int = 42
    n_households: int = 2000
    n_rias: int = 25
    n_ai_providers: int = 2
    time_step: str = "quarterly"

    # ── Equilibrium ──
    max_inner_iterations: int = 15
    convergence_epsilon: float = 0.005
    damping_factor: float = 0.5

    # ── Demand: nesting ──
    sigma_outside: float = 1.0
    sigma_human_touch: float = 0.65
    sigma_digital_first: float = 0.72

    # ── Demand: taste parameters ──
    alpha_value_dist: dict = ...      # lognormal(mu=0, sigma=0.3)
    beta_price_dist: dict = ...       # lognormal(mu=-1.0, sigma=0.3)
    gamma_trust_dist: dict = ...      # normal(mu=0.5, sigma=0.15)
    sc_base_dist: dict = ...          # uniform(2000, 8000)
    tenure_bonus: float = 200.0

    # ── Demand: price normalization ──
    price_floor: float = 0.0
    price_ceiling: float = 15000.0    # updated from fee_benchmarks

    # ── Demand: intercepts (per segment, per advisory model) ──
    advisory_intercepts: dict = ...   # from conjoint_params.yaml

    # ── Supply: RIA ──
    fee_grid: list = ...              # [30, 40, 50, 60, 70, 80, 90, 100]
    pricing_models: list = ...        # ["aum", "subscription", "hybrid"]
    ai_integration_cost: dict = ...   # {0_to_1: 15000, 1_to_2: 40000}
    ai_ongoing_cost: dict = ...       # {0: 0, 1: 1500, 2: 4000}
    ai_capacity_mult: dict = ...      # {0: 1.0, 1: 1.3, 2: 1.8}

    # ── Supply: AI provider ──
    ai_price_grid: list = ...         # [10, 20, 30, 40, 50, 75, 100]
    compliance_grid: list = ...       # [0, 5000, 15000, 30000]
    ai_marginal_cost: float = 5.0

    # ── Supply: Platform ──
    take_rate_grid: list = ...        # [5, 10, 15, 20, 25, 30]
    investment_grid: list = ...       # [0, 50000, 100000, 200000]
    initial_moat: float = 0.7
    commoditization_rate: float = 0.02
    moat_investment_effect: float = 0.001
    network_strength: float = 0.05
    support_cost_fixed: float = 100000.0
    support_cost_per_ria: float = 2000.0
    support_cost_per_aum_bps: float = 0.5

    # ── Trust ──
    persistence_rho: float = 0.85
    satisfaction_scaling: float = 1.0
    shock_schedule: list = ...        # list of {period, target, magnitude}

    # ── Consolidation ──
    retirement_threshold: float = 0.3
    discount_factor: float = 0.97
    base_multiple: float = 6.0       # updated from consolidation_params
    synergy_cost_savings: float = 0.15
    synergy_cross_sell: float = 0.05
    earnout_upfront_pct: float = 0.60
    earnout_quarters: int = 8
    consolidator_budget_qtr: float = 125_000_000.0

    # ── Retention (post-acquisition) ──
    retention_curve: list = ...       # from retention_curves.yaml

    # ── Population ──
    wealth_mu: float = 12.5
    wealth_sigma: float = 0.8
    wealth_pareto_alpha: float = 1.5
    wealth_pareto_threshold: float = 2_000_000.0
    age_mu: float = 52.0
    age_sigma: float = 12.0
    age_low: float = 28.0
    age_high: float = 80.0

    # ── AI capability curves ──
    ai_curves: dict = ...             # from ai_capability_curves.yaml
    ai_curve_scenario: str = "base"

    # ── Regulation ──
    reg_friction: float = 0.15
    regulatory_events: list = ...     # from ai_capability_curves.yaml

    # ── Calibration ──
    calibration_targets: dict = ...
    calibration_moment_weights: dict = ...
    calibration_maxiter: int = 200

    # ── Research data ──
    research_data_dir: str = "research_data/"
    conjoint_segments: dict = ...     # from conjoint_params.yaml
    ria_behavioral: dict = ...        # from ria_behavioral_params.yaml
    maxdiff_to_tasks: dict = ...      # mapping matrix (Section 8.3)

    # ── Scenario overrides ──
    scenario_id: str = "baseline"
    scenario_overrides: dict = ...    # any field above can be overridden
```

---

## 13. Numerical Stability

### 13.1 Logit Overflow Guard

```python
def safe_exp(x: np.ndarray, max_val: float = 500.0) -> np.ndarray:
    """Clamp before exp to prevent inf."""
    return np.exp(np.clip(x, -max_val, max_val))
```

### 13.2 Log-Sum-Exp for Inclusive Values

```python
def logsumexp(x: np.ndarray, axis: int) -> np.ndarray:
    """Numerically stable log-sum-exp."""
    x_max = np.max(x, axis=axis, keepdims=True)
    return x_max.squeeze(axis) + np.log(np.sum(np.exp(x - x_max), axis=axis) + 1e-30)
```

### 13.3 Zero-Share Guard

If any nest's probability mass falls below 1e-10, redistribute 1e-6 uniformly across
nests. This prevents log(0) in inclusive value computations while having negligible
effect on results.

### 13.4 Profit Floor

RIA profit is floored at `−fixed_cost` (cannot lose more than fixed costs in a quarter).
This prevents optimizer-driven strategies that produce astronomically negative profits.

---

## 14. Reproducibility

### 14.1 Seeding Protocol

```python
# Master seed from config
master_rng = np.random.default_rng(params.seed)

# Per-scenario seeds derived deterministically
scenario_seed = master_rng.integers(0, 2**31)
scenario_rng = np.random.default_rng(scenario_seed)

# RNG passed through MarketState, used for all stochastic operations
```

### 14.2 Determinism Test

`test_determinism`: Run same scenario twice with same seed. Assert bit-identical
output DataFrames. This catches hidden statefulness (e.g., global random state,
dict iteration order, set operations).

### 14.3 State Serialization

```python
def save_state(state: MarketState, path: str) -> None:
    """Pickle full state including RNG for checkpoint/restart."""
    with open(path, "wb") as f:
        pickle.dump(state, f)
```

---

## 15. Memory Budget

| Config | HH | RIAs | Arrays | Est. Memory |
|--------|-----|------|--------|-------------|
| Dev | 500 | 10 | ~20 × 500 float64 | < 1 MB |
| Standard | 2,000 | 25 | ~20 × 2,000 float64 | < 5 MB |
| Production | 10,000 | 50 | ~20 × 10,000 float64 | < 25 MB |
| Utility matrix (prod) | 10,000 × 52 | — | 1 matrix | ~4 MB |

No scenario requires more than 50 MB. Output DataFrames for 45 scenarios × 20 periods
are ~10 MB total. Well within single-machine memory.

---

## 16. Runtime Targets

| Config | Target | Strategy if Missed |
|--------|--------|--------------------|
| Dev (500 HH, 10 RIA, 8 qtr) | < 5 sec | Reduce fee_grid |
| Standard (2K HH, 25 RIA, 20 qtr) | < 60 sec | Vectorize demand |
| Production (10K HH, 50 RIA, 20 qtr) | < 10 min | Profile, reduce grid |
| Full grid (45 scenarios, standard) | < 45 min | Parallelize scenarios |

**Optimization priority:** Vectorize the demand computation first (it's O(n_hh × n_options)
and runs inside the inner loop). Everything else is secondary.

---

## 17. Module Inventory and Build Order

| # | Module | Day | Dependencies | Test File |
|---|--------|-----|-------------|-----------|
| 1 | `entities.py` | 1 | — | `test_entities.py` |
| 2 | `persona.py` | 1 | entities | `test_entities.py` |
| 3 | `demand.py` | 2 | entities | `test_demand.py` |
| 4 | `supply.py` | 3 | entities, demand | `test_supply.py` |
| 5 | `equilibrium.py` | 3 | supply, demand | `test_equilibrium.py` |
| 6 | `trust.py` | 4 | entities | `test_trust.py` |
| 7 | `consolidation.py` | 4 | entities | `test_consolidation.py` |
| 8 | `simulation.py` | 5 | all above | `test_integration.py` |
| 9 | `research_loader.py` | 5 | entities | `test_research_loader.py` |
| 10 | `calibration.py` | 6 | simulation | `test_calibration.py` |
| 11 | `outputs.py` | 6 | simulation | `test_integration.py` |

**Gate 1 (Day 7):** Modules 1–8 complete, all unit tests pass, baseline runs with synthetic priors.
**Gate 2 (Day 10):** Module 9 complete, research data integrated, re-calibration converges.
**Gate 3 (Day 18):** Full 45-scenario grid complete, notebook renders.
**Final delivery (Day 21):** Documentation, code review, client walkthrough.

---

## 18. Test Suite Summary

### 18.1 Unit Tests (Gate 1)

| Test | Assertion |
|------|-----------|
| `test_demand_monotonicity` | +20 bps fee → RIA share decreases |
| `test_switching_cost_reduces_churn` | 2× SC → churn decreases |
| `test_ai_progress_increases_share` | 2× Q_ai growth → AI share at T=20 increases |
| `test_hybrid_positive_share` | hybrid quality > 0 → hybrid share > 0 |
| `test_trust_shock_dips_adoption` | trust_ai −0.3 at t=8 → AI dips t=9–10 |
| `test_free_ai_not_100pct` | AI price=0 → AI share up but < 100% (switching costs, trust) |
| `test_capacity_constraint` | RIA at 50% capacity → excess to AI/none |
| `test_ai_ratchet` | ai_level can only increase |
| `test_consolidation_budget_zero` | budget=0 → no deals |
| `test_platform_moat_zero` | moat=0 → platform adoption < baseline |
| `test_convergence_logging` | every period logs iteration count + residual |
| `test_determinism` | same seed → bit-identical output |
| `test_price_normalization` | normalized price ∈ [0, 1] for all fee levels |
| `test_retention_attrition` | acquired cohort loses clients per retention curve |

### 18.2 Integration Tests (Gate 2)

| Test | Assertion |
|------|-----------|
| `test_baseline_runs` | 20-quarter baseline completes without error |
| `test_moments_in_tolerance` | all calibrated moments within tolerance |
| `test_research_file_loading` | all 6 files load + validate |
| `test_parameter_swap` | conjoint β replaces synthetic → runs without crash |
| `test_runtime` | 2K HH, 25 RIA, 20 qtr < 60 sec |

### 18.3 Stress Tests (Gate 3)

| Test | Assertion |
|------|-----------|
| Extreme trust | all trust=0 or all trust=1 → no crash, plausible output |
| Zero switching cost | SC=0 → higher churn, no crash |
| Minimal market | 1 RIA, 1 household → valid output |
| Scale test | 10K HH, 50 RIA, 20 qtr < 10 min |

---

## 19. Known Risks and Mitigations

| # | Risk | Severity | Mitigation |
|---|------|----------|------------|
| 1 | Conjoint price coding unknown until Day 10 | High | Implement min-max normalization (Section 3.3) as default; swap to exact inverse coding when conjoint docs arrive |
| 2 | Calibration non-convergence | High | Multiple Nelder-Mead restarts from perturbed x0; fallback to Latin hypercube search |
| 3 | Equilibrium non-convergence in extreme scenarios | Medium | Time-averaged fallback (Section 5.1); diagnostics parquet flags affected periods |
| 4 | Logit share degeneracy at extreme AI quality | Medium | Demand-shift cap (Section 6.4); safe_exp guard (Section 13.1) |
| 5 | Research data delayed past gate dates | Medium | Synthetic priors always available; all mechanisms work without research data |
| 6 | Runtime exceeds targets | Low | Vectorization strategy defined; dev config for fast iteration |

---

## 20. Open Design Questions for Client

These questions should be resolved before or during implementation:

1. **Conjoint price coding scheme:** Was the price variable in the DCE coded as
   0–1 normalized, categorical levels, or raw dollars? This determines the correct
   inverse mapping for β_price.

2. **Alpha (value sensitivity) from conjoint:** Does the conjoint analysis produce
   a coefficient for the quality/value attribute? If so, it should be used for α.
   If not, α will be calibrated as a free parameter.

3. **Post-acquisition attrition scope:** Should clients lost from acquired books
   re-enter the full choice set (including other RIAs, AI providers) or only become
   "no advisor" households? The current design assumes full re-entry.

4. **Tornado re-calibration:** Should each tornado arm re-calibrate ρ and
   satisfaction_scaling, or use baseline-calibrated values with a documented caveat?
   Option 2 is cheaper; Option 1 is more defensible.

5. **Supply-side output granularity:** Is the proposed 3-cohort breakdown
   (size × AI level × platform status) sufficient, or does the PE team need
   individual RIA-level output?

---

*Document generated from 3 rounds of architect/devil's-advocate deliberation.
Each round's full transcript is available in the session artifacts.*
