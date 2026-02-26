# Wealth Advisory Market Simulator

A computational game-theory + agent-based simulation framework to analyze how AI-first advisory tools may impact:

- **Displacement** of human RIAs in the mass affluent segment  
- **Fee compression** and pricing model migration (AUM bps → subscription/mixed)  
- **Sell vs stay** dynamics for RIA owners (consolidation pipeline, endogenous multiples)  
- **Platform economics** (two-sided platform scaling + explicit AI-driven commoditization)

This repo is designed to be “coding-agent friendly”: modular, configuration-driven, reproducible, and instrumented with convergence diagnostics and a strict output contract.

---

## What this repo is (and isn’t)

### ✅ What it is
- A **single integrated simulator** with toggles for modules (adoption, pricing, consolidation, platform).
- Uses **computational game theory** (iterative best response) with:
  - damping/inertia
  - cycle detection
  - ε-equilibrium diagnostics
  - fallbacks (fictitious play averaging / time-averaged strategies)
- Demand is **nested logit** (minimum) to avoid IIA artifacts.
- Trust dynamics are **bounded** and update via **prediction-error**, not self-reinforcing loops.
- RIA AI adoption is **path dependent** (irreversible levels + sunk upgrade costs).
- Consolidation is **population + matching market**, not per-RIA isolated decisions.
- Platform “moat” and “commoditization” are **explicit state transitions**, not hand-wavy narratives.
- Outputs are **standardized DataFrames** saved to disk (CSV/Parquet) with scenario metadata.

### ❌ What it isn’t
- A closed-form equilibrium model.
- A single “true forecast.” This is a **scenario engine**: outputs are conditional on assumptions + calibration targets.
- A high-frequency micro-simulator of real households. MVP uses **weighted persona-types** for tractability.

---

## Core concepts (quick mental model)

### Time
- **Quarterly periods** are the default (recommended for runtime sanity).
- Typical horizon: **12–20 periods** (3–5 years).

### Demand
Households are represented as **persona-types** with weights.
- Each period, personas choose among:
  - `NoAdvice`
  - `HumanTouch` (human RIAs + hybrid RIAs)
  - `DigitalFirst` (AI-only providers)
- Choice is modeled via **nested logit**, so new AI entrants primarily cannibalize other digital-first options.

### Supply & equilibrium
Each period solves for an approximate equilibrium in firm strategies:
- RIAs choose pricing and (optionally) service mix; AI adoption is path dependent.
- AI providers choose price and compliance/trust investment.
- Platform chooses pricing (take-rate/subscription) and feature investment.
- Consolidator offers emerge endogenously from **pipeline vs capacity** constraints.

Equilibrium is computed via **damped best response** and is not assumed to always converge. We record diagnostics and use fallbacks when needed.

---
