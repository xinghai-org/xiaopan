# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a **mathematical modeling competition** project — the 2026 16th MathorCup Mathematical Application Challenge, Problem D: **Multi-Scenario, Multi-Objective Cargo Transportation Packing Strategy Optimization** (多场景、多目标货物运输装箱策略优化).

The project involves building 3D bin packing optimization models for real-world logistics scenarios and designing solution algorithms.

## Repository Structure

This repository is **not a software application** — it contains competition problem documents and data. Any code developed will be for solving the optimization problem.

| File | Description |
|------|-------------|
| `timu.md` | Competition problem statement (text version) |
| `2026年第十六届MathorCup数学应用挑战赛题目—D题.pdf` | Original problem statement PDF |
| `附件1.docx` | Attachment 1 — vehicle parameters and cargo data |
| `附件2：验证数据集.xlsx` | Attachment 2 — validation dataset with 15+ vehicle types |
| `xiaopan.code-workspace` | Empty VS Code workspace config |

## Problem Summary

Build 3D bin packing models for two scenarios:

**Problem 1 — Single-Vehicle Optimization:**
- Use vehicle type 1 (420×210×220 cm, 6000 kg, 450 yuan/trip) or type 2 (680×245×250 cm, 10000 kg, 700 yuan/trip) separately
- Maximize fill rate and load rate per vehicle
- Also: minimize total vehicles used to ship all cargo

**Problem 2 — Multi-Vehicle Optimization:**
- Use both vehicle types simultaneously
- Objective (a): minimize total vehicles
- Objective (b): minimize total cost

**Cargo:** 5 types (G1–G5), 3000 total items:
- G1: Standard 60×40×30 cm, 12 kg, 800 units
- G2: Standard 50×35×25 cm, 8 kg, 1000 units
- G3: Fragile 70×50×40 cm, 15 kg, 300 units (no stacking)
- G4: Directional 80×60×50 cm, 25 kg, 400 units (fixed orientation)
- G5: Directional 40×40×60 cm, 18 kg, 500 units (fixed orientation)

**Constraints:**
- Orthogonal placement only (edges parallel to container edges)
- Fragile items: single-layer only, no stacking
- Directional items: fixed orientation only
- Load-bearing: max 500 kg/m² on lower items
- Stability: height ≤ container height, 3 cm clearance at top
- Directional items: upper item center of gravity must not exceed lower item projection

## Development Guidance

This project will likely require:
- **Python** for optimization modeling and algorithm development
- **Integer/Mixed-Integer Programming** (MILP) solvers (e.g., Gurobi, OR-Tools, PuLP)
- **Heuristic/metaheuristic algorithms** (genetic algorithms, simulated annealing, etc.) for the NP-hard 3D bin packing problem
- **Data processing** with pandas for cargo/vehicle data
- **Visualization** for装箱方案 (packing plans) showing item coordinates and orientations

Output should include per-item placement coordinates (origin at container right-rear-bottom), orientation, spatial utilization rate, and weight utilization rate.
