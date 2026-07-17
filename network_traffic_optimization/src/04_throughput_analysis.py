"""
04_throughput_analysis.py
=========================
Finds the point of maximum network efficiency using Calculus.

  Throughput vs Load function (M/M/1 queue inspired):
      T(x) = x * exp(-x / C)   where C = network capacity (Mbps)

  Steps:
    1. Define T(x) symbolically with SymPy
    2. Compute T'(x)  — 1st derivative  (rate of change)
    3. Compute T''(x) — 2nd derivative  (concavity / inflection)
    4. Solve T'(x) = 0  → critical point = maximum efficiency load
    5. Confirm maximum using 2nd derivative test
    6. Plot T(x), T'(x), T''(x) together
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sympy import (symbols, exp, diff, solve, simplify,
                   latex, lambdify, Rational, pprint)
import os

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# 1. Symbolic Setup
# ─────────────────────────────────────────────────────────────────────────────
x, C = symbols("x C", positive=True)

# Network capacity constant
C_val = 100   # Mbps

# Throughput function: T(x) = x * e^(-x/C)
T = x * exp(-x / C)

print("=" * 60)
print("   THROUGHPUT vs LOAD — DERIVATIVE ANALYSIS")
print("=" * 60)
print(f"\n  Network Capacity C = {C_val} Mbps\n")
print("  T(x)  =  x · e^(−x/C)")
print()

# ─────────────────────────────────────────────────────────────────────────────
# 2. First Derivative  T'(x)
# ─────────────────────────────────────────────────────────────────────────────
T_prime = diff(T, x)
T_prime_simplified = simplify(T_prime)

print("  ── First Derivative T'(x) ──")
print("  T'(x) = ", end="")
pprint(T_prime_simplified, use_unicode=True)
print()

# ─────────────────────────────────────────────────────────────────────────────
# 3. Second Derivative  T''(x)
# ─────────────────────────────────────────────────────────────────────────────
T_double_prime = diff(T_prime, x)
T_double_prime_simplified = simplify(T_double_prime)

print("  ── Second Derivative T''(x) ──")
print("  T''(x) = ", end="")
pprint(T_double_prime_simplified, use_unicode=True)
print()

# ─────────────────────────────────────────────────────────────────────────────
# 4. Critical Point: Solve T'(x) = 0
# ─────────────────────────────────────────────────────────────────────────────
critical_points = solve(T_prime, x)

print("  ── Critical Points (T'(x) = 0) ──")
for cp in critical_points:
    cp_val = float(cp.subs(C, C_val))
    T_val  = float(T.subs([(x, cp_val), (C, C_val)]))
    print(f"    x* = {cp}  →  x* = {cp_val:.2f} Mbps")
    print(f"    T(x*) = {T_val:.4f} Mbps  ← Maximum Throughput")
print()

x_star = float(critical_points[0].subs(C, C_val))
T_star = float(T.subs([(x, x_star), (C, C_val)]))

# ─────────────────────────────────────────────────────────────────────────────
# 5. Second Derivative Test
# ─────────────────────────────────────────────────────────────────────────────
T_pp_at_star = float(T_double_prime.subs([(x, x_star), (C, C_val)]))
print("  ── 2nd Derivative Test ──")
print(f"    T''(x*) = {T_pp_at_star:.6f}")
if T_pp_at_star < 0:
    print("    T''(x*) < 0  →  x* is a LOCAL MAXIMUM ✓")
    print(f"    Maximum efficiency at load = {x_star:.2f} Mbps")
    print(f"    Peak throughput            = {T_star:.4f} Mbps")
else:
    print("    T''(x*) > 0  →  x* is a local minimum")
print()

# ─────────────────────────────────────────────────────────────────────────────
# 6. Inflection Point: Solve T''(x) = 0
# ─────────────────────────────────────────────────────────────────────────────
inflection_pts = solve(T_double_prime, x)
print("  ── Inflection Point (T''(x) = 0) ──")
for ip in inflection_pts:
    ip_val = float(ip.subs(C, C_val))
    print(f"    x_inf = {ip}  →  {ip_val:.2f} Mbps")
    print(f"    Beyond this load, throughput degrades at an accelerating rate.")
print()

x_inf = float(inflection_pts[0].subs(C, C_val)) if inflection_pts else 200

# ─────────────────────────────────────────────────────────────────────────────
# 7. Numerical evaluation & Plot
# ─────────────────────────────────────────────────────────────────────────────
T_func   = lambdify(x, T.subs(C, C_val),               "numpy")
Tp_func  = lambdify(x, T_prime.subs(C, C_val),          "numpy")
Tpp_func = lambdify(x, T_double_prime.subs(C, C_val),   "numpy")

x_arr = np.linspace(0.01, 300, 1000)

fig = plt.figure(figsize=(15, 10))
fig.suptitle("Network Throughput Analysis — Derivatives & Maximum Efficiency",
             fontsize=14, fontweight="bold")
gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)

# ── Panel A: T(x) ────────────────────────────────────────────────────────────
ax1 = fig.add_subplot(gs[0, :])
ax1.plot(x_arr, T_func(x_arr), color="#2196F3", linewidth=2.5, label="T(x) = x·e^(−x/C)")
ax1.axvline(x_star, color="red",    linestyle="--", linewidth=1.5, label=f"Max @ x*={x_star:.0f} Mbps")
ax1.axvline(x_inf,  color="orange", linestyle="--", linewidth=1.5, label=f"Inflection @ x={x_inf:.0f} Mbps")
ax1.scatter([x_star], [T_star], color="red",    s=120, zorder=5)
ax1.scatter([x_inf],  [T_func(x_inf)], color="orange", s=100, zorder=5)
ax1.fill_between(x_arr, T_func(x_arr), where=(x_arr <= x_star),
                 alpha=0.15, color="green", label="Efficient region")
ax1.fill_between(x_arr, T_func(x_arr), where=(x_arr > x_star),
                 alpha=0.10, color="red",   label="Congestion region")
ax1.set_xlabel("Network Load  x  (Mbps)")
ax1.set_ylabel("Throughput  T(x)  (Mbps)")
ax1.set_title("Throughput vs Load")
ax1.legend(loc="upper right")
ax1.grid(alpha=0.3)
ax1.set_xlim(0, 300)
ax1.set_ylim(bottom=0)
ax1.annotate(f"Peak T = {T_star:.2f} Mbps\nat x* = {x_star:.0f} Mbps",
             xy=(x_star, T_star), xytext=(x_star + 25, T_star * 0.9),
             arrowprops=dict(arrowstyle="->", color="red"),
             fontsize=10, color="red")

# ── Panel B: T'(x) ───────────────────────────────────────────────────────────
ax2 = fig.add_subplot(gs[1, 0])
tp_arr = Tp_func(x_arr)
ax2.plot(x_arr, tp_arr, color="#4CAF50", linewidth=2, label="T'(x)")
ax2.axhline(0, color="black", linewidth=0.8, linestyle="-")
ax2.axvline(x_star, color="red", linestyle="--", linewidth=1.5, label=f"T'(x*)=0 @ x={x_star:.0f}")
ax2.scatter([x_star], [0], color="red", s=100, zorder=5)
ax2.set_xlabel("Load  x  (Mbps)")
ax2.set_ylabel("T'(x)")
ax2.set_title("First Derivative  (Rate of Change)")
ax2.legend()
ax2.grid(alpha=0.3)
ax2.set_xlim(0, 300)

# ── Panel C: T''(x) ──────────────────────────────────────────────────────────
ax3 = fig.add_subplot(gs[1, 1])
tpp_arr = Tpp_func(x_arr)
ax3.plot(x_arr, tpp_arr, color="#FF5722", linewidth=2, label="T''(x)")
ax3.axhline(0, color="black", linewidth=0.8, linestyle="-")
ax3.axvline(x_inf, color="orange", linestyle="--", linewidth=1.5,
            label=f"Inflection @ x={x_inf:.0f}")
ax3.axvline(x_star, color="red", linestyle="--", linewidth=1.2, alpha=0.5, label=f"x*={x_star:.0f}")
ax3.scatter([x_inf], [0], color="orange", s=100, zorder=5)
ax3.set_xlabel("Load  x  (Mbps)")
ax3.set_ylabel("T''(x)")
ax3.set_title("Second Derivative  (Concavity)")
ax3.legend()
ax3.grid(alpha=0.3)
ax3.set_xlim(0, 300)

out_path = os.path.join(OUT_DIR, "throughput_plot.png")
plt.savefig(out_path, dpi=150, bbox_inches="tight")
plt.close()

print(f"[✓] Plot saved → {out_path}")
print()
print("=" * 60)
print("  SUMMARY")
print("=" * 60)
print(f"  Function   : T(x) = x · e^(−x/{C_val})")
print(f"  T'(x)      : (1 − x/{C_val}) · e^(−x/{C_val})")
print(f"  T''(x)     : (x/{C_val} − 2)/{C_val} · e^(−x/{C_val})")
print(f"  Max Eff.   : x* = {x_star:.2f} Mbps  →  T(x*) = {T_star:.4f} Mbps")
print(f"  Inflection : x  = {x_inf:.2f} Mbps  (congestion kicks in here)")
print()
print("  Interpretation:")
print("    • For load < 100 Mbps : T'(x) > 0 → throughput still rising")
print("    • At load = 100 Mbps  : T'(x) = 0 → peak efficiency")
print("    • For load > 100 Mbps : T'(x) < 0 → congestion, throughput drops")
print("    • T''(x) < 0 at x*   : confirms it is a true maximum")
print()
print("  All analysis complete! Check outputs/ folder for plots.")
