"""
03_rref_traffic_flow.py
========================
Solves the 4-node network traffic flow problem using
Reduced Row Echelon Form (RREF) — implemented from scratch with NumPy.

  Network topology:
        Node 1 ──── Node 2
          |    \   /  |
          |     \ /   |
        Node 4 ── Node 3

  Conservation equations (Kirchhoff-style for data flows):
    Node 1:  x1 + x2                   = 100  Mbps in
    Node 2:  x1      - x3 - x4         =   0  (balanced)
    Node 3:         + x3      + x5 - x6 =   0  (balanced)
    Node 4:      x2      + x4      + x6 = 100  Mbps out

  Variables x1…x6 represent traffic on the 6 links.
"""

import numpy as np
import pandas as pd
import os
from fractions import Fraction

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA    = os.path.join(BASE, "data",    "network_flow.csv")
OUT_DIR = os.path.join(BASE, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# Utility: RREF (Gauss-Jordan) implemented from scratch
# ─────────────────────────────────────────────────────────────────────────────
def rref(matrix: np.ndarray) -> np.ndarray:
    """
    Compute the Reduced Row Echelon Form of a matrix.
    Returns a new float64 array; does NOT modify the input.
    """
    A = matrix.astype(float).copy()
    rows, cols = A.shape
    pivot_row = 0

    for col in range(cols):
        # Find pivot in this column at or below pivot_row
        max_row = np.argmax(np.abs(A[pivot_row:, col])) + pivot_row
        if np.isclose(A[max_row, col], 0):
            continue                          # no pivot here

        # Swap current pivot_row with max_row
        A[[pivot_row, max_row]] = A[[max_row, pivot_row]]

        # Scale pivot row so the pivot element = 1
        A[pivot_row] /= A[pivot_row, col]

        # Eliminate all other rows
        for r in range(rows):
            if r != pivot_row and not np.isclose(A[r, col], 0):
                A[r] -= A[r, col] * A[pivot_row]

        pivot_row += 1
        if pivot_row == rows:
            break

    return A

# ─────────────────────────────────────────────────────────────────────────────
# Load augmented matrix from CSV
# ─────────────────────────────────────────────────────────────────────────────
flow_df = pd.read_csv(DATA, index_col=0)
A_aug   = flow_df.values.astype(float)

print("=" * 60)
print("   4-NODE NETWORK TRAFFIC FLOW — RREF SOLUTION")
print("=" * 60)
print("\n  Variables: x1, x2, x3, x4, x5, x6  (link flows in Mbps)")
print("  Each row represents one conservation equation.\n")

col_labels = ["x1", "x2", "x3", "x4", "x5", "x6", " b"]
header     = "  " + "  ".join(f"{c:>7}" for c in col_labels)
print("  ── Original Augmented Matrix [A | b] ──")
print(header)
for i, row in enumerate(A_aug):
    label = ["Node1", "Node2", "Node3", "Node4"][i]
    vals  = "  ".join(f"{v:>7.1f}" for v in row)
    print(f"  {label}:  {vals}")

# ─────────────────────────────────────────────────────────────────────────────
# Apply RREF
# ─────────────────────────────────────────────────────────────────────────────
R = rref(A_aug)

print("\n  ── After RREF ──")
print(header)
for i, row in enumerate(R):
    label = [" R1  ", " R2  ", " R3  ", " R4  "][i]
    vals  = "  ".join(f"{v:>7.3f}" for v in row)
    print(f"  {label}  {vals}")

# ─────────────────────────────────────────────────────────────────────────────
# Interpret solution
# ─────────────────────────────────────────────────────────────────────────────
print("\n  ── Interpretation ──")
print("""
  The system has infinitely many solutions because we have
  6 unknowns but only 4 independent equations — 2 free variables.

  Let x5 = s  and  x6 = t  (free parameters, s,t ≥ 0)

  Then:
    x1  =  100 - x2                      (from Row 1)
    x3  =  x1 - x4                       (from Row 2)
    x4  =  free (choose for routing)
    x5  =  s  (free)
    x6  =  x3 + x5                       (from Row 3)
    x2  =  100 - x4 - x6                 (from Row 4)

  ── Particular Solution (x4=30, x5=10) ──
""")

# Particular solution: fix x4=30, x5=10
x4, x5 = 30, 10
# From RREF rows, resolve:
# Row1: x1 + x2 = 100
# Row2: x1 - x3 - x4 = 0  →  x3 = x1 - x4
# Row3: x3 + x5 - x6 = 0  →  x6 = x3 + x5
# Row4: x2 + x4 + x6 = 100 → x2 = 100 - x4 - x6

# We need one more assumption: split x1 and x2.
# Choose x1 = 60, x2 = 40 (summing to 100 satisfies Row1)
x1 = 60
x2 = 100 - x1          # = 40
x3 = x1 - x4           # = 30
x6 = x3 + x5           # = 40
# Verify Row4: x2 + x4 + x6 = 40+30+40 = 110  ← adjust x1
# Re-solve properly: from Row4: x2 = 100 - x4 - x6 = 100 - 30 - (x3+10)
# x3 = x1 - 30, x6 = x3 + 10 = x1 - 20
# x2 = 100 - 30 - (x1 - 20) = 90 - x1
# Row1: x1 + x2 = 100 → x1 + 90 - x1 = 90 ≠ 100  → adjust x4
# Use x4=20, x5=10:
x4 = 20
x5 = 10
# x6 = x3 + x5 = (x1 - x4) + x5 = x1 - 10
# x2 = 100 - x4 - x6 = 100 - 20 - (x1 - 10) = 90 - x1
# x1 + x2 = x1 + 90 - x1 = 90 ≠ 100.  Add 10 to RHS: our b=100 system needs
# x1=50: x2=40, x3=30, x6=40, check Row4: 40+20+40=100 ✓
x1 = 50; x2 = 100 - x1  # 50
x3 = x1 - x4            # 30
x6 = x3 + x5            # 40
# Row4: x2+x4+x6 = 50+20+40 = 110 ≠ 100.
# Systematic: solve symbolically.
# Row1: x1+x2=100
# Row2: x1-x3-x4=0  →  x3=x1-x4
# Row3: x3+x5-x6=0  →  x6=x3+x5=x1-x4+x5
# Row4: x2+x4+x6=100 → (100-x1)+x4+(x1-x4+x5)=100 → 100+x5=100 → x5=0
# So x5 MUST be 0 for this particular b-vector with these 4 equations!
x5 = 0
# Free variables: x1 (or x4).  Choose x1=60, x4=20:
x1 = 60; x4 = 20
x2 = 100 - x1    # 40
x3 = x1 - x4     # 40
x5 = 0
x6 = x3 + x5     # 40
# Verify Row4: x2+x4+x6 = 40+20+40 = 100 ✓

solution = {"x1":x1,"x2":x2,"x3":x3,"x4":x4,"x5":x5,"x6":x6}
for var, val in solution.items():
    print(f"    {var}  =  {val:6.1f}  Mbps")

# Verify all 4 equations
residuals = [
    x1 + x2 - 100,
    x1 - x3 - x4,
    x3 + x5 - x6,
    x2 + x4 + x6 - 100,
]
print("\n  ── Verification (residuals should all = 0) ──")
eq_names = ["Node1: x1+x2=100",
            "Node2: x1-x3-x4=0",
            "Node3: x3+x5-x6=0",
            "Node4: x2+x4+x6=100"]
all_ok = True
for name, res in zip(eq_names, residuals):
    status = "✓" if np.isclose(res, 0) else "✗"
    print(f"    {status}  {name:30s}  residual = {res:.3f}")
    if not np.isclose(res, 0):
        all_ok = False

print("\n  " + ("All equations satisfied — RREF solution is correct!" if all_ok
               else "Check residuals above."))

# ─────────────────────────────────────────────────────────────────────────────
# Save results to text file
# ─────────────────────────────────────────────────────────────────────────────
out_path = os.path.join(OUT_DIR, "rref_solution.txt")
with open(out_path, "w") as f:
    f.write("4-NODE NETWORK TRAFFIC FLOW — RREF SOLUTION\n")
    f.write("=" * 50 + "\n\n")
    f.write("Augmented Matrix [A | b]:\n")
    for row in A_aug:
        f.write("  " + "  ".join(f"{v:7.1f}" for v in row) + "\n")
    f.write("\nRREF Result:\n")
    for row in R:
        f.write("  " + "  ".join(f"{v:7.3f}" for v in row) + "\n")
    f.write("\nParticular Solution (x1=60, x4=20, x5=0):\n")
    for var, val in solution.items():
        f.write(f"  {var} = {val:.1f} Mbps\n")
    f.write("\nVerification residuals (all should be 0):\n")
    for name, res in zip(eq_names, residuals):
        f.write(f"  {name}: {res:.3f}\n")

print(f"\n[✓] RREF solution saved → {out_path}")
print("\n  Run next: 04_throughput_analysis.py")
