"""
01_data_generator.py
====================
Simulates LAN network data:
  - Ping response times (ms)
  - Packet Loss percentage
  - Packet arrival counts per second (for Poisson)
  - 4-node network traffic flow values

Run this FIRST before other scripts.
"""

import numpy as np
import pandas as pd
import os

# ── Reproducibility ──────────────────────────────────────────────────────────
np.random.seed(42)

# ── Output directory ─────────────────────────────────────────────────────────
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
os.makedirs(DATA_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# 1. PING DATA  (500 samples)
# ─────────────────────────────────────────────────────────────────────────────
n_samples = 500

# Ping time: normally distributed around 25 ms, std=8 ms (realistic LAN)
ping_times = np.random.normal(loc=25, scale=8, size=n_samples)
ping_times = np.clip(ping_times, 1, 150)          # clamp to realistic range

# Packet loss: mostly 0 %, occasional spikes (Bernoulli events)
packet_loss = np.random.choice(
    [0, 1, 2, 5, 10],
    size=n_samples,
    p=[0.75, 0.10, 0.08, 0.05, 0.02]
)

# Packet arrivals per second: Poisson with lambda=10 packets/sec
packet_arrivals = np.random.poisson(lam=10, size=n_samples)

# Timestamps (1-second intervals)
timestamps = pd.date_range(start="2024-01-01 00:00:00", periods=n_samples, freq="s")

ping_df = pd.DataFrame({
    "timestamp":       timestamps,
    "ping_ms":         np.round(ping_times, 2),
    "packet_loss_pct": packet_loss,
    "packets_per_sec": packet_arrivals
})

ping_path = os.path.join(DATA_DIR, "ping_data.csv")
ping_df.to_csv(ping_path, index=False)
print(f"[✓] ping_data.csv saved  →  {ping_path}")
print(ping_df.head())
print()

# ─────────────────────────────────────────────────────────────────────────────
# 2. 4-NODE NETWORK FLOW DATA
# ─────────────────────────────────────────────────────────────────────────────
#
#  Network topology:
#
#        Node 1 ──── Node 2
#          |    \   /  |
#          |     \ /   |
#        Node 4 ── Node 3
#
#  Traffic flow equations (conservation at each node):
#
#    Node 1:  x1 + x2              = 100   (100 Mbps entering network)
#    Node 2:  x1 - x3 - x4         = 0    (flow conservation)
#    Node 3:  x3 + x5 - x6         = 0    (flow conservation)
#    Node 4:  x2 + x4 + x6         = 100  (100 Mbps leaving network)
#
#  We store the augmented matrix [A | b] for RREF in script 03.

augmented_matrix = [
    # x1   x2   x3   x4   x5   x6    b
    [  1,   1,   0,   0,   0,   0,  100],  # Node 1
    [  1,   0,  -1,  -1,   0,   0,    0],  # Node 2
    [  0,   0,   1,   0,   1,  -1,    0],  # Node 3
    [  0,   1,   0,   1,   0,   1,  100],  # Node 4
]

cols = ["x1", "x2", "x3", "x4", "x5", "x6", "b"]
flow_df = pd.DataFrame(augmented_matrix, columns=cols,
                       index=["Node1_eq", "Node2_eq", "Node3_eq", "Node4_eq"])

flow_path = os.path.join(DATA_DIR, "network_flow.csv")
flow_df.to_csv(flow_path)
print(f"[✓] network_flow.csv saved  →  {flow_path}")
print(flow_df)
print()

print("=" * 55)
print("  Data generation complete! Run next: 02_poisson_distribution.py")
print("=" * 55)
