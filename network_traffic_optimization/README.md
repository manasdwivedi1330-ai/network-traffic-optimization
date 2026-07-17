# Project 4: Network Traffic & Performance Optimization

## Overview
This project simulates a Local Area Network (LAN) environment to demonstrate:
- **Poisson Distribution** for modeling Packet Arrivals
- **RREF (Reduced Row Echelon Form)** to solve traffic flow equations in a 4-node network
- **Derivatives** of a Throughput vs. Load function to find Maximum Efficiency

## File Structure
```
network_traffic_project/
├── README.md
├── requirements.txt
├── data/
│   ├── ping_data.csv            # Simulated ping/packet loss data
│   └── network_flow.csv         # 4-node network flow data
├── src/
│   ├── 01_data_generator.py     # Simulate LAN data
│   ├── 02_poisson_distribution.py  # Poisson model on packet arrivals
│   ├── 03_rref_traffic_flow.py  # RREF for 4-node network
│   └── 04_throughput_analysis.py   # Derivatives & Max Efficiency
├── notebooks/
│   └── full_analysis.ipynb      # Combined Jupyter Notebook
└── outputs/
    ├── poisson_plot.png
    ├── rref_solution.txt
    └── throughput_plot.png
```

## How to Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Scripts in Order
```bash
cd src
python 01_data_generator.py
python 02_poisson_distribution.py
python 03_rref_traffic_flow.py
python 04_throughput_analysis.py
```

### 3. Or use the Jupyter Notebook
```bash
jupyter notebook notebooks/full_analysis.ipynb
```

## Concepts Covered
| Concept | File |
|---------|------|
| Data Simulation (Ping, Packet Loss) | `01_data_generator.py` |
| Poisson Distribution | `02_poisson_distribution.py` |
| RREF - Linear Algebra | `03_rref_traffic_flow.py` |
| Derivatives & Calculus | `04_throughput_analysis.py` |

## Learning Outcomes
- How Probability models real network behavior
- How Linear Algebra solves multi-node traffic routing
- How Calculus finds the optimal operating point of a network
