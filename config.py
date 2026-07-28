"""
Causal Digital Twin - Central Configuration
============================================
All hyperparameters, simulation settings, causal graph defaults,
RL parameters, and shock schedules in one place.
"""

import numpy as np

# =============================================================================
# SIMULATION CONFIGURATION
# =============================================================================

SIMULATION = {
    "num_nodes": 3,  # Processor, Assembly, Inspector
    "num_variables": 10,
    "timestep_seconds": 1.0,  # Simulation timestep
    "total_steps": 2000,  # Total simulation steps
    "data_noise_std": 0.05,  # Gaussian noise on sensor readings
    "seed": 42,
}

# Variable names and their node assignments
VARIABLES = {
    "names": [
        "mat_temp",        # 0: Raw material temperature
        "mat_density",     # 1: Material density
        "mat_flow_rate",   # 2: Material flow rate
        "robot_speed",     # 3: Robot arm speed
        "robot_torque",    # 4: Robot torque
        "weld_heat",       # 5: Welding temperature
        "ambient_humidity",# 6: Ambient humidity (exogenous)
        "vibration",       # 7: Machine vibration level
        "defect_rate",     # 8: Final defect rate (TARGET)
        "throughput",      # 9: Units produced per hour
    ],
    "node_assignments": [0, 0, 0, 1, 1, 1, -1, 2, 2, 2],  # -1 = exogenous
    "controllable": [0, 2, 3, 5, 6],  # Indices of controllable variables
    "target_idx": 8,  # defect_rate is the primary target
}

# =============================================================================
# GROUND TRUTH CAUSAL GRAPH (Normal Operation)
# =============================================================================
# Adjacency matrix: A[i,j] = weight means variable i causes variable j
# 10x10 matrix for 10 variables

GROUND_TRUTH_ADJACENCY = np.array([
    # mt   md   mf   rs   rt   wh   ah   vb   dr   tp
    [0.0, 0.7, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # mat_temp
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.6, 0.0],  # mat_density
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.8],  # mat_flow_rate
    [0.0, 0.0, 0.0, 0.0, 0.6, 0.0, 0.0, 0.0, 0.0, 0.3],  # robot_speed
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0],  # robot_torque
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0],  # weld_heat
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # ambient_humidity (no effect)
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # vibration
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # defect_rate
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # throughput
], dtype=np.float64)

# =============================================================================
# STRUCTURAL BREAKS (SHOCKS)
# =============================================================================

SHOCKS = [
    {
        "name": "Humidity Coupling",
        "description": "Rainy season starts — hygroscopic materials absorb moisture",
        "timestep": 400,
        "edge_changes": {
            "add": [(6, 1, 0.65)],    # ambient_humidity -> mat_density (weight 0.65)
            "remove": [],
        },
    },
    {
        "name": "Sensor Drift",
        "description": "Welding sparks interfere with vibration sensor",
        "timestep": 800,
        "edge_changes": {
            "add": [(5, 7, 0.45)],    # weld_heat -> vibration (weight 0.45)
            "remove": [],
        },
    },
    {
        "name": "Machine Wear",
        "description": "Worn bearings cause imprecise assembly, increasing defects",
        "timestep": 1200,
        "edge_changes": {
            "add": [(3, 8, 0.55)],    # robot_speed -> defect_rate (weight 0.55)
            "remove": [],
        },
    },
    {
        "name": "Material Upgrade",
        "description": "New temperature-resistant material introduced",
        "timestep": 1600,
        "edge_changes": {
            "add": [],
            "remove": [(0, 1)],        # mat_temp -/-> mat_density
        },
    },
]

# =============================================================================
# CAUSAL DISCOVERY CONFIGURATION
# =============================================================================

CAUSAL_DISCOVERY = {
    "window_size": 100,          # Data points for causal discovery
    "lambda_l1": 0.05,           # L1 regularization for sparsity
    "max_iter": 100,             # Max iterations for NOTEARS
    "h_tol": 1e-8,               # Acyclicity constraint tolerance
    "w_threshold": 0.15,         # Edge weight threshold (below = no edge)
    "rho_max": 1e+16,            # Max augmented Lagrangian penalty
    "learning_rate": 0.001,      # Learning rate for optimizer
    "prediction_error_threshold": 2.0,  # Shock detection threshold (z-score)
    "update_interval": 50,       # Steps between causal graph updates
}

# =============================================================================
# REINFORCEMENT LEARNING CONFIGURATION
# =============================================================================

RL_CONFIG = {
    "algorithm": "PPO",
    "learning_rate": 3e-4,
    "gamma": 0.99,               # Discount factor
    "gae_lambda": 0.95,          # GAE lambda
    "clip_range": 0.2,           # PPO clip range
    "n_steps": 128,              # Steps per update
    "batch_size": 64,
    "n_epochs": 10,              # Epochs per update
    "ent_coef": 0.01,            # Entropy coefficient
    "hidden_sizes": [128, 64],   # Policy network hidden layers
    "use_causal_mask": True,     # Enable causal masking
    "warmup_steps": 200,         # Steps before RL starts acting
    "action_scale": 0.1,         # Scale factor for actions
}

# =============================================================================
# EXPLAINER CONFIGURATION
# =============================================================================

EXPLAINER = {
    "mode": "template",          # "template" or "llm"
    "llm_model": "gpt-4",       # Only used if mode == "llm"
    "llm_temperature": 0.3,     # Low temp for factual explanations
    "max_explanation_length": 300,  # Max characters
    "severity_thresholds": {
        "low": 0.1,
        "medium": 0.3,
        "high": 0.5,
        "critical": 0.8,
    },
}

# =============================================================================
# DASHBOARD CONFIGURATION
# =============================================================================

DASHBOARD = {
    "host": "127.0.0.1",
    "port": 8050,
    "update_interval_ms": 1000,  # Dashboard refresh rate
    "max_display_points": 200,   # Max data points on time series
    "theme": "dark",             # "dark" or "light"
    "graph_layout": "spring",    # NetworkX layout algorithm
}
