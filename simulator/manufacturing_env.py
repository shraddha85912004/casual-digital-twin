"""
Manufacturing Line Simulator using SimPy.
Simulates a 3-node manufacturing line with causal relationships.
"""

import copy
import numpy as np
import simpy

from config import GROUND_TRUTH_ADJACENCY, SIMULATION, VARIABLES

class ManufacturingLine:
    """
    SimPy-based discrete-event simulation of a manufacturing line.
    Generates data according to a causal adjacency matrix.
    """
    def __init__(self, env: simpy.Environment, config_adjacency: np.ndarray = None):
        """
        Initialize the manufacturing line simulation.
        
        Args:
            env: SimPy environment
            config_adjacency: Initial causal adjacency matrix (defaults to GROUND_TRUTH_ADJACENCY)
        """
        self.env = env
        if config_adjacency is None:
            self.adjacency = np.copy(GROUND_TRUTH_ADJACENCY)
        else:
            self.adjacency = np.copy(config_adjacency)
            
        self.num_vars = SIMULATION["num_variables"]
        self.noise_std = SIMULATION["data_noise_std"]
        self.rng = np.random.default_rng(SIMULATION["seed"])
        
        # Base values for each variable when no parents influence them
        self.base_values = np.array([
            200.0,  # 0: mat_temp
            1.5,    # 1: mat_density
            10.0,   # 2: mat_flow_rate
            5.0,    # 3: robot_speed
            50.0,   # 4: robot_torque
            300.0,  # 5: weld_heat
            40.0,   # 6: ambient_humidity (exogenous)
            1.0,    # 7: vibration
            0.05,   # 8: defect_rate
            100.0,  # 9: throughput
        ], dtype=np.float64)
        
        self.history = []
        self.current_readings = np.zeros(self.num_vars, dtype=np.float64)
        
    def inject_shock(self, shock_config: dict):
        """
        Inject a structural break by modifying the adjacency matrix.
        
        Args:
            shock_config: Dictionary containing 'edge_changes' ('add', 'remove')
        """
        changes = shock_config.get("edge_changes", {})
        
        for edge in changes.get("remove", []):
            if len(edge) == 2:
                i, j = edge
                self.adjacency[i, j] = 0.0
            
        for edge in changes.get("add", []):
            if len(edge) == 3:
                i, j, weight = edge
                self.adjacency[i, j] = weight

    def get_current_adjacency(self) -> np.ndarray:
        """
        Return the current ground-truth adjacency matrix.
        
        Returns:
            np.ndarray: A copy of the current adjacency matrix
        """
        return np.copy(self.adjacency)
        
    def _compute_readings(self, action_overrides: dict = None) -> np.ndarray:
        """
        Compute the current state of variables based on topological sort of the graph.
        
        Uses deviation-based causal propagation:
          val_j = base_j + sum(A[i,j] * (val_i - base_i)) + noise
        
        This ensures parent contributions reflect relative changes from baseline,
        preventing value explosion (e.g., weld_heat=300 wouldn't add 150 to defect_rate).
        
        Args:
            action_overrides: Dictionary of variables to override with given values
            
        Returns:
            np.ndarray: Computed variable readings for the current step
        """
        readings = np.zeros(self.num_vars, dtype=np.float64)
        noise = self.rng.normal(0, self.noise_std, self.num_vars)
        
        # Process variables in order (0 to 9 is a valid topological sort here)
        for j in range(self.num_vars):
            if action_overrides and j in action_overrides:
                # If variable is directly controlled, use the overridden value
                readings[j] = action_overrides[j]
            else:
                # val_j = base_j + sum(A[i,j] * (val_i - base_i)) + noise_j
                # This propagates DEVIATIONS from base, not raw values
                parent_deviation = 0.0
                for i in range(self.num_vars):
                    if self.adjacency[i, j] != 0:
                        parent_deviation += self.adjacency[i, j] * (readings[i] - self.base_values[i])
                readings[j] = self.base_values[j] + parent_deviation + noise[j]
                
        # Constrain variables that shouldn't be negative
        readings = np.maximum(readings, 0.0)
        return readings

    def step(self, action_overrides: dict = None):
        """
        Advance the simulation by one timestep (SimPy process).
        
        Args:
            action_overrides: Optional dict mapping variable indices to overridden values
                              due to actions. If None, uses base values.
                              
        Yields:
            SimPy timeout event
        """
        yield self.env.timeout(SIMULATION["timestep_seconds"])
        
        self.current_readings = self._compute_readings(action_overrides)
        self.history.append(self.current_readings.copy())
        
        return self.current_readings
