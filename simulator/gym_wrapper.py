"""
Gymnasium environment wrapping the Causal Manufacturing Line simulation.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import simpy

from config import SIMULATION, VARIABLES, SHOCKS, RL_CONFIG
from simulator.manufacturing_env import ManufacturingLine

class CausalManufacturingEnv(gym.Env):
    """
    Gymnasium environment for the Manufacturing Line.
    Observations contain sensor readings and the current (masked) causal graph.
    """
    metadata = {"render_modes": ["human"]}

    def __init__(self, render_mode=None):
        """Initialize the Gymnasium environment."""
        super().__init__()
        self.render_mode = render_mode
        self.num_vars = SIMULATION["num_variables"]
        self.controllable_idx = VARIABLES["controllable"]
        self.num_actions = len(self.controllable_idx)
        
        # Observation space: 10 sensor values + 100 causal matrix values = 110
        obs_dim = self.num_vars + self.num_vars * self.num_vars
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float64
        )
        
        # Action space: 5 continuous variables mapped to the controllable variables
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.num_actions,), dtype=np.float64
        )
        
        self.action_scale = RL_CONFIG["action_scale"]
        self.max_steps = SIMULATION["total_steps"]
        self.current_step = 0
        
        # Internal simulation state
        self.simpy_env = None
        self.sim = None
        self.observed_adjacency = np.zeros((self.num_vars, self.num_vars), dtype=np.float64)
        
        # Map shocks by their occurrence timestep
        self.shocks = {shock["timestep"]: shock for shock in SHOCKS}
        
    def set_causal_mask(self, adjacency_matrix: np.ndarray):
        """
        Update the causal adjacency matrix observed by the agent.
        
        Args:
            adjacency_matrix: The inferred or ground-truth matrix to use as mask.
        """
        self.observed_adjacency = np.copy(adjacency_matrix)

    def reset(self, seed=None, options=None):
        """
        Reset the environment for a new episode.
        
        Args:
            seed: Optional random seed.
            options: Optional config.
        """
        super().reset(seed=seed)
        
        self.current_step = 0
        self.simpy_env = simpy.Environment()
        self.sim = ManufacturingLine(self.simpy_env)
        
        # Set initial causal mask
        if RL_CONFIG["use_causal_mask"]:
            self.observed_adjacency = self.sim.get_current_adjacency()
        else:
            self.observed_adjacency = np.zeros((self.num_vars, self.num_vars), dtype=np.float64)
            
        # Run one initial step without any action modifications
        action_overrides = {idx: self.sim.base_values[idx] for idx in self.controllable_idx}
        step_process = self.simpy_env.process(self.sim.step(action_overrides))
        self.simpy_env.run(until=step_process)
        readings = step_process.value
        
        obs = self._get_obs(readings)
        info = {"ground_truth_adjacency": self.sim.get_current_adjacency()}
        return obs, info

    def step(self, action: np.ndarray):
        """
        Advance the environment by one timestep.
        
        Args:
            action: The continuous actions from the RL agent.
        """
        self.current_step += 1
        
        # Inject shock if the current timestep matches a schedule
        if self.current_step in self.shocks:
            self.sim.inject_shock(self.shocks[self.current_step])
            
        # Map actions to physical variables
        scaled_action = action * self.action_scale
        action_overrides = {}
        for i, idx in enumerate(self.controllable_idx):
            # Adjust the base value by the action
            action_overrides[idx] = self.sim.base_values[idx] + scaled_action[i]
            
        # Run simulator one step
        step_process = self.simpy_env.process(self.sim.step(action_overrides))
        self.simpy_env.run(until=step_process)
        readings = step_process.value
        
        # Calculate Reward
        defect_rate = readings[VARIABLES["target_idx"]]
        throughput = readings[9]  # Index 9 is throughput
        energy_cost = 0.01 * np.sum(np.abs(action))
        
        # Reward formula: throughput - 10.0 * defect_rate - 0.01 * sum(abs(actions))
        reward = float(throughput - 10.0 * defect_rate - energy_cost)
        
        terminated = False
        truncated = self.current_step >= self.max_steps
        
        obs = self._get_obs(readings)
        
        info = {
            "ground_truth_adjacency": self.sim.get_current_adjacency(),
            "defect_rate": defect_rate,
            "throughput": throughput
        }
        
        return obs, reward, terminated, truncated, info

    def _get_obs(self, readings: np.ndarray) -> np.ndarray:
        """Flatten sensor readings and causal adjacency matrix into single vector."""
        return np.concatenate([readings, self.observed_adjacency.flatten()])
        
    def render(self):
        """Print current simulation state."""
        if self.render_mode == "human":
            print(f"Step: {self.current_step}")
            if self.sim is not None:
                names = VARIABLES["names"]
                for i, name in enumerate(names):
                    print(f"{name}: {self.sim.current_readings[i]:.4f}")
            print("-" * 30)
