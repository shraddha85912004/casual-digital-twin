"""
Causal Digital Twin — Main Orchestrator
========================================
Ties together all components into the end-to-end loop:
  Simulate → Detect Shock → Update Causal Graph → RL Action → Explain → Dashboard

Run this file to start the full system with the real-time dashboard.
"""

import sys
import os
import time
import threading
import numpy as np
from datetime import datetime

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    SIMULATION, VARIABLES, SHOCKS, 
    CAUSAL_DISCOVERY, RL_CONFIG, EXPLAINER, DASHBOARD
)
from simulator.gym_wrapper import CausalManufacturingEnv
from causal.notears import NOTEARS
from causal.shock_detector import ShockDetector
from rl_agent.causal_ppo import CausalPPOAgent
from explainer.explanation_engine import CausalExplainer
from dashboard.app import app, data_store


class CausalDigitalTwin:
    """
    The main orchestrator that coordinates all components of the
    Causal Digital Twin system:
    
    1. SimPy Manufacturing Simulator (The Environment)
    2. NOTEARS Causal Discovery (The Brain)
    3. Shock Detector (The Alarm)
    4. Causal-Masked PPO Agent (The Hands)
    5. LLM Explanation Engine (The Voice)
    6. Plotly Dash Dashboard (The Eyes)
    """
    
    def __init__(self):
        print("=" * 70)
        print("  CAUSAL DIGITAL TWIN - Self-Healing Manufacturing Monitor")
        print("=" * 70)
        
        # Initialize environment
        print("[INIT] Creating manufacturing environment...")
        self.env = CausalManufacturingEnv()
        
        # Initialize causal discovery engine
        print("[INIT] Initializing NOTEARS causal discovery engine...")
        self.notears = NOTEARS()
        
        # Initialize shock detector
        print("[INIT] Setting up shock detector...")
        self.shock_detector = ShockDetector()
        
        # Initialize RL agent
        print("[INIT] Building Causal-Masked PPO agent...")
        self.rl_agent = CausalPPOAgent(RL_CONFIG)
        
        # Initialize explainer
        print("[INIT] Configuring LLM explanation engine...")
        self.explainer = CausalExplainer(mode=EXPLAINER.get("mode", "template"))
        
        # State tracking
        self.current_adjacency = None
        self.previous_adjacency = None
        self.total_reward = 0.0
        self.step_count = 0
        self.shocks_detected = 0
        self.is_running = False
        
        # RL training buffer
        self.obs_buffer = []
        self.action_buffer = []
        self.reward_buffer = []
        self.log_prob_buffer = []
        self.value_buffer = []
        self.done_buffer = []
        
        print("[INIT] All components initialized successfully!")
        print("-" * 70)
        
    def _collect_initial_data(self, obs):
        """Collect initial data for causal discovery warmup."""
        print(f"[WARMUP] Collecting {CAUSAL_DISCOVERY['window_size']} initial data points...")
        
        warmup_data = []
        for i in range(CAUSAL_DISCOVERY['window_size']):
            # Take zero actions during warmup
            action = np.zeros(len(VARIABLES['controllable']))
            obs, reward, terminated, truncated, info = self.env.step(action)
            
            # Extract sensor readings (first 10 values)
            sensor_readings = obs[:self.env.num_vars]
            warmup_data.append(sensor_readings)
            self.shock_detector.update(sensor_readings)
            
            # Feed to dashboard
            data_store.add_step(
                sensor_data=sensor_readings.copy(),
                adjacency=info.get('ground_truth_adjacency', np.zeros((10, 10))),
                action=action.copy(),
                reward=float(reward),
                prediction_error=0.0
            )
            self.total_reward += reward
            self.step_count += 1
            
        # Run initial causal discovery
        X = np.array(warmup_data)
        print("[WARMUP] Running initial NOTEARS causal discovery...")
        self.current_adjacency = self.notears.fit(X)
        self.previous_adjacency = self.current_adjacency.copy()
        
        # Update environment and RL agent with discovered graph
        self.env.set_causal_mask(self.current_adjacency)
        self.rl_agent.update_causal_mask(self.current_adjacency)
        
        print(f"[WARMUP] Initial causal graph discovered with {np.count_nonzero(self.current_adjacency)} edges")
        
        # Add warmup explanation
        data_store.add_explanation({
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "severity": "low",
            "text": f"System initialized. Initial causal graph discovered with "
                    f"{np.count_nonzero(self.current_adjacency)} edges after "
                    f"{CAUSAL_DISCOVERY['window_size']} warmup timesteps."
        })
        
        return obs
    
    def _handle_shock(self, sensor_readings, shock_info, timestep):
        """Handle a detected structural break."""
        self.shocks_detected += 1
        print(f"\n{'!' * 60}")
        print(f"  [ALERT] SHOCK DETECTED at timestep {timestep}!")
        print(f"  Z-score: {shock_info['z_score']:.2f}")
        print(f"  Prediction Error: {shock_info['current_error']:.4f}")
        print(f"  Historical Mean: {shock_info['mean_historical_error']:.4f}")
        print(f"{'!' * 60}")
        
        # Store previous adjacency
        self.previous_adjacency = self.current_adjacency.copy()
        
        # Re-run causal discovery with recent data
        recent_data = np.array(self.shock_detector.data_window)
        print(f"[CAUSAL] Re-discovering causal graph from {len(recent_data)} recent data points...")
        
        start_time = time.time()
        self.current_adjacency = self.notears.fit(recent_data)
        discovery_time = time.time() - start_time
        print(f"[CAUSAL] Causal discovery completed in {discovery_time:.2f}s")
        
        # Compute causal delta
        causal_delta = self.shock_detector.compute_causal_delta(
            self.previous_adjacency, self.current_adjacency
        )
        
        print(f"[CAUSAL] Graph changes detected:")
        print(f"  - Added edges: {len(causal_delta['added_edges'])}")
        print(f"  - Removed edges: {len(causal_delta['removed_edges'])}")
        print(f"  - Strengthened: {len(causal_delta['strengthened_edges'])}")
        print(f"  - Weakened: {len(causal_delta['weakened_edges'])}")
        print(f"  - Severity: {causal_delta['severity']:.3f}")
        
        # Update environment and RL agent
        self.env.set_causal_mask(self.current_adjacency)
        self.rl_agent.update_causal_mask(self.current_adjacency)
        
        # Generate explanation
        report = self.explainer.generate_full_report(
            shock_info=shock_info,
            action=np.zeros(len(VARIABLES['controllable'])),  # Will be updated after action
            causal_delta=causal_delta,
            readings=sensor_readings,
            reward_change=self.total_reward,
            timestep=timestep
        )
        
        print(f"\n[EXPLAIN] {report['shock_explanation']}")
        print(f"[EXPLAIN] {report['action_explanation']}")
        
        # Feed to dashboard
        data_store.add_shock_event({
            "timestep": timestep,
            "name": f"Shock #{self.shocks_detected}",
            "severity": report['severity']
        })
        data_store.add_explanation({
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "severity": report['severity'].lower(),
            "text": report['shock_explanation'] + " " + report['action_explanation']
        })
        
        return causal_delta
        
    def _train_rl_step(self):
        """Perform a PPO training update if enough data is collected."""
        if len(self.obs_buffer) < RL_CONFIG['n_steps']:
            return
            
        # Compute returns and advantages using GAE
        observations = np.array(self.obs_buffer)
        actions = np.array(self.action_buffer)
        rewards = np.array(self.reward_buffer)
        log_probs = np.array(self.log_prob_buffer)
        values = np.array(self.value_buffer)
        dones = np.array(self.done_buffer)
        
        # Simple advantage estimation
        returns = np.zeros_like(rewards)
        advantages = np.zeros_like(rewards)
        
        last_value = values[-1]
        last_gae = 0
        
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = last_value
            else:
                next_value = values[t + 1]
                
            delta = rewards[t] + RL_CONFIG['gamma'] * next_value * (1 - dones[t]) - values[t]
            advantages[t] = last_gae = delta + RL_CONFIG['gamma'] * RL_CONFIG['gae_lambda'] * (1 - dones[t]) * last_gae
            
        returns = advantages + values
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # Train
        self.rl_agent.train_step(observations, actions, log_probs, returns, advantages)
        
        # Clear buffers
        self.obs_buffer.clear()
        self.action_buffer.clear()
        self.reward_buffer.clear()
        self.log_prob_buffer.clear()
        self.value_buffer.clear()
        self.done_buffer.clear()
    
    def run_simulation(self):
        """Main simulation loop — runs in a background thread."""
        self.is_running = True
        
        # Reset environment
        obs, info = self.env.reset()
        
        # Warmup phase — collect initial data for causal discovery
        obs = self._collect_initial_data(obs)
        
        print(f"\n[RUN] Starting main simulation loop...")
        print(f"[RUN] Total steps: {SIMULATION['total_steps']}")
        print(f"[RUN] Shocks scheduled at: {[s['timestep'] for s in SHOCKS]}")
        print("-" * 70)
        
        # Main loop
        update_interval = CAUSAL_DISCOVERY['update_interval']
        
        while self.step_count < SIMULATION['total_steps'] and self.is_running:
            # Extract sensor readings
            sensor_readings = obs[:self.env.num_vars]
            
            # Update shock detector
            self.shock_detector.update(sensor_readings)
            
            # Compute prediction error periodically
            pred_error = 0.0
            if self.step_count % 10 == 0 and self.current_adjacency is not None:
                pred_error = self.shock_detector.compute_prediction_error(self.current_adjacency)
                
                # Check for shock
                shock_info = self.shock_detector.detect_shock()
                if shock_info is not None:
                    self._handle_shock(sensor_readings, shock_info, self.step_count)
            
            # Periodic causal graph update (even without shock)
            if self.step_count % update_interval == 0 and self.step_count > 0:
                if len(self.shock_detector.data_window) >= CAUSAL_DISCOVERY['window_size'] // 2:
                    recent_data = np.array(self.shock_detector.data_window)
                    new_adj = self.notears.fit(recent_data)
                    
                    # Only update if significantly different
                    diff = np.sum(np.abs(new_adj - self.current_adjacency))
                    if diff > 0.1:
                        self.previous_adjacency = self.current_adjacency.copy()
                        self.current_adjacency = new_adj
                        self.env.set_causal_mask(self.current_adjacency)
                        self.rl_agent.update_causal_mask(self.current_adjacency)
            
            # RL agent selects action
            if self.step_count > RL_CONFIG['warmup_steps']:
                action, log_prob, value = self.rl_agent.select_action(obs)
                value = float(np.array(value).item())
                log_prob = float(np.array(log_prob).item())
            else:
                # Random actions during warmup
                action = np.random.uniform(-0.5, 0.5, len(VARIABLES['controllable']))
                log_prob = 0.0
                value = 0.0
            
            # Step environment
            next_obs, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated
            
            # Store in training buffer
            self.obs_buffer.append(obs)
            self.action_buffer.append(action)
            self.reward_buffer.append(reward)
            self.log_prob_buffer.append(log_prob)
            self.value_buffer.append(value)
            self.done_buffer.append(float(done))
            
            # Train RL agent periodically
            if len(self.obs_buffer) >= RL_CONFIG['n_steps']:
                self._train_rl_step()
            
            self.total_reward += reward
            
            # Feed data to dashboard
            data_store.add_step(
                sensor_data=sensor_readings.copy(),
                adjacency=self.current_adjacency.copy() if self.current_adjacency is not None else np.zeros((10, 10)),
                action=action.copy(),
                reward=float(reward),
                prediction_error=float(pred_error)
            )
            
            # Progress logging
            if self.step_count % 100 == 0:
                avg_reward = self.total_reward / max(self.step_count, 1)
                print(f"[STEP {self.step_count:>5}] Reward: {reward:>8.2f} | "
                      f"Avg Reward: {avg_reward:>8.2f} | "
                      f"Pred Error: {pred_error:>8.4f} | "
                      f"Shocks: {self.shocks_detected}")
                
                # Add periodic status to dashboard
                if self.step_count % 200 == 0:
                    data_store.add_explanation({
                        "timestamp": datetime.now().strftime("%H:%M:%S"),
                        "severity": "low",
                        "text": f"Routine update at step {self.step_count}. "
                                f"Average reward: {avg_reward:.2f}. "
                                f"System status: {data_store.system_status}. "
                                f"Active causal edges: {np.count_nonzero(self.current_adjacency) if self.current_adjacency is not None else 0}."
                    })
            
            obs = next_obs
            self.step_count += 1
            
            # Small delay to allow dashboard to update
            time.sleep(0.05)
            
            if done:
                obs, info = self.env.reset()
        
        print("\n" + "=" * 70)
        print("  SIMULATION COMPLETE")
        print(f"  Total Steps: {self.step_count}")
        print(f"  Total Reward: {self.total_reward:.2f}")
        print(f"  Shocks Detected: {self.shocks_detected}")
        print("=" * 70)
        
        self.is_running = False


def main():
    """Entry point — starts the simulation and dashboard."""
    print("\n🚀 Starting Causal Digital Twin System...\n")
    
    # Create the digital twin
    twin = CausalDigitalTwin()
    
    # Run simulation in background thread
    sim_thread = threading.Thread(target=twin.run_simulation, daemon=True)
    sim_thread.start()
    
    # Start the dashboard (blocks main thread)
    print(f"\n[DASHBOARD] Starting at http://{DASHBOARD['host']}:{DASHBOARD['port']}")
    print(f"[DASHBOARD] Open your browser to view the real-time dashboard\n")
    
    app.run(
        host=DASHBOARD['host'],
        port=DASHBOARD['port'],
        debug=False  # debug=False when running with background threads
    )


if __name__ == "__main__":
    main()
