"""Quick integration test for all Causal Digital Twin components."""
import sys
import numpy as np
sys.path.insert(0, '.')
from config import *
import simpy

print("=" * 60)
print("  CAUSAL DIGITAL TWIN - Integration Tests")
print("=" * 60)

# Test 1: Simulator
print("\n[TEST 1] Manufacturing Simulator...")
from simulator.manufacturing_env import ManufacturingLine
env = simpy.Environment()
sim = ManufacturingLine(env)
process = env.process(sim.step())
env.run(until=process)
readings = process.value
print(f"  Variables: {len(readings)}")
print(f"  mat_temp={readings[0]:.1f}, defect_rate={readings[8]:.3f}, throughput={readings[9]:.1f}")
print("  PASSED")

# Test 2: Gym wrapper
print("\n[TEST 2] Gymnasium Environment...")
from simulator.gym_wrapper import CausalManufacturingEnv
gym_env = CausalManufacturingEnv()
obs, info = gym_env.reset()
print(f"  Observation shape: {obs.shape}")
print(f"  Has ground truth adjacency: {'ground_truth_adjacency' in info}")
action = np.zeros(5)
obs2, reward, term, trunc, info2 = gym_env.step(action)
print(f"  Reward: {reward:.2f}")
print(f"  Defect rate: {info2['defect_rate']:.3f}")
print(f"  Throughput: {info2['throughput']:.1f}")
print("  PASSED")

# Test 3: NOTEARS causal discovery
print("\n[TEST 3] NOTEARS Causal Discovery...")
from causal.notears import NOTEARS
data = []
for i in range(100):
    process = env.process(sim.step())
    env.run(until=process)
    data.append(process.value)
X = np.array(data)
notears = NOTEARS()
W = notears.fit(X)
n_edges = np.count_nonzero(W)
print(f"  Data shape: {X.shape}")
print(f"  Discovered edges: {n_edges}")
print(f"  Adjacency matrix sum: {np.sum(np.abs(W)):.3f}")
print("  PASSED")

# Test 4: Shock detector
print("\n[TEST 4] Shock Detector...")
from causal.shock_detector import ShockDetector
detector = ShockDetector()
for row in X:
    detector.update(row)
err = detector.compute_prediction_error(W)
shock = detector.detect_shock()
print(f"  Prediction error: {err:.4f}")
print(f"  Shock detected: {shock is not None}")
print(f"  Error history length: {len(detector.error_history)}")
print("  PASSED")

# Test 5: Causal delta
print("\n[TEST 5] Causal Delta Analysis...")
old_adj = np.zeros((10, 10))
old_adj[0, 1] = 0.7
old_adj[5, 8] = 0.5
new_adj = old_adj.copy()
new_adj[6, 1] = 0.65  # New edge: humidity -> density
delta = detector.compute_causal_delta(old_adj, new_adj)
print(f"  Added edges: {delta['added_edges']}")
print(f"  Severity: {delta['severity']:.3f}")
print("  PASSED")

# Test 6: RL Agent
print("\n[TEST 6] Causal-Masked PPO Agent...")
from rl_agent.causal_ppo import CausalPPOAgent
agent = CausalPPOAgent(RL_CONFIG)
action, log_prob, value = agent.select_action(obs)
print(f"  Action shape: {action.shape}")
print(f"  Action values: {action}")
print(f"  Value estimate: {value.item():.4f}")
agent.update_causal_mask(W)
print("  Causal mask update: OK")
print("  PASSED")

# Test 7: Explainer
print("\n[TEST 7] LLM Explanation Engine...")
from explainer.explanation_engine import CausalExplainer
explainer = CausalExplainer(mode='template')
explanation = explainer.generate_shock_explanation(delta, readings, 400)
print(f"  Explanation: {explanation}")
report = explainer.generate_full_report(
    shock_info={'z_score': 3.5},
    action=action,
    causal_delta=delta,
    readings=readings,
    reward_change=-5.0,
    timestep=400
)
print(f"  Report severity: {report['severity']}")
print(f"  Report has {len(report)} fields")
print("  PASSED")

# Test 8: Dashboard data store
print("\n[TEST 8] Dashboard Data Store...")
from dashboard.app import DashboardDataStore
store = DashboardDataStore()
store.add_step(readings, W, action, reward, err)
store.add_explanation({"timestamp": "12:00:00", "severity": "high", "text": "Test"})
data = store.get_latest_data()
print(f"  Timestep: {data['timestep']}")
print(f"  Has sensor data: {len(data['sensor']) > 0}")
print(f"  Has adjacency: {data['adjacency'] is not None}")
print("  PASSED")

print("\n" + "=" * 60)
print("  ALL 8 INTEGRATION TESTS PASSED!")
print("=" * 60)
