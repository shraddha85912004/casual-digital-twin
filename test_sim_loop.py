"""Headless test of the main simulation loop without the Dash web server."""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import SIMULATION, CAUSAL_DISCOVERY, SHOCKS
from main import CausalDigitalTwin

# Override simulation steps for a quick test
SIMULATION['total_steps'] = 450  # Enough to hit the first shock at t=400
SHOCKS[0]['timestep'] = 400

print("=" * 70)
print("  HEADLESS SIMULATION TEST")
print("=" * 70)

twin = CausalDigitalTwin()

try:
    # Run simulation directly on the main thread (blocking)
    twin.run_simulation()
    print("Simulation completed successfully without crashing.")
except Exception as e:
    print(f"Simulation failed: {e}")
    sys.exit(1)
