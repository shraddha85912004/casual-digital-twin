import os
import sys
import numpy as np
from typing import Optional, List, Dict, Tuple

# Add parent directory to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

class ShockDetector:
    """
    Detects structural breaks (shocks) in a system by monitoring the prediction 
    error of the current causal model, and analyzes causal graph deltas.
    """
    def __init__(self):
        self.window_size = config.CAUSAL_DISCOVERY["window_size"]
        self.threshold = config.CAUSAL_DISCOVERY["prediction_error_threshold"]
        self.var_names = config.VARIABLES["names"]
        
        self.data_window: List[np.ndarray] = []
        self.error_history: List[float] = []
        self.current_adj: Optional[np.ndarray] = None
        
    def update(self, new_data_point: np.ndarray) -> None:
        """
        Add a new data point to the rolling window.
        
        Args:
            new_data_point (np.ndarray): An array of shape (d_variables,)
        """
        self.data_window.append(new_data_point)
        if len(self.data_window) > self.window_size:
            self.data_window.pop(0)
            
    def compute_prediction_error(self, current_adjacency: np.ndarray) -> float:
        """
        Compute how well the current causal model predicts recent data in the rolling window.
        
        Args:
            current_adjacency (np.ndarray): Weighted adjacency matrix of shape (d, d).
            
        Returns:
            float: The mean squared prediction error.
        """
        self.current_adj = current_adjacency
        
        if len(self.data_window) == 0:
            return 0.0
            
        X = np.array(self.data_window)
        # Prediction based on structural equations: X = X @ W
        X_pred = X @ current_adjacency
        mse = np.mean((X - X_pred) ** 2)
        
        self.error_history.append(float(mse))
        return float(mse)
        
    def detect_shock(self) -> Optional[Dict]:
        """
        Detects if a shock occurred based on the z-score of the recent prediction error.
        
        Returns:
            Optional[Dict]: Dictionary containing shock details if detected, otherwise None.
        """
        if len(self.error_history) < 2:
            return None
            
        current_error = self.error_history[-1]
        historical_errors = self.error_history[:-1]
        
        mean_err = np.mean(historical_errors)
        std_err = np.std(historical_errors)
        
        if std_err == 0:
            std_err = 1e-8
            
        z_score = (current_error - mean_err) / std_err
        
        if z_score > self.threshold:
            return {
                "z_score": float(z_score),
                "current_error": float(current_error),
                "mean_historical_error": float(mean_err)
            }
        return None
        
    def compute_causal_delta(self, old_adj: np.ndarray, new_adj: np.ndarray) -> Dict:
        """
        Compare old and new adjacency matrices to identify structural changes (edges added,
        removed, strengthened, or weakened).
        
        Args:
            old_adj (np.ndarray): The previous adjacency matrix.
            new_adj (np.ndarray): The newly discovered adjacency matrix.
            
        Returns:
            Dict: Information about changes to the causal graph.
        """
        added_edges = []
        removed_edges = []
        strengthened_edges = []
        weakened_edges = []
        
        d = old_adj.shape[0]
        
        for i in range(d):
            for j in range(d):
                old_w = old_adj[i, j]
                new_w = new_adj[i, j]
                
                name_i = self.var_names[i]
                name_j = self.var_names[j]
                
                if old_w == 0 and new_w != 0:
                    added_edges.append((name_i, name_j, float(new_w)))
                elif old_w != 0 and new_w == 0:
                    removed_edges.append((name_i, name_j))
                elif old_w != 0 and new_w != 0:
                    if abs(new_w) > abs(old_w) * 1.1:  # More than 10% increase
                        strengthened_edges.append((name_i, name_j, float(old_w), float(new_w)))
                    elif abs(new_w) < abs(old_w) * 0.9:  # More than 10% decrease
                        weakened_edges.append((name_i, name_j, float(old_w), float(new_w)))
                        
        # Normalize severity to [0, 1] based on total absolute differences
        diff_sum = float(np.sum(np.abs(new_adj - old_adj)))
        total_sum = float(np.sum(np.abs(old_adj)) + np.sum(np.abs(new_adj)) + 1e-8)
        severity = diff_sum / total_sum
        
        return {
            'added_edges': added_edges,
            'removed_edges': removed_edges,
            'strengthened_edges': strengthened_edges,
            'weakened_edges': weakened_edges,
            'severity': severity
        }
        
    def get_prediction_error_history(self) -> List[float]:
        """
        Return the history of prediction errors, e.g. for dashboard plotting.
        
        Returns:
            List[float]: The prediction error history.
        """
        return self.error_history
