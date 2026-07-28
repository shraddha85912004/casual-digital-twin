"""
Main explanation generation engine for the Causal Digital Twin.
"""

import numpy as np
from datetime import datetime
import sys
import os

# Add parent directory to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from explainer.prompts import (
    SYSTEM_PROMPT, 
    EXPLANATION_TEMPLATES, 
    format_edge_description, 
    format_action_description
)

class CausalExplainer:
    """
    Engine for generating natural language explanations of causal graph changes and RL actions.
    """
    
    def __init__(self, mode: str = 'template'):
        """
        Initialize the explanation engine.
        
        Args:
            mode (str): 'template' for rule-based generation or 'llm' for LLM generation.
        """
        self.mode = mode
        self.explanation_history = []
        
    def get_severity_label(self, severity: float) -> str:
        """
        Maps a float severity score to a human-readable label.
        """
        thresholds = config.EXPLAINER.get('severity_thresholds', {
            "low": 0.1,
            "medium": 0.3,
            "high": 0.5,
            "critical": 0.8,
        })
        
        if severity >= thresholds.get('critical', 0.8):
            return "CRITICAL"
        elif severity >= thresholds.get('high', 0.5):
            return "HIGH"
        elif severity >= thresholds.get('medium', 0.3):
            return "MEDIUM"
        else:
            return "LOW"

    def generate_shock_explanation(self, causal_delta: dict, current_readings: np.ndarray, timestep: int) -> str:
        """
        Generates an explanation of the detected causal shock.
        
        Args:
            causal_delta (dict): Dictionary containing 'added_edges', 'removed_edges', 'severity'.
                                 Note: edges contain variable NAMES (strings), not indices.
            current_readings (np.ndarray): Current state of the environment.
            timestep (int): Current simulation timestep.
            
        Returns:
            str: Natural language explanation of the shock.
        """
        severity_label = self.get_severity_label(causal_delta.get('severity', 0.0))
        
        added = causal_delta.get('added_edges', [])
        removed = causal_delta.get('removed_edges', [])
        
        if not added and not removed:
            return EXPLANATION_TEMPLATES['normal_operation']
            
        edge_descs = []
        for edge in added:
            # Edge format from ShockDetector: (src_name: str, tgt_name: str, weight: float)
            src_name = str(edge[0]).replace('_', ' ')
            tgt_name = str(edge[1]).replace('_', ' ')
            weight = float(edge[2])
            edge_descs.append(EXPLANATION_TEMPLATES['edge_added'].format(
                source_var=src_name, target_var=tgt_name, weight=weight
            ))
            
        for edge in removed:
            # Edge format from ShockDetector: (src_name: str, tgt_name: str)
            src_name = str(edge[0]).replace('_', ' ')
            tgt_name = str(edge[1]).replace('_', ' ')
            edge_descs.append(EXPLANATION_TEMPLATES['edge_removed'].format(
                source_var=src_name, target_var=tgt_name
            ))
            
        edges_str = " and ".join(edge_descs)
        
        if self.mode == 'llm':
            llm_prefix = "[LLM mode enabled - Using API for generation] "
            return llm_prefix + EXPLANATION_TEMPLATES['shock_detected'].format(
                severity_label=severity_label,
                timestep=timestep,
                edge_descriptions=edges_str
            )
            
        return EXPLANATION_TEMPLATES['shock_detected'].format(
            severity_label=severity_label,
            timestep=timestep,
            edge_descriptions=edges_str
        )

    def generate_action_explanation(self, action: np.ndarray, causal_delta: dict, reward_before: float, reward_after: float, causal_reasoning: dict) -> str:
        """
        Explains WHY the RL agent took this specific action, grounded in the causal graph change.
        
        Args:
            action (np.ndarray): Action taken by the RL agent.
            causal_delta (dict): Graph changes contextualizing the action.
            reward_before (float): Reward before action.
            reward_after (float): Reward after action.
            causal_reasoning (dict): Internal reasoning data mapping causal logic to action.
            
        Returns:
            str: Natural language explanation of the action.
        """
        var_names = config.VARIABLES['names']
        controllable_idx = config.VARIABLES.get('controllable', [])
        
        actions_taken = []
        # Support variable length action arrays (assuming they map to controllable indices)
        for i, val in enumerate(action):
            if abs(val) > 1e-4:
                # Fallback to index i if not enough controllable indices
                idx = controllable_idx[i] if i < len(controllable_idx) else i
                desc = format_action_description(idx, float(val), var_names)
                actions_taken.append(desc)
                
        action_desc = ", ".join(actions_taken) if actions_taken else "taking no significant action"
        
        if self.mode == 'llm':
            # TODO: Implement LLM inference
            llm_prefix = "[LLM mode enabled] "
            return llm_prefix + EXPLANATION_TEMPLATES['action_taken'].format(
                action_description=action_desc
            )
            
        return EXPLANATION_TEMPLATES['action_taken'].format(
            action_description=action_desc
        )

    def generate_full_report(self, shock_info: dict, action: np.ndarray, causal_delta: dict, readings: np.ndarray, reward_change: float, timestep: int) -> dict:
        """
        Returns a complete diagnostic report compiling all explanations.
        
        Args:
            shock_info (dict): Info about the detected shock (e.g. from scheduling).
            action (np.ndarray): RL agent action taken.
            causal_delta (dict): Detected changes in causal graph structure.
            readings (np.ndarray): System variables readings.
            reward_change (float): Change in the RL reward metric.
            timestep (int): Current simulation timestep.
            
        Returns:
            dict: Complete report with explanation components.
        """
        shock_expl = self.generate_shock_explanation(causal_delta, readings, timestep)
        action_expl = self.generate_action_explanation(action, causal_delta, 0.0, reward_change, {})
        
        severity = causal_delta.get('severity', 0.0)
        
        report = {
            "timestamp": datetime.now().isoformat(),
            "timestep": timestep,
            "severity": self.get_severity_label(severity),
            "shock_explanation": shock_expl,
            "action_explanation": action_expl,
            "recommendations": "Monitor system closely for further drift." if severity > 0.3 else "Continue routine monitoring.",
            "audit_log_entry": f"T={timestep} | {self.get_severity_label(severity)} | {shock_expl} | {action_expl}"
        }
        
        self.explanation_history.append(report)
        return report
