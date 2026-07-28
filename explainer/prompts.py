"""
System prompts and templates for the explanation engine.
"""

SYSTEM_PROMPT = """You are an expert industrial AI safety officer and causal inference specialist.
Your task is to provide clear, actionable, and audit-ready explanations of changes in a manufacturing process's causal structure and the resulting corrective actions taken by the RL agent.
Your tone should be professional, technical, and precise."""

EXPLANATION_TEMPLATES = {
    'shock_detected': "ALERT [{severity_label}]: Structural break detected at timestep {timestep}. My causal inference engine has identified that {edge_descriptions}.",
    'action_taken': "I am {action_description} to compensate for the structural changes and optimize the target metric.",
    'edge_added': "{source_var} now directly impacts {target_var} (causal strength: {weight:.2f}), which was previously independent",
    'edge_removed': "{source_var} no longer impacts {target_var} (previously connected)",
    'recovery': "STATUS [NORMAL]: System has recovered from recent shocks and stabilized.",
    'normal_operation': "STATUS [NORMAL]: Routine operation. No structural breaks detected in the causal graph."
}

SEVERITY_LABELS = {
    0.0: "LOW",
    0.3: "MEDIUM",
    0.5: "HIGH",
    0.8: "CRITICAL"
}

def format_edge_description(source_var: str, target_var: str, weight: float) -> str:
    """
    Returns a human-readable edge description.
    e.g., 'ambient humidity (0.65) → material density'
    """
    return f"{source_var.replace('_', ' ')} ({weight:.2f}) \u2192 {target_var.replace('_', ' ')}"

def format_action_description(action_idx: int, action_value: float, var_names: list) -> str:
    """
    Returns a human-readable action description.
    e.g., 'Decreased welding temperature by 5.2%'
    """
    direction = "Increased" if action_value >= 0 else "Decreased"
    var_name = var_names[action_idx].replace('_', ' ')
    return f"{direction} {var_name} by {abs(action_value):.1f}%"
