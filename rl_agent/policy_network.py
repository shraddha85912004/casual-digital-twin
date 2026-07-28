import torch
import torch.nn as nn
import numpy as np

class CausalMaskedNetwork(nn.Module):
    """
    A custom PyTorch policy network with causal masking.
    
    The observation vector contains both the sensor values and the flattened
    adjacency matrix. The adjacency matrix is used to mask the inputs for each
    action dimension so that only causally-relevant variables are attended to.
    """
    def __init__(self, obs_dim=110, num_vars=10, num_actions=5, 
                 controllable_indices=[0, 2, 3, 5, 6], hidden_sizes=[128, 64]):
        super(CausalMaskedNetwork, self).__init__()
        
        self.obs_dim = obs_dim
        self.num_vars = num_vars
        self.num_actions = num_actions
        self.controllable_indices = controllable_indices
        self.hidden_sizes = hidden_sizes
        
        # Actor network: takes the concatenated masked inputs (num_actions * num_vars)
        actor_layers = []
        in_size = num_actions * num_vars
        for h in hidden_sizes:
            actor_layers.append(nn.Linear(in_size, h))
            actor_layers.append(nn.ReLU())
            in_size = h
        actor_layers.append(nn.Linear(in_size, num_actions))
        actor_layers.append(nn.Tanh())
        self.actor_net = nn.Sequential(*actor_layers)
        
        # Critic network: takes the full unmasked state variables (num_vars)
        critic_layers = []
        in_size = num_vars
        for h in hidden_sizes:
            critic_layers.append(nn.Linear(in_size, h))
            critic_layers.append(nn.ReLU())
            in_size = h
        critic_layers.append(nn.Linear(in_size, 1))
        self.critic_net = nn.Sequential(*critic_layers)
        
        # Action log standard deviation (for PPO exploration)
        self.action_log_std = nn.Parameter(torch.zeros(num_actions))

    def _extract_state_and_mask(self, obs):
        """
        Extracts the state variables and creates a mask from the adjacency matrix.
        """
        # obs shape can be (batch_size, 110) or (110,)
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)
            
        # First num_vars are the state variables
        state = obs[:, :self.num_vars]
        
        # The rest is the flattened adjacency matrix
        adj_flat = obs[:, self.num_vars:]
        batch_size = obs.shape[0]
        adj = adj_flat.view(batch_size, self.num_vars, self.num_vars)
        
        # Create a mask for each controllable variable (action)
        # mask shape: (batch_size, num_vars, num_actions)
        mask = torch.zeros((batch_size, self.num_vars, self.num_actions), device=obs.device)
        
        for act_idx, var_idx in enumerate(self.controllable_indices):
            # The causes of var_idx are the non-zero entries in column var_idx
            # adj[:, :, var_idx] gives the edges coming into var_idx from all other vars
            mask[:, :, act_idx] = (adj[:, :, var_idx] != 0).float()
            # Always allow the variable to attend to itself
            mask[:, var_idx, act_idx] = 1.0
            
        return state, mask

    def forward(self, obs):
        """
        Forward pass to compute action mean, log_std, and value.
        """
        state, mask = self._extract_state_and_mask(obs)
        
        # Mask the state for each action dimension
        # state is (B, V), mask is (B, V, A)
        # We want masked_state of shape (B, V * A)
        masked_state = state.unsqueeze(2) * mask  # shape: (B, V, A)
        
        # Flatten to (B, V * A)
        actor_input = masked_state.view(state.shape[0], -1)
        
        # Compute action mean
        action_mean = self.actor_net(actor_input)
        
        # Compute value
        value = self.critic_net(state)
        
        return action_mean, self.action_log_std.expand_as(action_mean), value

    def get_action_explanations(self, obs):
        """
        Returns which causal variables influenced each action decision.
        """
        with torch.no_grad():
            _, mask = self._extract_state_and_mask(torch.tensor(obs, dtype=torch.float32))
            # mask shape is (1, num_vars, num_actions)
            mask = mask[0].cpu().numpy()
            
        explanations = {}
        for act_idx, var_idx in enumerate(self.controllable_indices):
            active_vars = np.where(mask[:, act_idx] > 0)[0].tolist()
            explanations[f"action_{act_idx}_var_{var_idx}"] = active_vars
            
        return explanations
