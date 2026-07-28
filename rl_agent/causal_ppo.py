import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.distributions import Normal

from .policy_network import CausalMaskedNetwork

class CausalPPOAgent:
    """
    A standalone Proximal Policy Optimization (PPO) agent with causal masking.
    
    This agent uses a custom policy network that dynamically masks input variables
    based on the causal graph (adjacency matrix) to ensure only relevant variables
    influence each action dimension.
    """
    def __init__(self, config):
        """
        Initialize the PPO agent.
        
        Args:
            config (dict): Configuration dictionary containing RL parameters (RL_CONFIG).
        """
        self.config = config
        
        # RL hyperparameters
        self.lr = config.get('learning_rate', 3e-4)
        self.gamma = config.get('gamma', 0.99)
        self.clip_range = config.get('clip_range', 0.2)
        self.ent_coef = config.get('ent_coef', 0.01)
        self.n_epochs = config.get('n_epochs', 10)
        self.batch_size = config.get('batch_size', 64)
        
        # Device configuration
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize policy network
        self.policy = CausalMaskedNetwork(
            hidden_sizes=config.get('hidden_sizes', [128, 64])
        ).to(self.device)
        
        self.optimizer = optim.Adam(self.policy.parameters(), lr=self.lr)
        
        # Tracking metrics
        self.training_metrics = {
            "actor_loss": [],
            "critic_loss": [],
            "entropy_loss": [],
            "total_loss": []
        }
        
        # Current causal adjacency matrix
        self.current_adjacency = None

    def select_action(self, observation):
        """
        Select an action given an observation.
        
        Args:
            observation (np.ndarray): The observation vector.
            
        Returns:
            action (np.ndarray): The selected action.
            log_prob (np.ndarray): Log probability of the action.
            value (np.ndarray): Estimated value of the state.
        """
        self.policy.eval()
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(observation).to(self.device)
            if obs_tensor.dim() == 1:
                obs_tensor = obs_tensor.unsqueeze(0)
                
            action_mean, action_log_std, value = self.policy(obs_tensor)
            action_std = torch.exp(action_log_std)
            
            dist = Normal(action_mean, action_std)
            action = dist.sample()
            
            # Action is bounded by Tanh in the policy network, but sampling could exceed
            # if we sample from Normal. However, our mean is bounded [-1, 1].
            # For strict bounds, one might use a squashed distribution, but for standard PPO
            # we just clip or use the mean for inference.
            log_prob = dist.log_prob(action).sum(dim=-1)
            
        return action.cpu().numpy()[0], log_prob.cpu().numpy()[0], value.cpu().numpy()[0]

    def update_causal_mask(self, new_adjacency: np.ndarray):
        """
        Update the causal mask.
        
        This is called when a structural break/shock is detected and the causal graph changes.
        Because the adjacency matrix is passed as part of the observation in our design, 
        the network dynamically adapts its mask on the next forward pass.
        This method allows the agent to update its internal knowledge or perform any
        necessary warm-start adaptations.
        
        Args:
            new_adjacency (np.ndarray): The new 10x10 adjacency matrix.
        """
        self.current_adjacency = new_adjacency
        print(f"[CausalPPO] Causal mask updated. Network will adapt dynamically on next observation.")
        # No full retrain needed! The weights are preserved (warm start), 
        # and the new adjacency matrix (when passed in observation) will change the active inputs.

    def train_step(self, observations, actions, old_log_probs, returns, advantages):
        """
        Perform a single PPO update step.
        
        Args:
            observations (np.ndarray): Batch of observations.
            actions (np.ndarray): Batch of actions.
            old_log_probs (np.ndarray): Batch of old log probabilities.
            returns (np.ndarray): Batch of returns (advantages + values).
            advantages (np.ndarray): Batch of normalized advantages.
        """
        self.policy.train()
        
        obs_tensor = torch.FloatTensor(observations).to(self.device)
        actions_tensor = torch.FloatTensor(actions).to(self.device)
        old_log_probs_tensor = torch.FloatTensor(old_log_probs).to(self.device)
        returns_tensor = torch.FloatTensor(returns).to(self.device)
        advantages_tensor = torch.FloatTensor(advantages).to(self.device)
        
        dataset_size = obs_tensor.shape[0]
        indices = np.arange(dataset_size)
        
        epoch_actor_loss = 0
        epoch_critic_loss = 0
        epoch_entropy_loss = 0
        
        for _ in range(self.n_epochs):
            np.random.shuffle(indices)
            
            for start_idx in range(0, dataset_size, self.batch_size):
                end_idx = start_idx + self.batch_size
                batch_idx = indices[start_idx:end_idx]
                
                b_obs = obs_tensor[batch_idx]
                b_actions = actions_tensor[batch_idx]
                b_old_log_probs = old_log_probs_tensor[batch_idx]
                b_returns = returns_tensor[batch_idx]
                b_advantages = advantages_tensor[batch_idx]
                
                # Forward pass
                action_mean, action_log_std, value = self.policy(b_obs)
                action_std = torch.exp(action_log_std)
                dist = Normal(action_mean, action_std)
                
                new_log_probs = dist.log_prob(b_actions).sum(dim=-1)
                entropy = dist.entropy().sum(dim=-1).mean()
                
                # Ratio
                ratio = torch.exp(new_log_probs - b_old_log_probs)
                
                # Actor loss (Clipped surrogate objective)
                surr1 = ratio * b_advantages
                surr2 = torch.clamp(ratio, 1.0 - self.clip_range, 1.0 + self.clip_range) * b_advantages
                actor_loss = -torch.min(surr1, surr2).mean()
                
                # Critic loss (MSE)
                critic_loss = nn.MSELoss()(value.squeeze(-1), b_returns)
                
                # Total loss
                loss = actor_loss + 0.5 * critic_loss - self.ent_coef * entropy
                
                # Optimize
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=0.5)
                self.optimizer.step()
                
                epoch_actor_loss += actor_loss.item()
                epoch_critic_loss += critic_loss.item()
                epoch_entropy_loss += entropy.item()
                
        num_batches = self.n_epochs * (dataset_size // self.batch_size + 1)
        self.training_metrics["actor_loss"].append(epoch_actor_loss / num_batches)
        self.training_metrics["critic_loss"].append(epoch_critic_loss / num_batches)
        self.training_metrics["entropy_loss"].append(epoch_entropy_loss / num_batches)

    def get_action_explanations(self, observation=None) -> dict:
        """
        Returns which causal variables influenced each action decision.
        """
        if observation is None:
            # Create a dummy observation with the current adjacency matrix if available
            if self.current_adjacency is not None:
                observation = np.zeros(110)
                observation[10:] = self.current_adjacency.flatten()
            else:
                return {}
                
        return self.policy.get_action_explanations(observation)
