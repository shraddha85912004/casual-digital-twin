import os
import sys
import numpy as np
import scipy.linalg as slin
import scipy.optimize as sopt

# Add parent directory to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

def compute_acyclicity(W: np.ndarray) -> float:
    """
    Compute the acyclicity constraint h(W) = tr(e^{W ◦ W}) - d.
    
    Args:
        W (np.ndarray): Weighted adjacency matrix of shape (d, d).
        
    Returns:
        float: Acyclicity violation measure (0 if a perfect DAG).
    """
    d = W.shape[0]
    E = slin.expm(W * W)  # Hadamard product
    return np.trace(E) - d

class NOTEARS:
    """
    A lightweight implementation of the NOTEARS algorithm for continuous DAG structure learning.
    Optimizes: min_{W} 0.5/n * ||X - XW||_F^2 + lambda * ||W||_1
    Subject to: tr(e^{W ◦ W}) - d = 0
    """
    def __init__(self):
        self.lambda_l1 = config.CAUSAL_DISCOVERY["lambda_l1"]
        self.max_iter = config.CAUSAL_DISCOVERY["max_iter"]
        self.h_tol = config.CAUSAL_DISCOVERY["h_tol"]
        self.w_threshold = config.CAUSAL_DISCOVERY["w_threshold"]
        self.rho_max = config.CAUSAL_DISCOVERY["rho_max"]

    def fit(self, X: np.ndarray) -> np.ndarray:
        """
        Fit the causal graph to the data X using the augmented Lagrangian method.
        
        Args:
            X (np.ndarray): Data matrix of shape (n_samples, d_variables).
            
        Returns:
            np.ndarray: Weighted adjacency matrix W of shape (d, d).
        """
        n, d = X.shape
        w_est, rho, alpha, h = np.zeros(2 * d * d), 1.0, 0.0, np.inf
        # Bounds: W_ij >= 0, W_ii = 0 (for both W+ and W-)
        bnds = [(0, 0) if i == j else (0, None) for _ in range(2) for i in range(d) for j in range(d)]

        def _loss(W):
            M = X @ W
            R = X - M
            loss = 0.5 / n * (R ** 2).sum()
            G_loss = - 1.0 / n * X.T @ R
            return loss, G_loss

        def _h(W):
            E = slin.expm(W * W)
            h = np.trace(E) - d
            G_h = E.T * 2 * W
            return h, G_h

        def _func(w):
            W = (w[:d * d] - w[d * d:]).reshape([d, d])
            loss, G_loss = _loss(W)
            h_val, G_h = _h(W)
            
            obj = loss + 0.5 * rho * h_val * h_val + alpha * h_val + self.lambda_l1 * w.sum()
            G_smooth = G_loss + (rho * h_val + alpha) * G_h
            
            g_obj = np.concatenate([G_smooth.flatten() + self.lambda_l1,
                                    -G_smooth.flatten() + self.lambda_l1], axis=0)
            return obj, g_obj

        for _ in range(self.max_iter):
            w_new, h_new = None, None
            while rho < self.rho_max:
                sol = sopt.minimize(_func, w_est, method='L-BFGS-B', jac=True, bounds=bnds)
                w_new = sol.x
                W_new = (w_new[:d * d] - w_new[d * d:]).reshape([d, d])
                h_new, _ = _h(W_new)
                if h_new > 0.25 * h:
                    rho *= 10
                else:
                    break
            
            w_est, h = w_new, h_new
            alpha += rho * h
            
            if h <= self.h_tol or rho >= self.rho_max:
                break

        W_est = (w_est[:d * d] - w_est[d * d:]).reshape([d, d])
        W_est[np.abs(W_est) < self.w_threshold] = 0
        return W_est
