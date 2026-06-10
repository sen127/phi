import numpy as np
import os
import json

class WorldVectorModel:
    """
    A simple 100-dimensional World Embedding model implemented in NumPy.
    Architecture:
    Input (N) -> Hidden (100) -> Output (M actions + risk/reward/impact)
    """
    def __init__(self, input_dim: int, action_dim: int):
        self.input_dim = input_dim
        self.hidden_dim = 100
        self.action_dim = action_dim
        self.output_dim = action_dim + 3 # actions + risk, reward, impact
        
        # Initialize weights
        self.W1 = np.random.randn(input_dim, self.hidden_dim) * 0.01
        self.b1 = np.zeros((1, self.hidden_dim))
        self.W2 = np.random.randn(self.hidden_dim, self.output_dim) * 0.01
        self.b2 = np.zeros((1, self.output_dim))
        
    def forward(self, X):
        # Ensure X is a 2D array
        if X.ndim == 1:
            X = X.reshape(1, -1)
            
        self.z1 = np.dot(X, self.W1) + self.b1
        self.h = np.tanh(self.z1) # Hidden state is the World Vector
        self.z2 = np.dot(self.h, self.W2) + self.b2
        
        # Action probabilities (softmax)
        exp_z2 = np.exp(self.z2[:, :self.action_dim] - np.max(self.z2[:, :self.action_dim], axis=1, keepdims=True))
        probs = exp_z2 / np.sum(exp_z2, axis=1, keepdims=True)
        
        # Other scores (sigmoid)
        scores = 1 / (1 + np.exp(-self.z2[:, self.action_dim:]))
        
        return probs, scores, self.h

    def train_step(self, X, y_action, y_reward, lr=0.01):
        """
        Simple gradient descent step.
        y_action is expected to be a one-hot vector or class index.
        """
        if X.ndim == 1: X = X.reshape(1, -1)
        
        probs, scores, h = self.forward(X)
        
        # Backprop for actions (cross-entropy)
        dz2_actions = probs.copy()
        dz2_actions[0, y_action] -= 1
        
        # Backprop for reward (MSE on the second score index)
        # Assuming scores: [risk, reward, impact]
        dz2_scores = np.zeros_like(scores)
        dz2_scores[0, 1] = (scores[0, 1] - y_reward) * scores[0, 1] * (1 - scores[0, 1])
        
        dz2 = np.hstack([dz2_actions, dz2_scores])
        
        dW2 = np.dot(h.T, dz2)
        db2 = np.sum(dz2, axis=0, keepdims=True)
        
        dh = np.dot(dz2, self.W2.T)
        dz1 = dh * (1 - h**2) # derivative of tanh
        
        dW1 = np.dot(X.T, dz1)
        db1 = np.sum(dz1, axis=0, keepdims=True)
        
        # Update
        self.W1 -= lr * dW1
        self.b1 -= lr * db1
        self.W2 -= lr * dW2
        self.b2 -= lr * db2

    def save(self, path):
        data = {
            "W1": self.W1.tolist(),
            "b1": self.b1.tolist(),
            "W2": self.W2.tolist(),
            "b2": self.b2.tolist(),
            "input_dim": self.input_dim,
            "action_dim": self.action_dim
        }
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as f:
            json.dump(data, f)

    @classmethod
    def load(cls, path):
        with open(path, 'r') as f:
            data = json.load(f)
        model = cls(data["input_dim"], data["action_dim"])
        model.W1 = np.array(data["W1"])
        model.b1 = np.array(data["b1"])
        model.W2 = np.array(data["W2"])
        model.b2 = np.array(data["b2"])
        return model
