"""Shared Puppeteer policy primitives, extracted from REINFORCE_continuous.py.
OpenBMB/ChatDev puppeteer b24e6e6. Kept free of API, CUDA and config side effects.
"""
import torch
from torch import nn


class MLP_PolicyNetwork(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.fc1 = torch.nn.Linear(input_dim, 512)
        self.fc2 = torch.nn.Linear(512, 128)
        self.fc3 = torch.nn.Linear(128, 32)
        self.fc4 = torch.nn.Linear(32, output_dim)
        self.relu = torch.nn.ReLU()
        self.softmax = torch.nn.Softmax(dim=1)
        self.input_dim = input_dim
        self.output_dim = output_dim

    def forward(self, x):
        x = x.to(torch.float32)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc3(x)
        x = self.relu(x)
        x = self.fc4(x)
        x = self.softmax(x)
        return x


def calculate_returns(trajectory, gamma, device):
    returns = []
    R = 0
    for t in reversed(trajectory):
        R = t.get('reward', 0) + gamma * R
        returns.insert(0, R)
    return torch.tensor(returns, device=device)


def select_agents_by_threshold(action_probs, num, max_path, max_num_agents):
    threshold = 2/num
    selected_indices = torch.nonzero(action_probs[0] > threshold).squeeze(1)
    if len(selected_indices) == 0:
        num_to_select = min(max_path, max_num_agents)
        selected_indices = torch.multinomial(action_probs, num_to_select, replacement=False)
        return selected_indices
    else:
        probs = action_probs[0][selected_indices]
        sorted_idx = torch.argsort(probs, descending=True)
        selected_indices = selected_indices[sorted_idx]

        num_agents_to_select = min(len(selected_indices), max_path, max_num_agents)
        selected_indices = selected_indices[:num_agents_to_select]

    return selected_indices.unsqueeze(0)
