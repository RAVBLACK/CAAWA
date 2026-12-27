"""Supervised behavioral cloning (imitation learning) warm-start for PPO actor.

Collects demonstrations from ``CAAWAOptimizerStrategy`` on TRAINING seeds only
and trains the SB3 PPO policy's actor weights directly on CUDA using PyTorch
MSE loss. At inference time, the resulting PPO network runs completely
independently without the expert teacher.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np

from algorithms import CAAWAOptimizerConfig, CAAWAOptimizerStrategy

from .env import SmartIrrigationEnv


def collect_expert_demonstrations(
    env: SmartIrrigationEnv,
    num_episodes: int = 80,
    seed_pool: tuple[int, ...] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Roll out ``CAAWAOptimizerStrategy`` (balanced) to collect (obs, action) pairs."""
    obs_list: list[np.ndarray] = []
    act_list: list[np.ndarray] = []

    teacher = CAAWAOptimizerStrategy(CAAWAOptimizerConfig.from_fairness_mode("balanced"))

    for ep in range(num_episodes):
        ep_seed = int(seed_pool[ep % len(seed_pool)]) if seed_pool else (5000 + ep)
        obs, _info = env.reset(seed=ep_seed)
        teacher.reset_history()
        done = False
        while not done:
            plots, reqs, avail, f_rain, f_conf = env.get_current_context()
            teacher.set_rainfall_forecast(f_rain, f_conf)
            # Pass shallow copies so teacher never reads ground truth inside env
            obs_plots = []
            for p in plots:
                pc = copy.copy(p)
                obs_plots.append(pc)
            allocs = teacher.allocate(obs_plots, reqs, avail)
            action = np.array(
                [
                    float(allocs[p.plot_id] / reqs[p.plot_id]) if reqs[p.plot_id] > 1e-6 else 0.0
                    for p in plots
                ],
                dtype=np.float32,
            )
            action = np.clip(action, 0.0, 1.0)
            obs_list.append(obs.copy())
            act_list.append(action)
            obs, _reward, term, trunc, _info = env.step(action)
            done = term or trunc

    return np.stack(obs_list, axis=0), np.stack(act_list, axis=0)


def pretrain_ppo_actor_with_bc(
    model: Any,
    obs_arr: np.ndarray,
    act_arr: np.ndarray,
    epochs: int = 25,
    batch_size: int = 128,
    lr: float = 1e-3,
    device: str = "cuda",
) -> dict[str, Any]:
    """Train SB3 PPO policy's actor mean head via supervised MSE on GPU/CPU."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    policy = model.policy
    policy.to(device)
    policy.train()

    obs_t = torch.tensor(obs_arr, dtype=torch.float32, device=device)
    act_t = torch.tensor(act_arr, dtype=torch.float32, device=device)
    dataset = TensorDataset(obs_t, act_t)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
    loss_fn = torch.nn.MSELoss()

    history_losses: list[float] = []
    for _epoch in range(epochs):
        epoch_loss = 0.0
        count = 0
        for bx, by in loader:
            optimizer.zero_grad()
            features = policy.extract_features(bx)
            latent_pi, _latent_vf = policy.mlp_extractor(features)
            pred_mean = policy.action_net(latent_pi)
            loss = loss_fn(pred_mean, by)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item()) * len(bx)
            count += len(bx)
        history_losses.append(epoch_loss / max(1, count))

    return {
        "num_samples": int(len(obs_arr)),
        "epochs": epochs,
        "initial_mse": round(history_losses[0], 6),
        "final_mse": round(history_losses[-1], 6),
        "loss_curve": [round(x, 6) for x in history_losses],
        "device_used": str(next(policy.parameters()).device),
    }
