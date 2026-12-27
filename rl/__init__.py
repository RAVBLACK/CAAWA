"""Deep Reinforcement Learning (PPO + MLP) irrigation control package (Task 12)."""

from .env import NUM_GLOBAL_FEATURES, NUM_PLOT_FEATURES, SmartIrrigationEnv, build_observation_vector, decode_action_to_allocations
from .ppo_controller import PPOAllocationController
from .reward import RewardConfig, compute_step_reward
from .utils import HELD_OUT_TEST_SEEDS, TRAIN_SEEDS, VALIDATION_SEEDS, print_gpu_diagnostics, select_device

__all__ = [
    "HELD_OUT_TEST_SEEDS",
    "NUM_GLOBAL_FEATURES",
    "NUM_PLOT_FEATURES",
    "PPOAllocationController",
    "RewardConfig",
    "SmartIrrigationEnv",
    "TRAIN_SEEDS",
    "VALIDATION_SEEDS",
    "build_observation_vector",
    "compute_step_reward",
    "decode_action_to_allocations",
    "print_gpu_diagnostics",
    "select_device",
]
