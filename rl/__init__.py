"""Reinforcement learning package for Super Mario Bros 1-1."""

from importlib import import_module

__all__ = [
    "ACTION_NAMES",
    "ACTION_SPACE",
    "AgentConfig",
    "MarioActorCritic",
    "MarioDDQNAgent",
    "MarioEnv",
    "MarioObserver",
    "MarioPPOAgent",
    "MarioQNet",
    "MetricLogger",
    "PPOConfig",
    "ReplayBuffer",
    "RewardConfig",
    "RolloutBuffer",
]

_AGENT_EXPORTS = {"AgentConfig", "MarioDDQNAgent", "MarioQNet", "ReplayBuffer"}
_PPO_EXPORTS = {"MarioActorCritic", "MarioPPOAgent", "PPOConfig", "RolloutBuffer"}


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    if name in _AGENT_EXPORTS:
        module = ".ddqn_agent"
    elif name in _PPO_EXPORTS:
        module = ".ppo_agent"
    elif name == "MetricLogger":
        module = ".logger"
    else:
        module = ".mario_env"
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value
