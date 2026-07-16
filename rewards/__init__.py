"""
Rewards package for the Trustworthy Medical FL system.

Exports
-------
- ``RewardEngine`` -- distributes rewards based on contributions, fairness,
  and reliability.
- ``RewardReport`` -- structured output of reward computation.
"""

from rewards.reward_engine import RewardEngine, RewardReport

__all__ = [
    "RewardEngine",
    "RewardReport",
]
