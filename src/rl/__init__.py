"""Reinforcement-learning environments for battery charging optimization.

Exports:
    LifecycleBatteryChargingEnv: The primary AlphaLIB digital twin closed-loop CMDP environment.
    BaselineBatteryChargingEnv: Historical empirical benchmark environment (deprecated).
    BatteryChargingEnv: Backwards-compatible alias to BaselineBatteryChargingEnv.
"""

from .env import BaselineBatteryChargingEnv, BatteryChargingEnv, LifecycleBatteryChargingEnv

__all__ = ["LifecycleBatteryChargingEnv", "BatteryChargingEnv", "BaselineBatteryChargingEnv"]

