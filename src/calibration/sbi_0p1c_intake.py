"""Compatibility exports; source registration now lives in sbi_0p1c_observation."""

from calibration.sbi_0p1c_observation import register_inputs, sha256

__all__ = ("register_inputs", "sha256")
