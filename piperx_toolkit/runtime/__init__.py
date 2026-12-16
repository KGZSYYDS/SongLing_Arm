"""Shared runtime configuration and path discovery helpers (UI-free)."""

from .device_mapping import (
    ALIASES_PATH,
    CURRENT_PROFILE,
    NEW_PROFILE,
    SETTINGS_PATH,
    SIDES,
    ArmPair,
    arm_pairs,
    device_profiles,
    hex_id,
    load_device_settings,
    save_device_settings,
)
from .paths import (
    default_env_config,
    ensure_repo_paths,
    find_repo_root,
    openpi_client_src,
    piper_sdk_root,
    resolve_legacy_config_path,
)

__all__ = [
    "ALIASES_PATH",
    "ArmPair",
    "CURRENT_PROFILE",
    "NEW_PROFILE",
    "SETTINGS_PATH",
    "SIDES",
    "arm_pairs",
    "default_env_config",
    "device_profiles",
    "ensure_repo_paths",
    "find_repo_root",
    "hex_id",
    "load_device_settings",
    "openpi_client_src",
    "piper_sdk_root",
    "resolve_legacy_config_path",
    "save_device_settings",
]
