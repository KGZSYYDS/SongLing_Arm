"""Local camera and CAN assignments shared by the two desktop tools."""

from dataclasses import dataclass
import json
from pathlib import Path


SETTINGS_PATH = Path(__file__).resolve().parents[1] / ".work" / "data-collecting" / "desktop.json"
CURRENT_PROFILE = "当前"
NEW_PROFILE = "new"
SIDES = {"left": "左", "right": "右"}


@dataclass(frozen=True)
class ArmPair:
    port: str
    follower: int
    leader: int


def load_device_settings(path=SETTINGS_PATH):
    if path is None or not path.is_file():
        return {}
    settings = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(settings, dict):
        raise ValueError("本机设备配置格式错误")
    return settings


def device_profiles(path):
    if path is None:
        return {}
    profiles = {CURRENT_PROFILE: path}
    profiles.update({file.stem: file for file in sorted((path.parent / "profiles").glob("*.json"))
                     if file.stem not in (CURRENT_PROFILE, NEW_PROFILE)})
    return profiles


def arm_pairs(settings):
    pairs = {}
    for side in SIDES:
        key = settings.get(side)
        if key:
            try:
                port, follower = key.rsplit(":", 1)
                if not port:
                    raise ValueError("USB-CAN")
                pairs[side] = ArmPair(port, int(follower, 16), int(settings[f"{side}_target"], 16))
            except (AttributeError, KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{SIDES[side]}主从配置格式错误") from error
    return pairs


def fixed_arm_pairs(settings):
    return arm_pairs(settings) if settings.get("fixed") is True else {}
