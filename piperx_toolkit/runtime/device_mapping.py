"""Local camera and CAN assignments for desktop capture."""

from dataclasses import dataclass
import json
from pathlib import Path

from .paths import find_repo_root


SETTINGS_PATH = find_repo_root(__file__) / ".work" / "data-collecting" / "desktop.json"
ALIASES_PATH = SETTINGS_PATH.parents[1] / "piper-debug" / "aliases.json"
CURRENT_PROFILE = "当前"
NEW_PROFILE = "new"
SIDES = {"left": "左", "right": "右"}


def hex_id(value):
    return f"0x{value:03X}"


@dataclass(frozen=True)
class ArmPair:
    port: str
    follower: int
    leader: int | None


def load_device_settings(path=SETTINGS_PATH):
    if path is None or not path.is_file():
        return {}
    settings = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(settings, dict):
        raise ValueError("本机设备配置格式错误")
    return settings


def save_device_settings(settings, path=SETTINGS_PATH):
    if path is None:
        raise ValueError("未指定设备配置文件路径")
    if not isinstance(settings, dict):
        raise ValueError("本机设备配置格式错误")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp")
    content = json.dumps(settings, ensure_ascii=False, indent=2) + "\n"
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(target)
    return target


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
                target = settings.get(f"{side}_target")
                pairs[side] = ArmPair(port, int(follower, 16), int(target, 16) if target is not None else None)
            except (AttributeError, KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{SIDES[side]}主从配置格式错误") from error
    return pairs


def fixed_arm_pairs(settings):
    return arm_pairs(settings) if settings.get("fixed") is True else {}


def load_aliases(path=ALIASES_PATH):
    if not path.is_file():
        return {}
    aliases = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(aliases, dict) or any(not isinstance(name, str) for name in aliases.values()):
        raise ValueError("机械臂别名格式错误")
    return {int(arm_id, 16): name for arm_id, name in aliases.items()}
