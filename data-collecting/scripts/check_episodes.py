#!/usr/bin/env python3
"""使用采集机 .venv 批量质检 data/episode-*.sqlite3，校验口径与 vla/scripts/prepare_data.py 一致。"""
from __future__ import annotations

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys
from typing import Any

import cv2
import numpy as np

CAMERAS = ("front", "left_wrist", "right_wrist")
ARMS = ("left", "right")
DEFAULT_SOURCE = Path(__file__).resolve().parents[2] / "data"


def _connect_readonly(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def check_episode(
    path: Path,
    *,
    allow_mock: bool = False,
    max_gap_ms: float = 100.0,
) -> dict[str, Any]:
    """按训练准备硬门槛检查单个 SQLite episode，返回结构化质检结果。"""
    resolved = path.resolve()
    result: dict[str, Any] = {
        "id": resolved.stem,
        "path": str(resolved),
        "ok": False,
        "errors": [],
    }
    errors: list[str] = result["errors"]

    if not resolved.is_file():
        errors.append("文件不存在")
        return result

    try:
        with closing(_connect_readonly(resolved)) as db:
            integrity = db.execute("PRAGMA integrity_check").fetchone()
            if not integrity or integrity[0] != "ok":
                errors.append(f"SQLite 完整性校验失败: {integrity}")
                return result

            meta_row = db.execute("SELECT value FROM metadata").fetchone()
            if meta_row is None:
                errors.append("缺少 metadata 表记录")
                return result
            metadata = json.loads(meta_row[0])

            if metadata.get("mock") and not allow_mock:
                errors.append("mock 录制不能作为真实训练数据")

            rows = db.execute("SELECT idx, timestamp, value FROM samples ORDER BY idx").fetchall()
            expected_frames = metadata.get("frames")
            if len(rows) != expected_frames or len(rows) < 2:
                errors.append(f"帧数异常: 实际 {len(rows)}，metadata 记录 {expected_frames}")
                return result

            max_skew_ms = float(metadata.get("max_skew_ms", 35.0))
            max_gripper_skew_ms = float(metadata.get("max_gripper_skew_ms", max_skew_ms))
            width = int(metadata.get("width", 640))
            height = int(metadata.get("height", 480))

            stamps: list[float] = []
            skews_ms: list[float] = []
            clocks: dict[str, set[str]] = {cam: set() for cam in CAMERAS}
            checked_images: set[tuple[str, int]] = set()
            left_grip: list[float] = []
            right_grip: list[float] = []
            unpaired_frames = 0
            noncontiguous = 0
            skew_violations = 0
            corrupt_images = 0
            invalid_arms = 0
            target_complete = 0

            for expected_idx, (idx, timestamp, payload) in enumerate(rows):
                sample = json.loads(payload)
                if idx != expected_idx:
                    noncontiguous += 1
                if not sample.get("paired") or sample.get("missing"):
                    unpaired_frames += 1
                if abs(timestamp - sample.get("time", float("nan"))) > 1e-6:
                    errors.append(f"第 {idx} 帧时间戳列与 JSON 内不一致")
                    break

                stamps.append(float(timestamp))

                cameras = sample.get("cameras", {})
                for cam in CAMERAS:
                    frame = cameras.get(cam)
                    if not isinstance(frame, dict):
                        corrupt_images += 1
                        continue
                    clocks[cam].add(str(frame.get("clock", "unknown")))
                    skew = abs(float(frame["time"]) - float(timestamp)) * 1000.0
                    skews_ms.append(skew)
                    if skew > max_skew_ms + 0.01:
                        skew_violations += 1
                    key = (cam, int(frame["number"]))
                    if key not in checked_images:
                        img_row = db.execute(
                            "SELECT jpeg FROM images WHERE camera=? AND seq=?", key
                        ).fetchone()
                        image = (
                            None
                            if img_row is None
                            else cv2.imdecode(np.frombuffer(img_row[0], np.uint8), cv2.IMREAD_COLOR)
                        )
                        if image is None or image.shape != (height, width, 3):
                            corrupt_images += 1
                        else:
                            checked_images.add(key)

                arms = sample.get("arms", {})
                arm_ok = True
                for side in ARMS:
                    arm = arms.get(side)
                    if not isinstance(arm, dict):
                        arm_ok = False
                        continue
                    axes = np.asarray(arm.get("axes", []), dtype=np.float64)
                    if axes.shape != (7,) or not np.isfinite(axes).all() or arm.get("gripper_unit") != "mm":
                        arm_ok = False
                    else:
                        (left_grip if side == "left" else right_grip).append(float(axes[6]))
                    for kind, tol in (("joint", max_skew_ms), ("gripper", max_gripper_skew_ms)):
                        t_val = arm.get(f"{kind}_time")
                        if t_val is None or not np.isfinite(float(t_val)):
                            arm_ok = False
                            continue
                        skew = abs(float(t_val) - float(timestamp)) * 1000.0
                        skews_ms.append(skew)
                        if skew > tol + 0.01:
                            skew_violations += 1
                if not arm_ok:
                    invalid_arms += 1

                targets = sample.get("targets", {})
                if all(
                    isinstance(targets.get(side), dict)
                    and len(targets[side].get("axes", [])) == 7
                    and all(v is not None and np.isfinite(float(v)) for v in targets[side]["axes"])
                    and targets[side].get("gripper_unit") == "mm"
                    for side in ARMS
                ):
                    target_complete += 1

            stamps_arr = np.asarray(stamps, dtype=np.float64)
            dt_ms = np.diff(stamps_arr) * 1000.0 if len(stamps_arr) >= 2 else np.asarray([], dtype=np.float64)
            monotonic_ok = bool(np.isfinite(stamps_arr).all() and len(dt_ms) > 0 and (dt_ms > 0).all())
            max_dt_ms = float(dt_ms.max()) if len(dt_ms) > 0 else float("inf")
            median_fps = float(1000.0 / np.median(dt_ms)) if monotonic_ok else 0.0
            duration_s = float(stamps_arr[-1] - stamps_arr[0]) if len(stamps_arr) >= 2 else 0.0

            if noncontiguous:
                errors.append(f"存在 {noncontiguous} 处非连续帧序号")
            if unpaired_frames:
                errors.append(f"存在 {unpaired_frames} 帧未完整配对")
            if skew_violations:
                errors.append(f"存在 {skew_violations} 处同步偏差超出容差")
            if corrupt_images:
                errors.append(f"存在 {corrupt_images} 张缺失或损坏图像")
            if invalid_arms:
                errors.append(f"存在 {invalid_arms} 帧机械臂状态无效或单位非 mm")
            if not monotonic_ok:
                errors.append("时间戳非单调递增或含非法值")
            elif max_dt_ms > max_gap_ms:
                errors.append(f"最大相邻帧间隔 {max_dt_ms:.2f} ms 超过 {max_gap_ms:.1f} ms")

            result.update(
                {
                    "ok": len(errors) == 0,
                    "frames": len(rows),
                    "duration_s": round(duration_s, 2),
                    "median_fps": round(median_fps, 2),
                    "max_frame_gap_ms": round(max_dt_ms, 2) if np.isfinite(max_dt_ms) else None,
                    "max_skew_ms": round(max(skews_ms), 2) if skews_ms else None,
                    "decoded_unique_images": len(checked_images),
                    "complete_targets": target_complete,
                    "camera_clocks": {cam: sorted(vals) for cam, vals in clocks.items()},
                    "left_gripper_mm": [round(min(left_grip), 2), round(max(left_grip), 2)] if left_grip else None,
                    "right_gripper_mm": [round(min(right_grip), 2), round(max(right_grip), 2)] if right_grip else None,
                }
            )
    except (OSError, sqlite3.Error, ValueError, KeyError, TypeError) as exc:
        errors.append(f"读取异常: {exc}")

    return result


def check_source(
    source: Path,
    *,
    allow_mock: bool = False,
    max_gap_ms: float = 100.0,
) -> dict[str, Any]:
    """检查单个文件或目录下的所有 episode-*.sqlite3。"""
    resolved = source.resolve()
    if resolved.is_file():
        files = [resolved]
    elif resolved.is_dir():
        files = sorted(resolved.glob("episode-*.sqlite3"))
    else:
        return {"ok": False, "source": str(resolved), "total": 0, "passed": 0, "failed": 0, "episodes": [],
                "error": "路径不存在"}

    episodes = [check_episode(path, allow_mock=allow_mock, max_gap_ms=max_gap_ms) for path in files]
    passed = sum(1 for item in episodes if item["ok"])
    failed = len(episodes) - passed
    return {
        "ok": len(episodes) > 0 and failed == 0,
        "source": str(resolved),
        "total": len(episodes),
        "passed": passed,
        "failed": failed,
        "episodes": episodes,
    }


def _print_summary(report: dict[str, Any]) -> None:
    if report.get("error"):
        print(f"[失败] {report['source']}: {report['error']}", file=sys.stderr)
        return
    if report["total"] == 0:
        print(f"[提示] 在 {report['source']} 下未找到 episode-*.sqlite3")
        return
    header = f"{'Episode':<32} {'结果':<6} {'帧数':>6} {'时长(s)':>7} {'FPS':>6} {'最大间隔ms':>10} {'最大偏差ms':>10} {'唯一图':>6}"
    print(header)
    print("-" * len(header))
    for ep in report["episodes"]:
        status = "PASS" if ep["ok"] else "FAIL"
        frames = ep.get("frames", 0)
        duration = ep.get("duration_s", 0.0)
        fps = ep.get("median_fps", 0.0)
        gap = ep.get("max_frame_gap_ms")
        skew = ep.get("max_skew_ms")
        imgs = ep.get("decoded_unique_images", 0)
        gap_s = f"{gap:.2f}" if gap is not None else "—"
        skew_s = f"{skew:.2f}" if skew is not None else "—"
        print(f"{ep['id']:<32} {status:<6} {frames:>6} {duration:>7.2f} {fps:>6.2f} {gap_s:>10} {skew_s:>10} {imgs:>6}")
        if ep["errors"]:
            for err in ep["errors"]:
                print(f"    -> {err}")
    print("-" * len(header))
    print(f"合计: {report['total']} 条，通过 {report['passed']} 条，失败 {report['failed']} 条。")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="批量质检 PiPER SQLite 录制数据。")
    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_SOURCE,
        help=f"待检查的目录或单个 .sqlite3 文件（默认：{DEFAULT_SOURCE}）",
    )
    parser.add_argument("--max-gap-ms", type=float, default=100.0, help="相邻帧最大允许时间间隔（毫秒）")
    parser.add_argument("--allow-mock", action="store_true", help="允许检查 mock 录制（默认拒绝）")
    parser.add_argument("--json", action="store_true", help="以 JSON 格式输出完整报告")
    args = parser.parse_args(argv)

    report = check_source(args.source, allow_mock=args.allow_mock, max_gap_ms=args.max_gap_ms)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        _print_summary(report)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
