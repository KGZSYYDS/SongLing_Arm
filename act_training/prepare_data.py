"""Verify the PI05 data contract and cache ACT RGB images without resampling."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import time

import cv2
import numpy as np


def atomic_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def prepare_episode(entry, manifest_dir, cache, cfg):
    source = (manifest_dir / entry["source"]).resolve()
    arrays = manifest_dir / entry["arrays"]
    assert sha256(source) == entry["sha256"], source
    assert sha256(arrays) == entry["arrays_sha256"], arrays
    with np.load(arrays) as data:
        state, action, seq = [data[k] for k in ("state", "action", "image_seq")]
        timestamp = data["timestamp"]
    n = len(state)
    assert state.shape == action.shape == (n, 14)
    assert seq.shape == (n, 3) and np.isfinite(state).all() and np.isfinite(action).all()
    assert np.allclose(state[1:], action[:-1], atol=1e-6), "future feedback alignment"
    assert np.all(np.diff(timestamp) > 0), "non-monotonic timestamps"
    image_path = cache / (entry["id"] + ".images.npy")
    metadata_path = cache / (entry["id"] + ".json")
    metadata = {"id": entry["id"], "length": n, "source_sha256": entry["sha256"],
                "arrays_sha256": entry["arrays_sha256"],
                "image_shape": [n, 3, 3, cfg["image_height"], cfg["image_width"]],
                "cameras": cfg["camera_names"]}
    if not (metadata_path.exists() and image_path.exists()
            and json.loads(metadata_path.read_text()) == metadata):
        tmp = image_path.with_suffix(".tmp.npy")
        images = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8,
                                           shape=tuple(metadata["image_shape"]))
        with sqlite3.connect(source.as_uri() + "?mode=ro", uri=True) as db:
            for t in range(n):
                for camera_i, camera in enumerate(cfg["camera_names"]):
                    row = db.execute("SELECT jpeg FROM images WHERE camera=? AND seq=?",
                                     (camera, int(seq[t, camera_i]))).fetchone()
                    if row is None:
                        raise ValueError(f"Missing image {entry['id']} {t} {camera}")
                    bgr = cv2.imdecode(np.frombuffer(row[0], np.uint8), cv2.IMREAD_COLOR)
                    if bgr is None:
                        raise ValueError("JPEG decode failed")
                    rgb = cv2.cvtColor(cv2.resize(bgr, (cfg["image_width"], cfg["image_height"]),
                                                 interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                    images[t, camera_i] = rgb.transpose(2, 0, 1)
        images.flush()
        del images
        os.replace(tmp, image_path)
        atomic_json(metadata_path, metadata)
    numeric_path = cache / (entry["id"] + ".npz")
    np.savez(numeric_path, state=state, action=action, timestamp=timestamp)
    return metadata


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--config", default="config.json", type=Path)
    ap.add_argument("--cache", default="data_cache", type=Path)
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    manifest = json.loads(args.manifest.read_text())
    assert manifest["action_source"] == "future_feedback"
    assert manifest["action_shift_frames"] == 1 and manifest["fps"] == cfg["fps"]
    assert manifest["joint_unit"] == "radian" and manifest["gripper_unit"] == "meter"
    args.cache.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    start = time.monotonic()
    episodes = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(prepare_episode, e, args.manifest.parent, args.cache, cfg)
                   for e in manifest["episodes"]]
        for future in as_completed(futures):
            ep = future.result()
            episodes.append(ep)
            print(json.dumps({"prepared": len(episodes), "total": len(futures),
                              "episode": ep["id"], "frames": ep["length"]}), flush=True)
    episodes.sort(key=lambda e: e["id"])
    ids = np.random.default_rng(cfg["seed"]).permutation(len(episodes))
    val_ids = set(ids[:cfg["val_episodes"]].tolist())
    for i, ep in enumerate(episodes):
        ep["split"] = "val" if i in val_ids else "train"
    train = [np.load(args.cache / (e["id"] + ".npz"))
             for e in episodes if e["split"] == "train"]
    stats = {}
    for key in ("state", "action"):
        values = np.concatenate([e[key] for e in train]).astype(np.float64)
        stats[key + "_mean"] = values.mean(axis=0).tolist()
        stats[key + "_std"] = values.std(axis=0).clip(1e-4).tolist()
    for e in train:
        e.close()
    result = {"source_manifest": str(args.manifest.resolve()),
              "manifest_sha256": sha256(args.manifest), "action_source": "future_feedback",
              "action_shift_frames": 1, "fps": cfg["fps"], "order": manifest["order"],
              "joint_unit": "radian", "gripper_unit": "meter", "episodes": episodes,
              "stats": stats, "preparation_seconds": time.monotonic() - start}
    atomic_json(args.cache / "index.json", result)
    print(json.dumps({"complete": True, "frames": sum(e["length"] for e in episodes),
                      "seconds": result["preparation_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
