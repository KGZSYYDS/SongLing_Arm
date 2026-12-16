"""Standalone original ACT trainer for the synchronized Songling SQLite dataset."""
import argparse
from collections import deque
from datetime import datetime, timedelta
import fcntl
import json
import math
import os
from pathlib import Path
import random
import subprocess
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from act_policy import UPSTREAM_COMMIT, build_model, normalize_images
from prepare_data import atomic_json


class Episodes(Dataset):
    def __init__(self, cache, config, index, split):
        self.cache, self.config = Path(cache), config
        self.episodes = [e for e in index["episodes"] if e["split"] == split]
        self.ends = np.cumsum([e["length"] for e in self.episodes])
        self.arrays = {}
        self.images = {}
        self.stats = {k: np.array(v, dtype=np.float32) for k, v in index["stats"].items()}
        for e in self.episodes:
            with np.load(self.cache / (e["id"] + ".npz")) as a:
                self.arrays[e["id"]] = (a["state"], a["action"])

    def __len__(self):
        return int(self.ends[-1])

    def __getitem__(self, i):
        episode_i = int(np.searchsorted(self.ends, i, side="right"))
        t = int(i - (self.ends[episode_i - 1] if episode_i else 0))
        ep = self.episodes[episode_i]
        name = ep["id"]
        if name not in self.images:
            self.images[name] = np.load(self.cache / (name + ".images.npy"), mmap_mode="r")
        states, actions = self.arrays[name]
        steps = t + np.arange(self.config["chunk_size"])
        pad = steps >= len(actions)
        state = (states[t] - self.stats["state_mean"]) / self.stats["state_std"]
        action = (actions[steps.clip(max=len(actions)-1)] - self.stats["action_mean"]) / self.stats["action_std"]
        return (torch.from_numpy(state), torch.from_numpy(self.images[name][t].copy()),
                torch.from_numpy(action), torch.from_numpy(pad))


def worker_init(_):
    torch.set_num_threads(1)


def batch_to_cuda(batch):
    qpos, images, actions, pad = [t.cuda(non_blocking=True) for t in batch]
    return qpos, normalize_images(images), actions, pad


def losses(model, batch, kl_weight):
    qpos, images, actions, pad = batch
    predicted, _, (mu, logvar) = model(qpos, images, None, actions, pad)
    valid = (~pad).unsqueeze(-1)
    l1 = ((predicted.float() - actions).abs() * valid).sum() / (valid.sum() * actions.shape[-1])
    # Accumulate KL in float32 even with bf16 activations.
    mu, logvar = mu.float(), logvar.float()
    kl = (-0.5 * (1 + logvar - mu.square() - logvar.exp())).sum(dim=1).mean()
    return l1 + kl_weight * kl, l1, kl


@torch.inference_mode()
def validate(model, loader, config, stats):
    model.eval()
    sums = np.zeros(3)
    error_sum = torch.zeros(14, device="cuda")
    count, valid_rows = 0, 0
    std = torch.tensor(stats["action_std"], device="cuda")
    for batch in loader:
        batch = batch_to_cuda(batch)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, l1, kl = losses(model, batch, config["kl_weight"])
            prediction, _, _ = model(batch[0], batch[1], None)
        valid = (~batch[3]).unsqueeze(-1)
        diff = (prediction.float() - batch[2]).abs() * valid
        prior = diff.sum() / (valid.sum() * 14)
        b = len(batch[0])
        sums += np.array([l1.item(), kl.item(), prior.item()]) * b
        error_sum += (diff * std).sum(dim=(0, 1))
        valid_rows += int(valid.sum())
        count += b
    physical = (error_sum / valid_rows).cpu().tolist()
    model.train()
    joint_ids = [i for i in range(14) if i not in (6, 13)]
    return {"val_posterior_l1": sums[0]/count, "val_kl": sums[1]/count,
            "val_prior_l1": sums[2]/count,
            "val_joint_mae_deg": float(np.mean([physical[i] for i in joint_ids]) * 180 / math.pi),
            "val_left_gripper_mae_mm": physical[6] * 1000,
            "val_right_gripper_mae_mm": physical[13] * 1000,
            "val_samples": count}


def save_checkpoint(path, payload):
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    os.replace(temp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.json", type=Path)
    ap.add_argument("--cache", default="data_cache", type=Path)
    ap.add_argument("--output", default="models/act_piper_30k", type=Path)
    ap.add_argument("--resume", type=Path)
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    index = json.loads((args.cache / "index.json").read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    lock = open(args.output / "training.lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    lock.write(str(os.getpid()))
    lock.flush()
    actual_commit = subprocess.check_output(["git", "-C", "upstream_act", "rev-parse", "HEAD"], text=True).strip()
    if actual_commit != UPSTREAM_COMMIT:
        raise RuntimeError(f"Unexpected upstream commit {actual_commit}")
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    model = build_model(cfg).cuda()
    params = [{"params": [p for n,p in model.named_parameters() if "backbone" not in n and p.requires_grad]},
              {"params": [p for n,p in model.named_parameters() if "backbone" in n and p.requires_grad],
               "lr": cfg["lr_backbone"]}]
    optimizer = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    step, best = 0, float("inf")
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        assert ckpt["config"] == cfg and ckpt["data_manifest_sha256"] == index["manifest_sha256"]
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        step, best = ckpt["step"], ckpt["best_val_prior_l1"]
    train_data = Episodes(args.cache, cfg, index, "train")
    val_data = Episodes(args.cache, cfg, index, "val")
    val_ids = np.linspace(0, len(val_data)-1, min(cfg["val_samples"],len(val_data)), dtype=int)
    loader = DataLoader(train_data, batch_size=cfg["batch_size"], shuffle=True,
                        drop_last=True, num_workers=cfg["num_workers"], pin_memory=True,
                        persistent_workers=True, prefetch_factor=2, worker_init_fn=worker_init)
    val_loader = DataLoader(Subset(val_data, val_ids), batch_size=cfg["batch_size"],
                            num_workers=2, pin_memory=True, persistent_workers=True,
                            worker_init_fn=worker_init)
    metadata = {"format": "songling-act-v1", "config": cfg, "stats": index["stats"],
                "data_manifest_sha256": index["manifest_sha256"], "upstream_commit": actual_commit,
                "data_contract": {k:index[k] for k in ("action_source","action_shift_frames","fps","order","joint_unit","gripper_unit")},
                "train_episodes": [e["id"] for e in train_data.episodes],
                "val_episodes": [e["id"] for e in val_data.episodes]}
    atomic_json(args.output / "run_config.json", metadata)
    print(json.dumps({"event":"started", "pid":os.getpid(), "gpu":torch.cuda.get_device_name(),
                      "parameters":sum(p.numel() for p in model.parameters()),
                      "train_frames":len(train_data), "val_frames":len(val_data),
                      "config":cfg}), flush=True)
    metrics = open(args.output / "metrics.jsonl", "a", buffering=1)
    model.train()
    iterator = iter(loader)
    started, initial_step = time.monotonic(), step
    benchmark_start, benchmark_step = None, None
    rolling = deque(maxlen=100)
    values = deque(maxlen=cfg["log_every"])
    last_val = {}
    while step < cfg["steps"]:
        tick = time.monotonic()
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        batch = batch_to_cuda(batch)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            total, l1, kl = losses(model, batch, cfg["kl_weight"])
        if not torch.isfinite(total):
            raise RuntimeError(f"Nonfinite loss at step {step+1}")
        total.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        # Scalar extraction synchronizes CUDA, so measured step time includes GPU execution.
        values.append((total.item(), l1.item(), kl.item(), float(norm)))
        step += 1
        rolling.append(time.monotonic()-tick)
        if step == initial_step + 50:
            benchmark_start, benchmark_step = time.monotonic(), step
        if step % cfg["eval_every"] == 0 or step == 100 or step == cfg["steps"]:
            last_val = validate(model, val_loader, cfg, index["stats"])
            print(json.dumps({"event":"validation", "step":step, **last_val}), flush=True)
            if last_val["val_prior_l1"] < best:
                best = last_val["val_prior_l1"]
                save_checkpoint(args.output / "best.pt", {**metadata,"model":model.state_dict(),
                                "step":step,"validation":last_val,"best_val_prior_l1":best})
        if step == 100 or step % cfg["save_every"] == 0 or step == cfg["steps"]:
            payload = {**metadata, "model":model.state_dict(), "optimizer":optimizer.state_dict(),
                       "step":step,"validation":last_val,"best_val_prior_l1":best}
            save_checkpoint(args.output / "last.pt", payload)
            if step % cfg["save_every"] == 0:
                save_checkpoint(args.output / f"step_{step:06d}.pt", {k:v for k,v in payload.items() if k!="optimizer"})
        if step % cfg["log_every"] == 0 or step == cfg["steps"]:
            wall = time.monotonic()-started
            rate = ((time.monotonic()-benchmark_start)/(step-benchmark_step)
                    if benchmark_step is not None and step>benchmark_step else wall/(step-initial_step))
            eta = (cfg["steps"]-step) * rate
            averaged = np.mean(values, axis=0)
            status = {"state":"completed" if step==cfg["steps"] else "training",
                      "pid":os.getpid(),"step":step,"total_steps":cfg["steps"],
                      "loss":averaged[0],"l1":averaged[1],"kl":averaged[2],"grad_norm":averaged[3],
                      "median_step_seconds":float(np.median(rolling)),
                      "wall_seconds_per_step":rate,"elapsed_seconds":wall,"eta_seconds":eta,
                      "estimated_finish_server_local":(datetime.now()+timedelta(seconds=eta)).isoformat(timespec="seconds"),
                      "updated_at":datetime.now().astimezone().isoformat(timespec="seconds"),
                      "gpu_peak_allocated_gib":torch.cuda.max_memory_allocated()/2**30,
                      "validation":last_val}
            atomic_json(args.output / "status.json", status)
            metrics.write(json.dumps(status)+"\n")
            print(json.dumps(status), flush=True)
    print("TRAINING_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
