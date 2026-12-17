"""Thin adapter to the pinned, unmodified original ACT (tonyzhaozh/act)."""
from pathlib import Path
from types import SimpleNamespace
import sys
from unittest.mock import patch

import torch


UPSTREAM_COMMIT = "742c753c0d4a5d87076c8f69e5628c79a8cc5488"


def build_model(config, upstream=None, *, pretrained=True):
    upstream = Path(upstream or Path(__file__).parent / "upstream_act")
    sys.path.insert(0, str(upstream))
    sys.path.insert(0, str(upstream / "detr"))
    from detr.models import backbone, build_ACT_model

    args = SimpleNamespace(
        backbone="resnet18", dilation=False, masks=False,
        position_embedding="sine", pre_norm=False,
        num_queries=config["chunk_size"], **{
            k: config[k] for k in (
                "camera_names", "lr_backbone", "hidden_dim", "dim_feedforward",
                "enc_layers", "dec_layers", "nheads", "dropout")})
    if pretrained:
        return build_ACT_model(args)
    # The pinned builder downloads ImageNet weights on rank zero. ACT checkpoints include them.
    with patch.object(backbone, "is_main_process", return_value=False):
        return build_ACT_model(args)


def normalize_images(images):
    """[B, 3 cameras, RGB, H, W] uint8 -> ImageNet normalized float."""
    images = images.float().div(255)
    mean = images.new_tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
    std = images.new_tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)
    return (images - mean) / std


class ACTInference:
    """Load model and produce synchronized absolute joint/gripper targets."""

    def __init__(self, checkpoint, device="cuda", upstream=None):
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if ckpt["format"] != "songling-act-v1":
            raise ValueError("Unsupported ACT checkpoint")
        self.device = device
        self.step = ckpt["step"]
        self.validation = ckpt.get("validation")
        self.config = ckpt["config"]
        self.stats = {k: torch.tensor(v, device=device) for k, v in ckpt["stats"].items()}
        self.model = build_model(self.config, upstream, pretrained=False).to(device).eval()
        self.model.load_state_dict(ckpt["model"], strict=True)

    @torch.inference_mode()
    def predict(self, state, images):
        """state [B,14] radians/meters, images [B,3,3,H,W] RGB uint8."""
        state = torch.as_tensor(state, device=self.device, dtype=torch.float32)
        images = torch.as_tensor(images, device=self.device)
        state = (state - self.stats["state_mean"]) / self.stats["state_std"]
        prediction, _, _ = self.model(state, normalize_images(images), None)
        return prediction * self.stats["action_std"] + self.stats["action_mean"]
