#!/usr/bin/env python3
"""将 OpenPI JAX Orbax（含 LoRA）checkpoint 合并并导出为 APXinf-robo 可直接加载的 SafeTensors 目录。"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")

ROOT = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "packages/openpi-client/src")]

import jax
import numpy as np
from flax import traverse_util
import orbax.checkpoint as ocp
from safetensors.torch import save_file
import torch

from openpi.models import gemma as _gemma
from openpi.training import config as _config

PALIGEMMA_ROOT = "paligemma_with_expert"


def _f32(arr) -> np.ndarray:
    return np.asarray(arr, dtype=np.float32)


def _to_tensor(arr: np.ndarray, *, dtype: torch.dtype) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(_f32(arr))).to(dtype)


def _merge_einsum_lora(
    flat: dict[str, np.ndarray],
    prefix: str,
    eqn: str,
    scaling: float,
) -> np.ndarray:
    w = _f32(flat[f"{prefix}.w"])
    lora_a_key = f"{prefix}.lora_a"
    lora_b_key = f"{prefix}.lora_b"
    if lora_a_key in flat and lora_b_key in flat:
        delta = np.einsum(eqn, _f32(flat[lora_a_key]), _f32(flat[lora_b_key]), optimize=True)
        w = w + delta * float(scaling)
    return w


def _merge_ffn_lora(
    flat: dict[str, np.ndarray],
    base_key: str,
    lora_a_key: str,
    lora_b_key: str,
    eqn: str,
) -> np.ndarray:
    # openpi.models.lora.FeedForward._dot 直接做 base + (x @ lora_a) @ lora_b，不乘 scaling_value。
    w = _f32(flat[base_key])
    if lora_a_key in flat and lora_b_key in flat:
        delta = np.einsum(eqn, _f32(flat[lora_a_key]), _f32(flat[lora_b_key]), optimize=True)
        w = w + delta
    return w


def _restore_flat_params(params_dir: Path) -> dict[str, np.ndarray]:
    with ocp.PyTreeCheckpointer() as ckptr:
        meta = ckptr.metadata(params_dir)
        item_meta = getattr(meta, "item_metadata", meta)
        item = {"params": item_meta["params"]}
        restored = ckptr.restore(
            params_dir,
            ocp.args.PyTreeRestore(
                item=item,
                restore_args=jax.tree.map(lambda _: ocp.ArrayRestoreArgs(restore_type=np.ndarray), item),
            ),
        )["params"]

    flat_tuple = traverse_util.flatten_dict(restored)
    if all(kp[-1] == "value" for kp in flat_tuple):
        flat_tuple = {kp[:-1]: v for kp, v in flat_tuple.items()}
    return {".".join(kp): v for kp, v in flat_tuple.items()}


def _export_gemma_stack(
    flat: dict[str, np.ndarray],
    out: dict[str, torch.Tensor],
    *,
    suffix: str,
    pt_prefix: str,
    variant: str,
    is_ada_norm: bool,
    weight_dtype: torch.dtype,
) -> None:
    cfg = _gemma.get_config(variant)
    attn_lora = cfg.lora_configs.get("attn")
    attn_scale = attn_lora.scaling_value if attn_lora is not None else 1.0

    # 1. Attention projections（跨 18 层堆叠，r 为 LoRA rank 维）
    # 注意 openpi.models.lora.Einsum 对 attn_vec_einsum ("BTNH,NHD->BTD") 生成的
    # eqn_a="BTNH,NHL->BTL" 与 eqn_b="BTL,NLD->BTD" 分别对头维 N 求和，等价权重为 einsum("lnhr,lmrd->lnhd", A, B)。
    q = _merge_einsum_lora(flat, f"PaliGemma.llm.layers.attn.q_einsum{suffix}", "lndr,lnrh->lndh", attn_scale)
    kv = _merge_einsum_lora(flat, f"PaliGemma.llm.layers.attn.kv_einsum{suffix}", "lckdr,lckrh->lckdh", attn_scale)
    o = _merge_einsum_lora(flat, f"PaliGemma.llm.layers.attn.attn_vec_einsum{suffix}", "lnhr,lmrd->lnhd", attn_scale)

    # 2. MLP projections
    gating = _merge_ffn_lora(
        flat,
        f"PaliGemma.llm.layers.mlp{suffix}.gating_einsum",
        f"PaliGemma.llm.layers.mlp{suffix}.gating_einsum_lora_a",
        f"PaliGemma.llm.layers.mlp{suffix}.gating_einsum_lora_b",
        "lcdr,lcrh->lcdh",
    )
    linear = _merge_ffn_lora(
        flat,
        f"PaliGemma.llm.layers.mlp{suffix}.linear",
        f"PaliGemma.llm.layers.mlp{suffix}.linear_lora_a",
        f"PaliGemma.llm.layers.mlp{suffix}.linear_lora_b",
        "lhr,lrd->lhd",
    )

    for layer in range(cfg.depth):
        lp = f"{pt_prefix}.layers.{layer}"

        # Norms
        if is_ada_norm:
            out[f"{lp}.input_layernorm.dense.weight"] = _to_tensor(
                flat[f"PaliGemma.llm.layers.pre_attention_norm{suffix}.Dense_0.kernel"][layer].T,
                dtype=torch.float32,
            )
            out[f"{lp}.input_layernorm.dense.bias"] = _to_tensor(
                flat[f"PaliGemma.llm.layers.pre_attention_norm{suffix}.Dense_0.bias"][layer],
                dtype=torch.float32,
            )
            out[f"{lp}.post_attention_layernorm.dense.weight"] = _to_tensor(
                flat[f"PaliGemma.llm.layers.pre_ffw_norm{suffix}.Dense_0.kernel"][layer].T,
                dtype=torch.float32,
            )
            out[f"{lp}.post_attention_layernorm.dense.bias"] = _to_tensor(
                flat[f"PaliGemma.llm.layers.pre_ffw_norm{suffix}.Dense_0.bias"][layer],
                dtype=torch.float32,
            )
        else:
            out[f"{lp}.input_layernorm.weight"] = _to_tensor(
                flat[f"PaliGemma.llm.layers.pre_attention_norm{suffix}.scale"][layer],
                dtype=torch.float32,
            )
            out[f"{lp}.post_attention_layernorm.weight"] = _to_tensor(
                flat[f"PaliGemma.llm.layers.pre_ffw_norm{suffix}.scale"][layer],
                dtype=torch.float32,
            )

        # Attention: JAX (N, D, H) -> PyTorch Linear (N*H, D)
        q_l = q[layer].transpose(0, 2, 1).reshape(cfg.num_heads * cfg.head_dim, cfg.width)
        k_l = kv[layer, 0].transpose(0, 2, 1).reshape(cfg.num_kv_heads * cfg.head_dim, cfg.width)
        v_l = kv[layer, 1].transpose(0, 2, 1).reshape(cfg.num_kv_heads * cfg.head_dim, cfg.width)
        # Attention out: JAX (N, H, D) -> PyTorch Linear (D, N*H)
        o_l = o[layer].reshape(cfg.num_heads * cfg.head_dim, cfg.width).T

        out[f"{lp}.self_attn.q_proj.weight"] = _to_tensor(q_l, dtype=weight_dtype)
        out[f"{lp}.self_attn.k_proj.weight"] = _to_tensor(k_l, dtype=weight_dtype)
        out[f"{lp}.self_attn.v_proj.weight"] = _to_tensor(v_l, dtype=weight_dtype)
        out[f"{lp}.self_attn.o_proj.weight"] = _to_tensor(o_l, dtype=weight_dtype)

        # MLP: JAX (D, M) -> PyTorch Linear (M, D); down (M, D) -> (D, M)
        out[f"{lp}.mlp.gate_proj.weight"] = _to_tensor(gating[layer, 0].T, dtype=weight_dtype)
        out[f"{lp}.mlp.up_proj.weight"] = _to_tensor(gating[layer, 1].T, dtype=weight_dtype)
        out[f"{lp}.mlp.down_proj.weight"] = _to_tensor(linear[layer].T, dtype=weight_dtype)

    if is_ada_norm:
        out[f"{pt_prefix}.norm.dense.weight"] = _to_tensor(
            flat[f"PaliGemma.llm.final_norm{suffix}.Dense_0.kernel"].T, dtype=torch.float32
        )
        out[f"{pt_prefix}.norm.dense.bias"] = _to_tensor(
            flat[f"PaliGemma.llm.final_norm{suffix}.Dense_0.bias"], dtype=torch.float32
        )
    else:
        out[f"{pt_prefix}.norm.weight"] = _to_tensor(
            flat[f"PaliGemma.llm.final_norm{suffix}.scale"], dtype=torch.float32
        )


def convert_checkpoint(
    *,
    config_name: str,
    checkpoint_dir: Path,
    output_dir: Path,
    tokenizer_path: Path,
    dtype_str: str = "bfloat16",
) -> None:
    t0 = time.perf_counter()
    train_cfg = _config.get_config(config_name)
    model_cfg = train_cfg.model
    weight_dtype = torch.bfloat16 if dtype_str == "bfloat16" else torch.float32

    params_dir = checkpoint_dir.resolve() / "params"
    if not params_dir.is_dir():
        raise FileNotFoundError(f"未找到 params 目录: {params_dir}")

    print(f"[1/4] 从 Orbax 恢复 JAX 权重: {params_dir}", flush=True)
    flat = _restore_flat_params(params_dir)
    print(f"      已加载 {len(flat)} 个堆叠张量 ({time.perf_counter() - t0:.2f}s)", flush=True)

    out: dict[str, torch.Tensor] = {}

    print("[2/4] 转换 SigLIP 视觉编码器与多模态投影...", flush=True)
    vis = f"{PALIGEMMA_ROOT}.paligemma.model.vision_tower.vision_model"
    # JAX Conv2d (kH, kW, C_in, C_out) -> PyTorch Conv2d (C_out, C_in, kH, kW)
    patch_w = _f32(flat["PaliGemma.img.embedding.kernel"]).transpose(3, 2, 0, 1)
    out[f"{vis}.embeddings.patch_embedding.weight"] = _to_tensor(patch_w, dtype=weight_dtype)
    out[f"{vis}.embeddings.patch_embedding.bias"] = _to_tensor(flat["PaliGemma.img.embedding.bias"], dtype=torch.float32)
    out[f"{vis}.embeddings.position_embedding.weight"] = _to_tensor(
        flat["PaliGemma.img.pos_embedding"][0], dtype=weight_dtype
    )
    out[f"{vis}.post_layernorm.weight"] = _to_tensor(flat["PaliGemma.img.Transformer.encoder_norm.scale"], dtype=torch.float32)
    out[f"{vis}.post_layernorm.bias"] = _to_tensor(flat["PaliGemma.img.Transformer.encoder_norm.bias"], dtype=torch.float32)

    vis_depth = flat["PaliGemma.img.Transformer.encoderblock.LayerNorm_0.scale"].shape[0]
    vis_width = flat["PaliGemma.img.Transformer.encoderblock.LayerNorm_0.scale"].shape[1]
    for layer in range(vis_depth):
        p = f"{vis}.encoder.layers.{layer}"
        eb = "PaliGemma.img.Transformer.encoderblock"
        out[f"{p}.layer_norm1.weight"] = _to_tensor(flat[f"{eb}.LayerNorm_0.scale"][layer], dtype=torch.float32)
        out[f"{p}.layer_norm1.bias"] = _to_tensor(flat[f"{eb}.LayerNorm_0.bias"][layer], dtype=torch.float32)
        out[f"{p}.layer_norm2.weight"] = _to_tensor(flat[f"{eb}.LayerNorm_1.scale"][layer], dtype=torch.float32)
        out[f"{p}.layer_norm2.bias"] = _to_tensor(flat[f"{eb}.LayerNorm_1.bias"][layer], dtype=torch.float32)

        for jax_name, pt_name in (("query", "q_proj"), ("key", "k_proj"), ("value", "v_proj")):
            k_arr = _f32(flat[f"{eb}.MultiHeadDotProductAttention_0.{jax_name}.kernel"][layer])
            b_arr = _f32(flat[f"{eb}.MultiHeadDotProductAttention_0.{jax_name}.bias"][layer])
            out[f"{p}.self_attn.{pt_name}.weight"] = _to_tensor(k_arr.reshape(vis_width, vis_width).T, dtype=weight_dtype)
            out[f"{p}.self_attn.{pt_name}.bias"] = _to_tensor(b_arr.reshape(vis_width), dtype=torch.float32)

        out_k = _f32(flat[f"{eb}.MultiHeadDotProductAttention_0.out.kernel"][layer])
        out_b = _f32(flat[f"{eb}.MultiHeadDotProductAttention_0.out.bias"][layer])
        out[f"{p}.self_attn.out_proj.weight"] = _to_tensor(out_k.reshape(vis_width, vis_width).T, dtype=weight_dtype)
        out[f"{p}.self_attn.out_proj.bias"] = _to_tensor(out_b.reshape(vis_width), dtype=torch.float32)

        out[f"{p}.mlp.fc1.weight"] = _to_tensor(flat[f"{eb}.MlpBlock_0.Dense_0.kernel"][layer].T, dtype=weight_dtype)
        out[f"{p}.mlp.fc1.bias"] = _to_tensor(flat[f"{eb}.MlpBlock_0.Dense_0.bias"][layer], dtype=torch.float32)
        out[f"{p}.mlp.fc2.weight"] = _to_tensor(flat[f"{eb}.MlpBlock_0.Dense_1.kernel"][layer].T, dtype=weight_dtype)
        out[f"{p}.mlp.fc2.bias"] = _to_tensor(flat[f"{eb}.MlpBlock_0.Dense_1.bias"][layer], dtype=torch.float32)

    out[f"{PALIGEMMA_ROOT}.paligemma.model.multi_modal_projector.linear.weight"] = _to_tensor(
        flat["PaliGemma.img.head.kernel"].T, dtype=weight_dtype
    )
    out[f"{PALIGEMMA_ROOT}.paligemma.model.multi_modal_projector.linear.bias"] = _to_tensor(
        flat["PaliGemma.img.head.bias"], dtype=torch.float32
    )
    out[f"{PALIGEMMA_ROOT}.paligemma.model.language_model.embed_tokens.weight"] = _to_tensor(
        flat["PaliGemma.llm.embedder.input_embedding"], dtype=weight_dtype
    )

    print("[3/4] 合并 LoRA 并转换 Gemma-2B 语言主干与 Gemma-300M 动作专家...", flush=True)
    _export_gemma_stack(
        flat,
        out,
        suffix="",
        pt_prefix=f"{PALIGEMMA_ROOT}.paligemma.model.language_model",
        variant=model_cfg.paligemma_variant,
        is_ada_norm=False,
        weight_dtype=weight_dtype,
    )
    _export_gemma_stack(
        flat,
        out,
        suffix="_1",
        pt_prefix=f"{PALIGEMMA_ROOT}.gemma_expert.model",
        variant=model_cfg.action_expert_variant,
        is_ada_norm=True,
        weight_dtype=weight_dtype,
    )

    # 顶层动作与时间步 MLP
    for name in ("action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out"):
        out[f"{name}.weight"] = _to_tensor(flat[f"{name}.kernel"].T, dtype=torch.float32)
        out[f"{name}.bias"] = _to_tensor(flat[f"{name}.bias"], dtype=torch.float32)

    # 先校验 norm_stats.json 与 tokenizer 完备且唯一，再写入任何输出文件，防止产生“新权重配旧统计”
    src_norm = checkpoint_dir / "assets" / "piper" / "norm_stats.json"
    if not src_norm.is_file():
        candidates = sorted((checkpoint_dir / "assets").rglob("norm_stats.json"))
        if not candidates:
            raise FileNotFoundError(f"未找到 norm_stats.json: {checkpoint_dir / 'assets'}")
        if len(candidates) > 1:
            raise ValueError(f"发现多份 norm_stats.json，无法确定归属: {[str(p) for p in candidates]}")
        src_norm = candidates[0]
    if not tokenizer_path.is_file():
        raise FileNotFoundError(f"未找到 tokenizer: {tokenizer_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    safetensors_path = output_dir / "model.safetensors"
    print(f"[4/4] 写入 {len(out)} 个张量到 {safetensors_path} ...", flush=True)
    save_file(out, str(safetensors_path))

    # 写入 APXinf 原生 config.json（用 model_type="pi05" 让 AutoPolicy 自动识别且保持原生扁平目录）
    apx_cfg = {
        "model_type": "pi05",
        "source_config": str(config_name),
        "action_dim": int(model_cfg.action_dim),
        "action_horizon": int(model_cfg.action_horizon),
        "max_token_len": int(model_cfg.max_token_len),
        "num_flow_steps": 10,
        "num_views": 3,
        "image_resolution": [224, 224],
        "discrete_state_input": bool(model_cfg.discrete_state_input),
        "paligemma_variant": str(model_cfg.paligemma_variant).replace("_lora", ""),
        "action_expert_variant": str(model_cfg.action_expert_variant).replace("_lora", ""),
    }
    (output_dir / "config.json").write_text(json.dumps(apx_cfg, indent=2) + "\n", encoding="utf-8")

    shutil.copy2(src_norm, output_dir / "norm_stats.json")
    (output_dir / "assets" / "piper").mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_norm, output_dir / "assets" / "piper" / "norm_stats.json")
    shutil.copy2(tokenizer_path, output_dir / "paligemma_tokenizer.model")

    size_gb = safetensors_path.stat().st_size / (1024**3)
    print(
        f"导出完成! 输出目录: {output_dir} | model.safetensors={size_gb:.2f} GiB | 总耗时 {time.perf_counter() - t0:.1f}s",
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="合并 OpenPI JAX LoRA 权重并导出为 APXinf SafeTensors 目录。")
    parser.add_argument("--config", default="pi05_piper_lora", help="OpenPI 训练配置名。")
    parser.add_argument("--checkpoint", required=True, help="Orbax checkpoint 步数目录（含 params/ 与 assets/）。")
    parser.add_argument("--output", required=True, help="导出的 APXinf 模型目录。")
    parser.add_argument(
        "--tokenizer",
        default=str(ROOT / "pretrained" / "paligemma_tokenizer.model"),
        help="paligemma_tokenizer.model 路径。",
    )
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"], help="主干线性层保存精度。")
    args = parser.parse_args()
    convert_checkpoint(
        config_name=args.config,
        checkpoint_dir=Path(args.checkpoint),
        output_dir=Path(args.output),
        tokenizer_path=Path(args.tokenizer),
        dtype_str=args.dtype,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
