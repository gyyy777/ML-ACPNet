# -*- coding: utf-8 -*-
# util.py 
import os
import random
import sys
import json
import platform
import re
import time
from dataclasses import asdict, is_dataclass
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from typing import Any, Callable, Optional, Sequence

import numpy as np
import torch

import torch



import torch.nn as nn
from torch.profiler import ProfilerActivity, profile

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def make_timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def safe_path_name(value: str) -> str:
    value = str(value).strip()
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value)
    return value.strip("_") or "run"


def create_run_output_dir(
    base_dir: str,
    run_name: str = None,
    prefix: str = None,
    append_timestamp: bool = True,
    timestamp: str = None,
) -> str:
    """Create one isolated run directory under base_dir."""
    ensure_dir(base_dir)
    parts = []
    if prefix:
        parts.append(safe_path_name(prefix))
    if run_name:
        parts.append(safe_path_name(run_name))
    if append_timestamp:
        parts.append(timestamp or make_timestamp())
    if not parts:
        parts.append(timestamp or make_timestamp())
    run_dir = os.path.join(base_dir, "_".join(parts))
    ensure_dir(run_dir)
    return run_dir


def prepare_output_subdirs(root_dir: str, names):
    ensure_dir(root_dir)
    dirs = {}
    for name in names:
        dirs[name] = os.path.join(root_dir, name)
        ensure_dir(dirs[name])
    return dirs


def write_json_file(path: str, payload, indent: int = 2):
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=indent, ensure_ascii=False)


def _safe_pkg_version(pkg_name: str):
    try:
        return version(pkg_name)
    except PackageNotFoundError:
        return None


def save_run_snapshot(out_dir: str, cfg=None, extra_config=None):
    ensure_dir(out_dir)

    config_payload = {}
    if cfg is not None:
        if is_dataclass(cfg):
            config_payload.update(asdict(cfg))
        else:
            config_payload.update(dict(cfg))
    if extra_config:
        config_payload["experiment_overrides"] = extra_config

    env_payload = {
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "python_version": sys.version,
        "platform": platform.platform(),
        "executable": sys.executable,
        "cwd": os.getcwd(),
        "argv": sys.argv,
        "env_vars": {
            "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
            "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        },
        "packages": {
            "numpy": _safe_pkg_version("numpy"),
            "pandas": _safe_pkg_version("pandas"),
            "scikit-learn": _safe_pkg_version("scikit-learn"),
            "iterative-stratification": _safe_pkg_version("iterative-stratification"),
            "biopython": _safe_pkg_version("biopython"),
            "torch": getattr(torch, "__version__", None),
            "torch_geometric": _safe_pkg_version("torch-geometric"),
            "torch_scatter": _safe_pkg_version("torch-scatter") or _safe_pkg_version("torch_scatter"),
            "torch_sparse": _safe_pkg_version("torch-sparse") or _safe_pkg_version("torch_sparse"),
            "torch_cluster": _safe_pkg_version("torch-cluster") or _safe_pkg_version("torch_cluster"),
            "torch_spline_conv": _safe_pkg_version("torch-spline-conv") or _safe_pkg_version("torch_spline_conv"),
        },
        "cuda": {
            "available": torch.cuda.is_available(),
            "version": torch.version.cuda,
            "device_count": torch.cuda.device_count(),
            "device_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else [],
            "cudnn_version": torch.backends.cudnn.version(),
        },
    }

    with open(os.path.join(out_dir, "config_snapshot.json"), "w", encoding="utf-8") as f:
        json.dump(config_payload, f, indent=2, ensure_ascii=False)

    with open(os.path.join(out_dir, "environment_snapshot.json"), "w", encoding="utf-8") as f:
        json.dump(env_payload, f, indent=2, ensure_ascii=False)

    with open(os.path.join(out_dir, "run_command.txt"), "w", encoding="utf-8") as f:
        f.write(" ".join(sys.argv).strip() + "\n")

    with open(os.path.join(out_dir, "environment.txt"), "w", encoding="utf-8") as f:
        f.write(f"saved_at: {env_payload['saved_at']}\n")
        f.write(f"python: {env_payload['python_version']}\n")
        f.write(f"platform: {env_payload['platform']}\n")
        f.write(f"executable: {env_payload['executable']}\n")
        f.write(f"cwd: {env_payload['cwd']}\n")
        f.write(f"command: {' '.join(sys.argv).strip()}\n")
        f.write(f"cuda_available: {env_payload['cuda']['available']}\n")
        f.write(f"cuda_version: {env_payload['cuda']['version']}\n")
        f.write(f"cudnn_version: {env_payload['cuda']['cudnn_version']}\n")
        if env_payload["cuda"]["device_names"]:
            f.write(f"devices: {', '.join(env_payload['cuda']['device_names'])}\n")
        f.write("packages:\n")
        for pkg_name, pkg_version in env_payload["packages"].items():
            f.write(f"  {pkg_name}: {pkg_version}\n")


def _infer_module_device(model: nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def move_to_device(batch: Any, device: torch.device):
    if hasattr(batch, "to") and callable(batch.to):
        return batch.to(device)
    if isinstance(batch, dict):
        return {key: move_to_device(value, device) for key, value in batch.items()}
    if isinstance(batch, list):
        return [move_to_device(value, device) for value in batch]
    if isinstance(batch, tuple):
        return tuple(move_to_device(value, device) for value in batch)
    return batch


def infer_batch_size(batch: Any) -> int:
    if hasattr(batch, "num_graphs"):
        return int(batch.num_graphs)
    if isinstance(batch, dict):
        for value in batch.values():
            size = infer_batch_size(value)
            if size > 0:
                return size
        return 0
    if isinstance(batch, (list, tuple)):
        for value in batch:
            size = infer_batch_size(value)
            if size > 0:
                return size
        return 0
    if isinstance(batch, torch.Tensor):
        return int(batch.shape[0]) if batch.ndim > 0 else 1
    return 0


def take_loader_batches(loader, max_batches: int = 8):
    batches = []
    for batch_idx, batch in enumerate(loader):
        if batch_idx >= int(max_batches):
            break
        batches.append(batch)
    if not batches:
        raise ValueError("Cannot profile complexity: loader produced no batches.")
    return batches


def profile_model_complexity(
    model: nn.Module,
    batches: Sequence[Any],
    forward_fn: Callable[[nn.Module, Any], Any],
    *,
    warmup: int = 2,
    timing_repeats: int = 10,
) -> dict:
    model.eval()
    device = _infer_module_device(model)
    prepared_batches = [move_to_device(batch, device) for batch in batches]

    with torch.inference_mode():
        for _ in range(max(0, int(warmup))):
            for batch in prepared_batches:
                _ = forward_fn(model, batch)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        total_samples = 0
        total_ms = 0.0
        repeats = max(1, int(timing_repeats))
        for _ in range(repeats):
            for batch in prepared_batches:
                batch_size = max(1, infer_batch_size(batch))
                if device.type == "cuda":
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    _ = forward_fn(model, batch)
                    end.record()
                    torch.cuda.synchronize(device)
                    elapsed_ms = float(start.elapsed_time(end))
                else:
                    start_time = time.perf_counter()
                    _ = forward_fn(model, batch)
                    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
                total_ms += elapsed_ms
                total_samples += batch_size

        avg_ms = total_ms / max(total_samples, 1)

        activities = [ProfilerActivity.CPU]
        if device.type == "cuda":
            activities.append(ProfilerActivity.CUDA)

        total_flops = 0.0
        total_flop_samples = 0
        for batch in prepared_batches:
            batch_size = max(1, infer_batch_size(batch))
            with profile(activities=activities, with_flops=True) as prof:
                _ = forward_fn(model, batch)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
            batch_flops = float(sum(float(getattr(evt, "flops", 0) or 0) for evt in prof.key_averages()))
            total_flops += batch_flops
            total_flop_samples += batch_size

    trainable_params = sum(param.numel() for param in model.parameters() if param.requires_grad)
    avg_flops = total_flops / max(total_flop_samples, 1)
    return {
        "Params(M)": float(trainable_params / 1e6),
        "FLOPs(G)": float(avg_flops / 1e9),
        "Inf-Time(ms)": float(avg_ms),
        "Profile Device": str(device),
        "Profile Samples": int(total_flop_samples),
    }

from torch_geometric.seed import seed_everything # 引入 PyG 的专门固化函数

import os  # 确保文件顶部导入了 os

def set_seed(seed):
    import random
    import numpy as np
    import torch
    from torch_geometric.seed import seed_everything

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # 强制 cuDNN 使用确定性算法，关闭 benchmark
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False 
    
    # 关闭 TF32 的自适应精度截断
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    
    # 【新增这一行】配置 CuBLAS 环境变量，满足确定性算法的要求
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    
    # 强制 PyTorch 报错如果遇到无法确定的算子
    torch.use_deterministic_algorithms(True)
    
    # 让 PyG 也彻底固定
    seed_everything(seed)

def norm_rel_path(p: str) -> str:
    return str(p).replace("\\", "/").strip()


def abs_path(root_dir: str, rel: str) -> str:
    return os.path.join(root_dir, norm_rel_path(rel))


def cuda_empty_cache():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


#ASL损失函数
class WeightedAsymmetricLoss(nn.Module):
    def __init__(self, gamma_neg=2, gamma_pos=1, clip=0.0, pos_weight=None):
        super(WeightedAsymmetricLoss, self).__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.pos_weight = pos_weight # 这非常重要

    def forward(self, x, y):
        # x: logits, y: labels
        xs_pos = torch.sigmoid(x)
        xs_neg = 1 - xs_pos

        # 对负样本进行裁剪（可选）
        if self.clip > 0:
            xs_neg = (xs_neg + self.clip).clamp(max=1)

        # 1. 基础交叉熵
        # 使用 clamp 防止 log(0) 导致梯度爆炸
        log_pos = torch.log(xs_pos.clamp(min=1e-7))
        log_neg = torch.log(xs_neg.clamp(min=1e-7))

        # 2. 引入 Focal 权重 (1-p)^gamma
        # 正样本权重：(1 - xs_pos)
        # 负样本权重：(1 - xs_neg) = xs_pos
        weight_pos = y * (1 - xs_pos)**self.gamma_pos
        weight_neg = (1 - y) * (1 - xs_neg)**self.gamma_neg

        loss = -(weight_pos * log_pos + weight_neg * log_neg)

        # 3. 核心步骤：重新引入你计算出的 pos_weight
        if self.pos_weight is not None:
            # self.pos_weight 形状应为 (K,)，y 形状为 (B, K)
            # 只有当 label=1 时才乘以这个权重
            loss = loss * (y * self.pos_weight + (1 - y))

        # 使用 sum 而不是 mean，以获得足够大的梯度来更新 GNN 和 ESMC 投影层
        return loss.sum()


class AsymmetricLoss(nn.Module):
    """Asymmetric loss"""
    def __init__(self, gamma_neg=4, gamma_pos=1, clip=0.05, eps=1e-8, disable_torch_grad_focal_loss=True,
                 reduction='mean'):
        super(AsymmetricLoss, self).__init__()

        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.disable_torch_grad_focal_loss = disable_torch_grad_focal_loss
        self.eps = eps
        self.reduction = reduction

    def forward(self, x, y):
        # Calculating Probabilities
        x_sigmoid = torch.sigmoid(x)
        xs_pos = x_sigmoid
        xs_neg = 1 - x_sigmoid

        # Asymmetric Clipping
        if self.clip is not None and self.clip > 0:
            xs_neg = (xs_neg + self.clip).clamp(max=1)

        # Basic CE calculation
        los_pos = y * torch.log(xs_pos.clamp(min=self.eps))
        los_neg = (1 - y) * torch.log(xs_neg.clamp(min=self.eps))
        loss = los_pos + los_neg

        # Asymmetric Focusing
        if self.gamma_neg > 0 or self.gamma_pos > 0:
            if self.disable_torch_grad_focal_loss:
                torch.set_grad_enabled(False)
            pt0 = xs_pos * y
            pt1 = xs_neg * (1 - y)  # pt = p if t > 0 else 1-p
            pt = pt0 + pt1
            one_sided_gamma = self.gamma_pos * y + self.gamma_neg * (1 - y)
            one_sided_w = torch.pow(1 - pt, one_sided_gamma)
            if self.disable_torch_grad_focal_loss:
                torch.set_grad_enabled(True)
            loss *= one_sided_w
        if self.reduction == 'mean':
            loss = -loss.mean()
        else:
            loss = -loss.sum()
        return loss
