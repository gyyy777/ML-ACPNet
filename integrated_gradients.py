"""Generic Integrated Gradients utilities for PyTorch/PyG graph models.

This module is intentionally project-agnostic.  It assumes that a graph object
has ``x`` node features and, for edge attribution, ``edge_attr`` edge features.
The model can return logits directly or return ``(logits, ...)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch


@dataclass(frozen=True)
class IGConfig:
    """Configuration for Integrated Gradients attribution."""

    steps: int = 50
    device: str = "cpu"


def forward_logits(model: torch.nn.Module, graph):
    """Return logits from a model that may return logits or a tuple/list."""

    output = model(graph)
    return output[0] if isinstance(output, (tuple, list)) else output


def target_logit(logits: torch.Tensor, target_class: int) -> torch.Tensor:
    """Select one class logit from a single-graph prediction."""

    if logits.dim() == 2:
        return logits[0, target_class]
    return logits[target_class]


def expand_baseline(baseline: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Expand a vector baseline to the same shape as node/edge features."""

    baseline = baseline.to(target.device)
    if baseline.shape == target.shape:
        return baseline
    if baseline.dim() == 1 and baseline.numel() == target.shape[-1]:
        return baseline.unsqueeze(0).expand_as(target)
    raise ValueError(f"Cannot expand baseline shape {tuple(baseline.shape)} to {tuple(target.shape)}")


def integrated_gradients_nodes(
    model: torch.nn.Module,
    graph,
    node_baseline: torch.Tensor,
    target_class: int,
    config: IGConfig | None = None,
) -> torch.Tensor:
    """Compute Integrated Gradients for ``graph.x``."""

    config = config or IGConfig()
    if config.steps <= 0:
        raise ValueError("IG steps must be positive.")

    model = model.to(config.device)
    model.eval()
    graph = graph.to(config.device)
    x = graph.x
    baseline = expand_baseline(node_baseline, x)
    delta = x - baseline
    accumulated_gradients = torch.zeros_like(x)

    for step in range(1, config.steps + 1):
        alpha = step / config.steps
        scaled_x = (baseline + alpha * delta).clone().detach().requires_grad_(True)
        tmp_graph = graph.clone()
        tmp_graph.x = scaled_x
        logits = forward_logits(model, tmp_graph)
        score = target_logit(logits, target_class)
        model.zero_grad(set_to_none=True)
        if scaled_x.grad is not None:
            scaled_x.grad.zero_()
        score.backward()
        accumulated_gradients += scaled_x.grad.detach()

    return delta * (accumulated_gradients / config.steps)


def integrated_gradients_edges(
    model: torch.nn.Module,
    graph,
    edge_baseline: torch.Tensor,
    target_class: int,
    config: IGConfig | None = None,
) -> torch.Tensor:
    """Compute Integrated Gradients for ``graph.edge_attr``."""

    config = config or IGConfig()
    if config.steps <= 0:
        raise ValueError("IG steps must be positive.")
    if getattr(graph, "edge_attr", None) is None or graph.edge_attr.numel() == 0:
        raise ValueError("graph.edge_attr is required for edge Integrated Gradients.")

    model = model.to(config.device)
    model.eval()
    graph = graph.to(config.device)
    edge_attr = graph.edge_attr
    baseline = expand_baseline(edge_baseline, edge_attr)
    delta = edge_attr - baseline
    accumulated_gradients = torch.zeros_like(edge_attr)

    for step in range(1, config.steps + 1):
        alpha = step / config.steps
        scaled_edge_attr = (baseline + alpha * delta).clone().detach().requires_grad_(True)
        tmp_graph = graph.clone()
        tmp_graph.edge_attr = scaled_edge_attr
        logits = forward_logits(model, tmp_graph)
        score = target_logit(logits, target_class)
        model.zero_grad(set_to_none=True)
        if scaled_edge_attr.grad is not None:
            scaled_edge_attr.grad.zero_()
        score.backward()
        accumulated_gradients += scaled_edge_attr.grad.detach()

    return delta * (accumulated_gradients / config.steps)


def collapse_feature_attribution(attribution: torch.Tensor) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collapse feature-wise attribution to signed/support/suppress scores per row."""

    attribution = attribution.detach().cpu()
    signed = attribution.sum(dim=1).numpy()
    support = attribution.clamp(min=0).sum(dim=1).numpy()
    suppress = (-attribution.clamp(max=0)).sum(dim=1).numpy()
    return signed, support, suppress


def mean_node_baseline(graphs: Iterable) -> torch.Tensor:
    """Compute the train-set mean node-feature baseline."""

    feature_sum = None
    feature_count = 0
    for graph in graphs:
        x = graph.x.detach().cpu()
        feature_sum = x.sum(dim=0) if feature_sum is None else feature_sum + x.sum(dim=0)
        feature_count += int(x.shape[0])
    if feature_sum is None or feature_count == 0:
        raise ValueError("Cannot compute node baseline from an empty graph iterable.")
    return feature_sum / feature_count


def mean_edge_baseline(graphs: Iterable, edge_dim: int | None = None) -> torch.Tensor:
    """Compute the train-set mean edge-feature baseline."""

    edge_sum = None if edge_dim is None else torch.zeros(edge_dim, dtype=torch.float32)
    edge_count = 0
    for graph in graphs:
        edge_attr = getattr(graph, "edge_attr", None)
        if edge_attr is None or edge_attr.numel() == 0:
            continue
        edge_attr = edge_attr.detach().cpu()
        edge_sum = edge_attr.sum(dim=0) if edge_sum is None else edge_sum + edge_attr.sum(dim=0)
        edge_count += int(edge_attr.shape[0])
    if edge_sum is None:
        raise ValueError("Cannot infer edge baseline dimension from graphs without edge_attr.")
    return edge_sum / edge_count if edge_count > 0 else edge_sum
