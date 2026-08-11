# config.py


SOTA_FULL_CONFIG = {
    "model_params": {
        "modality": "both",
        "gnn_type": "gatv2",
        "use_phys": True,
        "use_residual": True,
        "pool_type": "both"
    },
    "eval_mode": "fixed"  # 与他人对比通常用 0.5
}

ABLATION_NO_PHYS_CONFIG = {
    "model_params": {
        "modality": "both",
        "gnn_type": "gatv2",
        "use_phys": False, # 消融理化特征
        "use_residual": True,
        "pool_type": "both"
    },
    "eval_mode": "optimized" # 自己研究可以用动态阈值看上限
}


# -*- coding: utf-8 -*-
# config.py

import numpy as np
from dataclasses import dataclass, field
from typing import List

@dataclass
class Config:
    """
    全局配置类 (Global Configuration)
    包含数据加载、模型构建、训练过程及评估指标的超参数设定。
    """
    
    # ==========================================
    # 1. 通用与环境配置 (General & Environment)
    # ==========================================
    seed: int = 42
    out_dir: str = "./output"  # 默认输出路径，正式实验会由各入口脚本重定向到有序输出目录

    # ==========================================
    # 2. 数据与加载超参数 (Data & Dataloader)
    # ==========================================
    batch_size: int = 32
    eval_batch_size: int = 64

    # ==========================================
    # 3. 训练优化超参数 (Training Optimization)
    # ==========================================
    epochs: int = 100
    lr: float = 5e-4          # GNN 推荐初始学习率
    weight_decay: float = 1e-4

    # ==========================================
    # 4. 图结构与模型超参数 (Graph & Model Settings)
    # ==========================================
    dropout_rate: float = 0.4
    num_rbf: int = 16         # 对应 edge_dim, 控制 RBF 距离编码的特征维度
    graph_distance_threshold: float = 6.0  # PDB 构图距离阈值（Angstrom）
    graph_add_sequence_edges: bool = True
    graph_add_self_loops: bool = False
    graph_use_edge_type: bool = False
    
    # 损失函数辅助系数 (用于计算 attention_entropy)
    lambda_attn_entropy: float = 0.05  

    # ==========================================
    # 5. 评估与测试参数 (Evaluation Settings)
    # ==========================================
    # 动态阈值寻优 (Optimized mode) 所使用的搜索网格
    # 默认从 0.01 到 0.99 均匀采样 50 个点
    thr_grid: List[float] = field(
        default_factory=lambda: np.linspace(0.01, 0.99, 50).tolist()
    )

    def __post_init__(self):
        """
        数据校验与后处理逻辑 (可选)
        可以在这里添加对参数的合法性断言
        """
        assert self.dropout_rate >= 0.0 and self.dropout_rate < 1.0, "Dropout rate must be in [0, 1)"
        assert self.num_rbf > 0, "Number of RBF features must be positive"
        assert self.graph_distance_threshold > 0.0, "Graph distance threshold must be positive"

