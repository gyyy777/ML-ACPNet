# -*- coding: utf-8 -*-
# model.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, GATConv, BatchNorm, global_max_pool, global_mean_pool
from torch_geometric.utils import degree
try:
    from torch_geometric.nn import AttentionalAggregation
except ImportError:
    from torch_geometric.nn import GlobalAttention as AttentionalAggregation


import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (
    GATConv, GATv2Conv, BatchNorm, 
    global_max_pool, global_mean_pool, AttentionalAggregation
)


def _has_edge_type_columns(edge_attr: torch.Tensor) -> bool:
    if edge_attr is None or edge_attr.ndim != 2 or edge_attr.size(1) < 4:
        return False
    tail = edge_attr[:, -3:]
    if not torch.all((tail == 0) | (tail == 1)):
        return False
    ones = torch.ones(tail.size(0), device=tail.device, dtype=tail.dtype)
    return bool(torch.allclose(tail.sum(dim=1), ones, atol=1e-4))


def build_structure_only_node_features(
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor | None,
    num_nodes: int,
) -> torch.Tensor:
    """Build node descriptors directly from the structure graph."""
    device = edge_index.device
    dtype = edge_attr.dtype if edge_attr is not None else torch.float32

    if edge_index.numel() == 0:
        return torch.zeros((num_nodes, 10), device=device, dtype=dtype)

    _, dst = edge_index[0], edge_index[1]
    deg = degree(dst, num_nodes=num_nodes, dtype=dtype)
    deg_norm = deg / deg.clamp_min(1.0).max()
    log_deg = torch.log1p(deg)

    mean_rel_dist = torch.zeros(num_nodes, device=device, dtype=dtype)
    std_rel_dist = torch.zeros(num_nodes, device=device, dtype=dtype)
    max_rel_dist = torch.zeros(num_nodes, device=device, dtype=dtype)
    seq_frac = torch.zeros(num_nodes, device=device, dtype=dtype)
    spatial_frac = torch.zeros(num_nodes, device=device, dtype=dtype)
    self_frac = torch.zeros(num_nodes, device=device, dtype=dtype)

    if edge_attr is not None and edge_attr.numel() > 0:
        has_edge_type = _has_edge_type_columns(edge_attr)
        num_rbf = edge_attr.size(1) - 3 if has_edge_type else edge_attr.size(1)
        rbf = edge_attr[:, :num_rbf]
        basis_pos = torch.linspace(0.0, 1.0, num_rbf, device=device, dtype=dtype)
        rel_dist = (rbf * basis_pos).sum(dim=1) / rbf.sum(dim=1).clamp_min(1e-8)

        rel_sum = torch.zeros(num_nodes, device=device, dtype=dtype)
        rel_sum.index_add_(0, dst, rel_dist)
        mean_rel_dist = rel_sum / deg.clamp_min(1.0)

        rel_sq_sum = torch.zeros(num_nodes, device=device, dtype=dtype)
        rel_sq_sum.index_add_(0, dst, rel_dist * rel_dist)
        std_rel_dist = torch.sqrt(
            (rel_sq_sum / deg.clamp_min(1.0) - mean_rel_dist.square()).clamp_min(0.0)
        )

        max_rel_dist.scatter_reduce_(0, dst, rel_dist, reduce="amax", include_self=False)

        if has_edge_type:
            edge_type = edge_attr[:, -3:]
            spatial_count = torch.zeros(num_nodes, device=device, dtype=dtype)
            seq_count = torch.zeros(num_nodes, device=device, dtype=dtype)
            self_count = torch.zeros(num_nodes, device=device, dtype=dtype)
            spatial_count.index_add_(0, dst, edge_type[:, 0])
            seq_count.index_add_(0, dst, edge_type[:, 1])
            self_count.index_add_(0, dst, edge_type[:, 2])
            denom = deg.clamp_min(1.0)
            spatial_frac = spatial_count / denom
            seq_frac = seq_count / denom
            self_frac = self_count / denom

    is_isolated = (deg == 0).to(dtype)
    is_terminal = (deg == 1).to(dtype)

    return torch.stack(
        [
            deg_norm,
            log_deg,
            mean_rel_dist,
            std_rel_dist,
            max_rel_dist,
            spatial_frac,
            seq_frac,
            self_frac,
            is_isolated,
            is_terminal,
        ],
        dim=1,
    )

class ProposedACPGNN(nn.Module):
    """
    Final Proposed Architecture for ACP Classification.
    Key components (Ablation-Optimized): ESM Embeddings + GATv2 (with RBF edges) + Residual Connection + MaxPool
    (Modified to use a single convolutional layer)
    """
    def __init__(self, 
                 input_dim=None, 
                 hidden_dim=768, 
                 classifier_hidden_dim=512,
                 num_classes=9, 
                 heads=4, 
                 dropout_rate=0.1, 
                 edge_dim=16):    # RBF 特征维度
        super().__init__()
        
        if input_dim is None:
            raise ValueError("input_dim must be provided for ESM-based node features.")
        if int(classifier_hidden_dim) <= 0:
            raise ValueError(f'classifier_hidden_dim must be positive, got {classifier_hidden_dim}')

        self.dropout_rate = dropout_rate
        self.classifier_hidden_dim = int(classifier_hidden_dim)

        # ==========================================
        # 1. 节点初始特征映射 (ESM Embeddings -> Hidden)
        # ==========================================
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.input_norm = nn.LayerNorm(hidden_dim)

        # ==========================================
        # 2. 动态注意力图网络层 (单层 GATv2)
        # ==========================================
        self.conv1 = GATv2Conv(hidden_dim, hidden_dim // heads, heads=heads, 
                               dropout=dropout_rate, edge_dim=edge_dim)
        self.bn1 = BatchNorm(hidden_dim)

        # ==========================================
        # 3. 残差连接 (Residual)
        # ==========================================
        self.res_connection = nn.Linear(hidden_dim, hidden_dim)

        # ==========================================
        # 4. 节点级注意力映射 (供解释性分析)
        # ==========================================
        self.node_att_layer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_classes),
            nn.Sigmoid() 
        )

        # ==========================================
        # 5. 分类器 (注意：池化层 global_max_pool 无需在此初始化，直接在 forward 中调用)
        # ==========================================
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, self.classifier_hidden_dim),
            nn.LayerNorm(self.classifier_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(self.classifier_hidden_dim, num_classes)
        )

    def forward(self, data, return_att: bool = False, return_features: bool = False):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        
        # 确保数据中包含 RBF 边特征
        edge_attr = getattr(data, 'edge_attr', None)
        if edge_attr is None:
            raise ValueError("edge_attr (RBF features) is missing from the input data.")

        # 1. 初始特征投影
        x = self.input_proj(x)
        x = F.gelu(x)
        x = self.input_norm(x)
        
        # 保存用于残差连接的 identity
        identity = x

        # 2. 消息传递 (Single Layer)
        x = self.conv1(x, edge_index, edge_attr=edge_attr)
        x = self.bn1(x)
        
        # 3. 残差融合
        x = F.gelu(x + self.res_connection(identity))
        x = F.dropout(x, p=self.dropout_rate, training=self.training)

        # 可解释性分析提取
        node_att = None
        if return_att:
            node_att = self.node_att_layer(x)

        # 4. 全局最大池化聚合 (MaxPool - 消融实验证明最优)
        feat = global_max_pool(x, batch)
            
        # 5. 最终分类
        logits = self.classifier(feat)

        if return_features:
            return logits, feat
        if return_att:
            return logits, node_att
            
        return logits


class DualPoolACPGNN(nn.Module):
    """
    Proposed ACP-GNN with max+mean graph readout.
    This keeps the original GATv2/RBF/residual body and only changes graph-level pooling.
    """
    def __init__(self,
                 input_dim=None,
                 hidden_dim=768,
                 classifier_hidden_dim=512,
                 num_classes=9,
                 heads=4,
                 dropout_rate=0.1,
                 edge_dim=16):
        super().__init__()

        if input_dim is None:
            raise ValueError("input_dim must be provided for ESM-based node features.")
        if int(classifier_hidden_dim) <= 0:
            raise ValueError(f'classifier_hidden_dim must be positive, got {classifier_hidden_dim}')

        self.dropout_rate = dropout_rate
        self.classifier_hidden_dim = int(classifier_hidden_dim)

        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.input_norm = nn.LayerNorm(hidden_dim)
        self.conv1 = GATv2Conv(hidden_dim, hidden_dim // heads, heads=heads,
                               dropout=dropout_rate, edge_dim=edge_dim)
        self.bn1 = BatchNorm(hidden_dim)
        self.res_connection = nn.Linear(hidden_dim, hidden_dim)

        self.node_att_layer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_classes),
            nn.Sigmoid()
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, self.classifier_hidden_dim),
            nn.LayerNorm(self.classifier_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(self.classifier_hidden_dim, num_classes)
        )

    def forward(self, data, return_att: bool = False, return_features: bool = False):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        edge_attr = getattr(data, 'edge_attr', None)
        if edge_attr is None:
            raise ValueError("edge_attr (RBF features) is missing from the input data.")

        x = self.input_proj(x)
        x = F.gelu(x)
        x = self.input_norm(x)
        identity = x

        x = self.conv1(x, edge_index, edge_attr=edge_attr)
        x = self.bn1(x)
        x = F.gelu(x + self.res_connection(identity))
        x = F.dropout(x, p=self.dropout_rate, training=self.training)

        node_att = None
        if return_att:
            node_att = self.node_att_layer(x)

        feat = torch.cat([global_max_pool(x, batch), global_mean_pool(x, batch)], dim=-1)
        logits = self.classifier(feat)

        if return_features:
            return logits, feat
        if return_att:
            return logits, node_att
        return logits


class LabelCorrelationACPGNN(nn.Module):
    """
    Proposed ACP-GNN with a learnable residual label-correlation head.
    The correlation layer is zero-initialized, so training starts from the original logits.
    """
    def __init__(self,
                 input_dim=None,
                 hidden_dim=768,
                 classifier_hidden_dim=512,
                 num_classes=9,
                 heads=4,
                 dropout_rate=0.1,
                 edge_dim=16):
        super().__init__()

        if input_dim is None:
            raise ValueError("input_dim must be provided for ESM-based node features.")
        if int(classifier_hidden_dim) <= 0:
            raise ValueError(f'classifier_hidden_dim must be positive, got {classifier_hidden_dim}')

        self.dropout_rate = dropout_rate
        self.classifier_hidden_dim = int(classifier_hidden_dim)

        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.input_norm = nn.LayerNorm(hidden_dim)
        self.conv1 = GATv2Conv(hidden_dim, hidden_dim // heads, heads=heads,
                               dropout=dropout_rate, edge_dim=edge_dim)
        self.bn1 = BatchNorm(hidden_dim)
        self.res_connection = nn.Linear(hidden_dim, hidden_dim)

        self.node_att_layer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_classes),
            nn.Sigmoid()
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, self.classifier_hidden_dim),
            nn.LayerNorm(self.classifier_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(self.classifier_hidden_dim, num_classes)
        )
        self.label_correlation = nn.Linear(num_classes, num_classes, bias=False)
        nn.init.zeros_(self.label_correlation.weight)

    def forward(self, data, return_att: bool = False, return_features: bool = False):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        edge_attr = getattr(data, 'edge_attr', None)
        if edge_attr is None:
            raise ValueError("edge_attr (RBF features) is missing from the input data.")

        x = self.input_proj(x)
        x = F.gelu(x)
        x = self.input_norm(x)
        identity = x

        x = self.conv1(x, edge_index, edge_attr=edge_attr)
        x = self.bn1(x)
        x = F.gelu(x + self.res_connection(identity))
        x = F.dropout(x, p=self.dropout_rate, training=self.training)

        node_att = None
        if return_att:
            node_att = self.node_att_layer(x)

        feat = global_max_pool(x, batch)
        base_logits = self.classifier(feat)
        logits = base_logits + self.label_correlation(base_logits)

        if return_features:
            return logits, feat
        if return_att:
            return logits, node_att
        return logits


class AblationACPGNN(nn.Module):
    """
    Dedicated model for Leave-One-Out Ablation Studies.
    Based on the Proposed Architecture, with precise switches to disable specific components.
    (Modified to use a single convolutional layer)
    """
    def __init__(self, 
                 input_dim=None, 
                 hidden_dim=768, 
                 classifier_hidden_dim=512,
                 num_classes=9, 
                 heads=4, 
                 dropout_rate=0.1, 
                 edge_dim=16,
                 # --- Ablation Switches ---
                 gnn_type="gatv2",      # "gatv2" or "gat"
                 use_rbf=True,          # True or False
                 use_residual=True,     # True or False
                 pool_type="max",       # "max", "attention", or "mean"
                 ablation_mode="none"   # "none", "no_structure", "no_sequence"
                 ):
        super().__init__()
        
        if input_dim is None:
            raise ValueError("input_dim must be provided.")

        self.dropout_rate = dropout_rate
        self.use_rbf = use_rbf
        self.use_residual = use_residual
        self.pool_type = pool_type
        self.ablation_mode = ablation_mode  # 保存消融模式
        self.structure_descriptor_dim = 10

        # 1. 初始特征投影
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.structure_input_proj = nn.Linear(self.structure_descriptor_dim, hidden_dim)
        self.input_norm = nn.LayerNorm(hidden_dim)

        # 2. 图卷积层设置 (消融 GATv2 vs GAT, 以及是否使用 RBF 边 - 单层)
        actual_edge_dim = edge_dim if self.use_rbf else None
        ConvLayer = GATv2Conv if gnn_type == "gatv2" else GATConv

        self.conv1 = ConvLayer(hidden_dim, hidden_dim // heads, heads=heads, 
                               dropout=dropout_rate, edge_dim=actual_edge_dim)
        self.bn1 = BatchNorm(hidden_dim)

        # 3. 残差连接设置 (消融 Residual)
        if self.use_residual:
            self.res_connection = nn.Linear(hidden_dim, hidden_dim)

        # 4. 池化层设置 (消融 AttentionPool vs MaxPool vs MeanPool)
        if self.pool_type == "attention":
            self.att_pool = AttentionalAggregation(gate_nn=nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Linear(hidden_dim // 2, 1)
            ))

        # 5. 分类器
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, int(classifier_hidden_dim)),
            nn.LayerNorm(int(classifier_hidden_dim)),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(int(classifier_hidden_dim), num_classes)
        )

    def forward(self, data, return_features: bool = False):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        
        # ==========================================
        # [新增] 数据级消融干预核心逻辑
        # ==========================================
        if self.ablation_mode == "no_sequence":
            # 抹除序列语义，仅保留从结构图导出的节点结构描述符。
            x = build_structure_only_node_features(
                edge_index=edge_index,
                edge_attr=getattr(data, 'edge_attr', None),
                num_nodes=x.size(0),
            )
            
        if self.ablation_mode == "no_structure":
            # 抹除结构信息，仅依赖序列：强制转换为自环 (Self-loops)
            num_nodes = x.size(0)
            edge_index = torch.arange(num_nodes, device=x.device).repeat(2, 1)
            # 自环没有距离概念，必须强制弃用边特征
            edge_attr = None 
        else:
            # 正常处理边特征
            edge_attr = getattr(data, 'edge_attr', None) if self.use_rbf else None
        # ==========================================

        # 1. 投影
        if self.ablation_mode == "no_sequence":
            x = self.structure_input_proj(x)
        else:
            x = self.input_proj(x)
        x = F.gelu(x)
        x = self.input_norm(x)
        
        identity = x # 保存用于残差

        # 2. 消息传递 (Single Layer)
        x = self.conv1(x, edge_index, edge_attr=edge_attr)
        x = self.bn1(x)
        
        # 3. 残差融合
        if self.use_residual:
            x = F.gelu(x + self.res_connection(identity))
        else:
            x = F.gelu(x)
            
        x = F.dropout(x, p=self.dropout_rate, training=self.training)

        # 4. 聚合池化
        if self.pool_type == "attention":
            feat = self.att_pool(x, batch)
        elif self.pool_type == "max":
            feat = global_max_pool(x, batch)
        elif self.pool_type == "mean":
            feat = global_mean_pool(x, batch)
        else:
            raise ValueError(f"Unknown pool_type: {self.pool_type}")
            
        # 5. 分类
        logits = self.classifier(feat)
        if return_features:
            return logits, feat
        return logits


import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (
    GATConv, GATv2Conv, TransformerConv, GINEConv, NNConv,
    BatchNorm, global_max_pool
)

class MultiConvACPGNN(nn.Module):
    """
    Multi-Convolutional Graph Neural Network for Anti-Cancer Peptide Prediction.
    A unified framework designed to benchmark different edge-aware GNN backbones.
    (Modified to use exactly 1 convolutional layer per model type)
    """
    def __init__(self, 
                 input_dim=None, 
                 hidden_dim=768, 
                 classifier_hidden_dim=512,
                 num_classes=9, 
                 heads=4, 
                 dropout_rate=0.1, 
                 edge_dim=16,
                 conv_type="gatv2"  # 可选: "gatv2", "gat", "transformer", "gine", "nnconv"
                 ):
        super().__init__()
        
        if input_dim is None:
            raise ValueError("input_dim must be provided.")

        self.dropout_rate = dropout_rate
        self.conv_type = conv_type.lower()

        # 1. Input Projection (初始节点特征映射)
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.input_norm = nn.LayerNorm(hidden_dim)

        # 2. Dynamic Convolutional Backbone (动态切换图卷积层 - 统一改为 1 层)
        # 注意: 这里选取的所有网络均原生支持连续的多维边特征 (edge_attr)
        if self.conv_type == "gatv2":
            self.conv1 = GATv2Conv(hidden_dim, hidden_dim // heads, heads=heads, dropout=dropout_rate, edge_dim=edge_dim)
            
        elif self.conv_type == "gat":
            self.conv1 = GATConv(hidden_dim, hidden_dim // heads, heads=heads, dropout=dropout_rate, edge_dim=edge_dim)
            
        elif self.conv_type == "transformer":
            self.conv1 = TransformerConv(hidden_dim, hidden_dim // heads, heads=heads, dropout=dropout_rate, edge_dim=edge_dim)
            
        elif self.conv_type == "gine":
            def make_gine_mlp():
                return nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.BatchNorm1d(hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, hidden_dim)
                )
            self.conv1 = GINEConv(make_gine_mlp(), edge_dim=edge_dim)
            
        elif self.conv_type == "nnconv":
            def make_edge_nn():
                return nn.Sequential(
                    nn.Linear(edge_dim, 64),
                    nn.GELU(),
                    nn.Linear(64, hidden_dim * hidden_dim)
                )
            self.conv1 = NNConv(hidden_dim, hidden_dim, make_edge_nn(), aggr='mean')
        else:
            raise ValueError(f"Unsupported Convolution Type: {self.conv_type}")

        # 只保留一层的 BatchNorm
        self.bn1 = BatchNorm(hidden_dim)

        # 3. Residual Connection (缓解过平滑)
        self.res_connection = nn.Linear(hidden_dim, hidden_dim)

        # 4. Classifier Head (基于全局最大池化特征进行分类)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, int(classifier_hidden_dim)),
            nn.LayerNorm(int(classifier_hidden_dim)),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(int(classifier_hidden_dim), num_classes)
        )

    def forward(self, data, return_features: bool = False):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        
        # 安全获取边特征，防止由于数据集构建问题导致的报错
        edge_attr = getattr(data, 'edge_attr', None)
        if edge_attr is None:
            raise ValueError(f"Model '{self.conv_type}' requires edge_attr, but none was found in the data batch.")

        # ==========================================
        # 1. 投影层
        # ==========================================
        x = self.input_proj(x)
        x = F.gelu(x)
        x = self.input_norm(x)
        identity = x # 保存用于残差连接

        # ==========================================
        # 2. 消息传递 (Single Graph Convolution)
        # ==========================================
        # 现在每个模型只有这一层卷积
        x = self.conv1(x, edge_index, edge_attr=edge_attr)
        x = self.bn1(x)

        # ==========================================
        # 3. 残差融合 (Residual Addition)
        # ==========================================
        # 卷积完成后直接与投影后的特征进行残差连接
        x = F.gelu(x + self.res_connection(identity))
        x = F.dropout(x, p=self.dropout_rate, training=self.training)

        # ==========================================
        # 4. 读出操作 (Readout / Global Pooling)
        # ==========================================
        feat = global_max_pool(x, batch)
            
        # ==========================================
        # 5. 最终分类 (Classification)
        # ==========================================
        logits = self.classifier(feat)
        if return_features:
            return logits, feat
        return logits

class LayerAblationACPGNN(nn.Module):
    """
    专门用于探索层数 (Depth) 影响的动态模型。
    固定使用表现最好的卷积核（例如 GATv2），暴露 num_layers 参数。
    """
    def __init__(self, 
                 input_dim=None, 
                 hidden_dim=768, 
                 classifier_hidden_dim=512,
                 num_classes=9, 
                 heads=4, 
                 dropout_rate=0.1, 
                 edge_dim=16,
                 num_layers=2  # <--- 新增核心参数：控制GNN层数
                 ):
        super().__init__()
        
        if input_dim is None:
            raise ValueError("input_dim must be provided.")

        self.dropout_rate = dropout_rate
        self.num_layers = num_layers

        # 1. 初始节点特征投影
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.input_norm = nn.LayerNorm(hidden_dim)

        # 2. 动态构建图卷积层和归一化层
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()

        for _ in range(self.num_layers):
            # 以 GATv2 为例
            self.convs.append(
                GATv2Conv(hidden_dim, hidden_dim // heads, heads=heads, dropout=dropout_rate, edge_dim=edge_dim)
            )
            self.bns.append(BatchNorm(hidden_dim))

        # 3. 残差连接 (缓解深层网络的梯度和过平滑问题)
        self.res_connection = nn.Linear(hidden_dim, hidden_dim)

        # 4. 分类器
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, int(classifier_hidden_dim)),
            nn.LayerNorm(int(classifier_hidden_dim)),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(int(classifier_hidden_dim), num_classes)
        )

    def forward(self, data, return_features: bool = False):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        edge_attr = getattr(data, 'edge_attr', None)

        # 投影
        x = self.input_proj(x)
        x = F.gelu(x)
        x = self.input_norm(x)
        identity = x # 保存初始投影特征用于残差

        # 动态多层消息传递
        for i in range(self.num_layers):
            x = self.convs[i](x, edge_index, edge_attr=edge_attr)
            x = self.bns[i](x)
            # 最后一层之前使用 Dropout
            if i != self.num_layers - 1:
                x = F.gelu(x)
                x = F.dropout(x, p=self.dropout_rate, training=self.training)

        # 全局残差融合
        x = F.gelu(x + self.res_connection(identity))

        # 全局池化与分类
        feat = global_max_pool(x, batch)
        logits = self.classifier(feat)
        if return_features:
            return logits, feat
        return logits
