
# -*- coding: utf-8 -*-
# metric.py 

import json
from typing import List, Tuple, Dict, Union, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch_scatter import scatter_add

from sklearn.metrics import (
    f1_score,
    fbeta_score,
    roc_auc_score,
    average_precision_score,
    matthews_corrcoef,
    confusion_matrix,
    hamming_loss,
    accuracy_score,
    classification_report,
)



# =========================
# Data / training utilities
# =========================
def compute_pos_weight(train_df: pd.DataFrame, K: int) -> torch.Tensor:
    Y = np.stack([np.array(json.loads(s), dtype=np.float32) for s in train_df["y_multi"]])
    pos = Y.sum(axis=0)
    neg = Y.shape[0] - pos
    return torch.tensor(neg / (pos + 1e-6), dtype=torch.float32)




from torch_scatter import scatter_add

def attention_entropy(att: torch.Tensor, batch_index: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    # 1. 计算每个节点的熵 [N, D]
    ent_node = -(att * torch.log(att + eps))
    
    # 获取节点总数 N
    num_nodes = ent_node.size(0)
    
    # --- 关键检查逻辑 ---
    if batch_index.size(0) != num_nodes:
        # 如果 batch_index 长度是 32 而不是 676，说明传错了变量
        # 尝试从 att 的设备上生成一个伪 batch 索引（仅用于跑通，但建议查明原因）
        print(f"警告: 维度不匹配! att有{num_nodes}个节点, 但batch索引只有{batch_index.size(0)}个。")
        raise RuntimeError(f"维度不匹配：请确保传入的是 data.batch (节点级索引)，而不是 batch (图级对象)。")

    # 2. 维度对齐 [N] -> [N, D]
    if ent_node.dim() > 1:
        # unsqueeze(-1) 把 [676] 变成 [676, 1]
        # expand_as 把 [676, 1] 变成 [676, D]
        idx = batch_index.unsqueeze(-1).expand_as(ent_node)
    else:
        idx = batch_index

    # 3. 聚合
    ent_graph = scatter_add(ent_node, idx, dim=0)
    return ent_graph.mean()


@torch.no_grad()
def collect_probs(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs_list, true_list = [], []
    for batch in loader:
        batch = batch.to(device)
        logits = model(batch)
        prob = torch.sigmoid(logits).cpu().numpy()

        y = batch.y
        if y.dim() == 1:
            y = y.view(batch.num_graphs, -1)
        y = y.cpu().numpy()

        probs_list.append(prob)
        true_list.append(y)
    return np.vstack(probs_list), np.vstack(true_list)



from sklearn.metrics import matthews_corrcoef, fbeta_score
import numpy as np
from typing import List

def find_best_thresholds_per_class(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    grid: List[float],
    metric_target: str = "mcc",  # 建议默认改为 mcc
    beta: float = 1.0,
) -> np.ndarray:
    """
    Per-class threshold tuning.
    - metric_target="mcc": Maximizes Matthews Correlation Coefficient (对不平衡数据最稳健，兼顾特异性)
    - metric_target="f1": Maximizes F1-score
    """
    K = y_true.shape[1]
    best_thr = np.full(K, 0.5, dtype=np.float32)

    y_true_int = y_true.astype(int)
    for k in range(K):
        best_score = -1.0
        for t in grid:
            pred = (y_prob[:, k] >= t).astype(int)
            
            # 使用 MCC 寻找最佳阈值
            if metric_target == "mcc":
                # 防止极端阈值导致某类全0或全1报错，加入try-except或直接计算
                score = matthews_corrcoef(y_true_int[:, k], pred)
            else:
                score = fbeta_score(y_true_int[:, k], pred, beta=beta, zero_division=0)
                
            if score > best_score:
                best_score = score
                best_thr[k] = t
                
    return best_thr


def find_best_global_threshold_micro(y_true: np.ndarray, y_prob: np.ndarray, grid: List[float]) -> float:
    """
    Global scalar threshold maximizing micro-F1 (treat all label-instances as one pool).
    """
    best_t, best_micro = 0.5, -1.0
    y_true_int = y_true.astype(int)
    for t in grid:
        y_pred = (y_prob >= float(t)).astype(int)
        micro = f1_score(y_true_int, y_pred, average="micro", zero_division=0)
        if micro > best_micro:
            best_micro = micro
            best_t = t
    return float(best_t)


# =========================
# Metrics (paper standard)
# =========================
def _safe_auc_micro_macro(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[float, float, List[Optional[float]]]:
    """
    Returns: (auc_micro, auc_macro, auc_per_class)
    If a class has only one label present in y_true[:,k], its AUC is None.
    """
    auc_per_class: List[Optional[float]] = []
    for k in range(y_true.shape[1]):
        col = y_true[:, k]
        if len(np.unique(col)) < 2:
            auc_per_class.append(None)
        else:
            auc_per_class.append(float(roc_auc_score(col, y_prob[:, k])))

    # micro/macro AUC for multilabel indicator
    try:
        auc_micro = float(roc_auc_score(y_true, y_prob, average="micro"))
    except Exception:
        auc_micro = 0.5
    try:
        # macro averages over classes with valid AUC; sklearn may error if too many invalid classes
        valid = [a for a in auc_per_class if a is not None]
        auc_macro = float(np.mean(valid)) if len(valid) > 0 else 0.5
    except Exception:
        auc_macro = 0.5

    return auc_micro, auc_macro, auc_per_class


def _safe_auprc_micro_macro(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[float, float, List[Optional[float]]]:
    """
    Returns: (auprc_micro, auprc_macro, auprc_per_class)
    If a class has only one label present in y_true[:,k], its AUPRC is None.
    """
    ap_per_class: List[Optional[float]] = []
    for k in range(y_true.shape[1]):
        col = y_true[:, k]
        if len(np.unique(col)) < 2:
            ap_per_class.append(None)
        else:
            ap_per_class.append(float(average_precision_score(col, y_prob[:, k])))

    try:
        auprc_micro = float(average_precision_score(y_true.ravel(), y_prob.ravel()))
    except Exception:
        auprc_micro = 0.0

    valid = [a for a in ap_per_class if a is not None]
    auprc_macro = float(np.mean(valid)) if len(valid) > 0 else 0.0

    return auprc_micro, auprc_macro, ap_per_class


def evaluate_all_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: Union[float, np.ndarray],
    classes: List[str] = None
) -> Dict:
    """
    Paper-friendly multi-label evaluation.

    Keeps runner compatibility keys:
      - "ACC", "SE", "SP", "AUC", "MCC", "F1-Score", "Hamming Loss", "Subset Accuracy"
    And additionally provides:
      - "F1_micro", "F1_macro", "AUC_micro", "AUC_macro", "AUC_per_class"
      - "AUPRC_micro", "AUPRC_macro", "AUPRC_per_class"
      - "per_class_metrics" (structured per-label rows for downstream CSV export)
    """
    # 1) Binarize
    if np.isscalar(threshold):
        y_pred = (y_prob >= float(threshold)).astype(int)
    else:
        y_pred = (y_prob >= np.asarray(threshold).reshape(1, -1)).astype(int)

    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)

    # 2) Sample-based metrics
    h_loss = float(hamming_loss(y_true, y_pred))
    subset_acc = float(accuracy_score(y_true, y_pred))  # exact match ratio

    # 3) Micro pool stats via flatten (element-wise)
    y_true_flat = y_true.ravel()
    y_pred_flat = y_pred.ravel()

    # Force 2x2 confusion matrix to avoid ravel crash
    tn, fp, fn, tp = confusion_matrix(y_true_flat, y_pred_flat, labels=[0, 1]).ravel()

    total = tp + tn + fp + fn
    acc_label = (tp + tn) / total if total > 0 else 0.0  # label-wise accuracy = 1 - hamming loss
    se = tp / (tp + fn) if (tp + fn) > 0 else 0.0       # sensitivity (micro recall over label-instances)
    sp = tn / (tn + fp) if (tn + fp) > 0 else 0.0       # specificity

    # 4) F1 micro/macro (true multilabel averaging)
    f1_micro = float(f1_score(y_true, y_pred, average="micro", zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    # 5) MCC on flattened label-instances
    mcc = float(matthews_corrcoef(y_true_flat, y_pred_flat))

    # 6) AUC / AUPRC (threshold-free)
    auc_micro, auc_macro, auc_per_class = _safe_auc_micro_macro(y_true, y_prob)
    auprc_micro, auprc_macro, auprc_per_class = _safe_auprc_micro_macro(y_true, y_prob)
    
    # ==========================================
    # [新增] 构建供 Delta 分析使用的单标签独立指标字典
    # ==========================================
    per_class_metrics = []
    if classes is not None:
        for k, class_name in enumerate(classes):
            # 提取当前类的真实标签和预测结果
            y_true_k = y_true[:, k]
            y_pred_k = y_pred[:, k]
            tn_k, fp_k, fn_k, tp_k = confusion_matrix(y_true_k, y_pred_k, labels=[0, 1]).ravel()
            
            precision_k = float(tp_k / (tp_k + fp_k)) if (tp_k + fp_k) > 0 else 0.0
            recall_k = float(tp_k / (tp_k + fn_k)) if (tp_k + fn_k) > 0 else 0.0
            specificity_k = float(tn_k / (tn_k + fp_k)) if (tn_k + fp_k) > 0 else 0.0
            accuracy_k = float((tp_k + tn_k) / (tp_k + tn_k + fp_k + fn_k)) if (tp_k + tn_k + fp_k + fn_k) > 0 else 0.0
            support = int(np.sum(y_true_k))
            f1_k = float(f1_score(y_true_k, y_pred_k, zero_division=0))
            mcc_k = float(matthews_corrcoef(y_true_k, y_pred_k))
            
            per_class_metrics.append({
                "Label": class_name,
                "Support": support,
                "ACC": accuracy_k,
                "Precision": precision_k,
                "Recall": recall_k,
                "Specificity": specificity_k,
                "AUPRC": auprc_per_class[k] if auprc_per_class[k] is not None else np.nan,
                "AUC": auc_per_class[k] if auc_per_class[k] is not None else np.nan,
                "F1": f1_k,
                "MCC": mcc_k,
                "TP": int(tp_k),
                "TN": int(tn_k),
                "FP": int(fp_k),
                "FN": int(fn_k),
            })
    # 7) Return dict (runner compatibility + richer paper metrics)
    res = {
        # Runner keys (keep)
        "ACC": float(acc_label),
        "SE": float(se),
        "SP": float(sp),
        "AUC": float(auc_micro),          # keep "AUC" as micro for compatibility with your logs
        "MCC": float(mcc),
        "F1-Score": float(f1_micro),      # keep as micro-F1
        "Hamming Loss": float(h_loss),
        "Subset Accuracy": float(subset_acc),

        # Extra paper-friendly keys
        "F1_micro": float(f1_micro),
        "F1_macro": float(f1_macro),
        "AUC_micro": float(auc_micro),
        "AUC_macro": float(auc_macro),
        "AUC_per_class": auc_per_class,
        "AUPRC_micro": float(auprc_micro),
        "AUPRC_macro": float(auprc_macro),
        "AUPRC_per_class": auprc_per_class,
        "per_class_metrics": per_class_metrics,
    }

    # 8) Report
    if classes is not None:
        base_report = classification_report(
            y_true, y_pred, target_names=classes, zero_division=0
        )

        header = "Overall Performance Metrics:\n"
        header += "-" * 30 + "\n"
        header += f"Label Accuracy (1-HL): {acc_label:.4f}\n"
        header += f"Sensitivity (micro):   {se:.4f}\n"
        header += f"Specificity (micro):   {sp:.4f}\n"
        header += f"AUC (micro):           {auc_micro:.4f}\n"
        header += f"AUC (macro):           {auc_macro:.4f}\n"
        header += f"AUPRC (micro):         {auprc_micro:.4f}\n"
        header += f"AUPRC (macro):         {auprc_macro:.4f}\n"
        header += f"MCC (micro):           {mcc:.4f}\n"
        header += f"F1 (micro):            {f1_micro:.4f}\n"
        header += f"F1 (macro):            {f1_macro:.4f}\n"
        header += f"Hamming Loss:          {h_loss:.4f}\n"
        header += f"Subset Accuracy:       {subset_acc:.4f}\n"
        header += "-" * 30 + "\n\nDetailed Report per Class:\n"

        res["classification_report"] = header + base_report

    return res


class MasterEvaluator:
    def __init__(self, classes: List[str], config: Dict = None):
        """
        :param classes: 类别名称列表
        :param config: 配置字典，例如 {"eval_mode": "fixed", "grid_size": 50}
        """
        self.classes = classes
        self.config = config or {"eval_mode": "fixed"} # 默认固定0.5
        self.grid = np.linspace(0.01, 0.95, self.config.get("grid_size", 50))

    def run_evaluation(self, y_true: np.ndarray, y_prob: np.ndarray) -> Dict:
        """
        主评估入口
        """
        mode = self.config.get("eval_mode", "fixed")
        
        if mode == "optimized":
            # 模式：动态寻优 (Research/Your Paper Mode)
            print(">>> [Evaluation] Mode: Optimized (Per-class threshold tuning)")
            thresholds = find_best_thresholds_per_class(
                y_true, y_prob, grid=self.grid, metric_target="mcc"
            )
        else:
            # 模式：默认 0.5 (Benchmark/Reference Mode)
            print(">>> [Evaluation] Mode: Fixed (Threshold = 0.5)")
            thresholds = 0.5

        # 调用你原封不动的 evaluate_all_metrics 函数
        # 确保返回所有指标：ACC, SE, SP, AUC, MCC, F1, AUPRC 以及 per_class 系列
        results = evaluate_all_metrics(
            y_true=y_true, 
            y_prob=y_prob, 
            threshold=thresholds, 
            classes=self.classes
        )
        
        # 如果是优化模式，记录下寻找出来的阈值，方便后续分析
        if mode == "optimized":
            results["used_thresholds"] = thresholds.tolist()
            
        return results


# 通过这个参数控制评估模式，默认为 fixed (0.5)
    # parser.add_argument('--eval_mode', type=str, default='fixed', 
    #                     choices=['fixed', 'optimized'],
    #                     help='fixed: use 0.5, optimized: per-class tuning')




# def compute_metric_labelwise(labels, outputs, thres = 0.5, show_detail = True):
#     results_all = []
#     for i in range(len(all_labels)):
#         label = all_labels[i]
# #        print(label)
#         labels_i, outputs_i = labels[:, i], outputs[:, i]
#         tn, fp, fn, tp = confusion_matrix(labels_i, outputs_i > thres).ravel()
#         accuracy = (tp + tn) / (tn + fp + fn + tp + 1e-20)
#         sensitivity = tp / (tp + fp + 1e-20)
#         specificity = tn / (tn + fp + 1e-20)
#         precision = sensitivity
#         recall = tp / (tp+fn + + 1e-20)
#         f1score = 2 * (precision * recall) / (precision + recall + 1e-20)
#         mcc = matthews_corrcoef(labels_i, outputs_i > thres)
#         auc_val, precision, recall = compute_auroc(labels_i, outputs_i)
#         results_all.append([auc_val, accuracy, sensitivity, specificity, f1score, mcc])
#         if show_detail:
#             print(f'{round(auc_val, 3)}\t{round(accuracy,3)}\t{round(sensitivity,3)}\t{round(specificity,3)}\t{round(f1score,3)}\t{round(mcc, 3)}')
#     results_all = np.array(results_all)
#     metric_all = np.mean(results_all, axis = 0)
#     auc_val, accuracy, sensitivity, specificity, f1score, mcc = metric_all
#     print('Average')
#     print(f'{round(auc_val, 3)}\t{round(accuracy,3)}\t{round(sensitivity,3)}\t{round(specificity,3)}\t{round(f1score,3)}\t{round(mcc, 3)}')
    
# def compute_metric_score(labels, outputs, thres = 0.5, show = True):
#     y_true, y_pred = labels, outputs > thres
#     '''
#     print('------Weighted------')
#     print('Weighted precision', precision_score(y_true, y_pred, average='weighted'))
#     print('Weighted recall', recall_score(y_true, y_pred, average='weighted'))
#     print('Weighted f1-score', f1_score(y_true, y_pred, average='weighted'))
#     '''
#     accuracy_per_class = [accuracy_score(y_true[:, i], y_pred[:, i]) for i in range(len(all_labels))]
# #    print(accuracy_per_class)
#     if show:
#         print('------Macro------')
#     #    print(accuracy_per_class)
#         print('Macro accuracy', np.mean(accuracy_per_class))
#         print('Macro precision', precision_score(y_true, y_pred, average='macro'))
#         print('Macro recall', recall_score(y_true, y_pred, average='macro'))
#         print('Macro f1-score', f1_score(y_true, y_pred, average='macro'))
#         print('------Micro------')
#         print('Micro accuracy', accuracy_score(y_true.ravel(), y_pred.ravel()))
#         print('Micro precision', precision_score(y_true, y_pred, average='micro'))
#         print('Micro recall', recall_score(y_true, y_pred, average='micro'))
#         print('Micro f1-score', f1_score(y_true, y_pred, average='micro'))
#         print('------Hamming loss------')
#         print('Hamming loss', hamming_loss(y_true, y_pred))
