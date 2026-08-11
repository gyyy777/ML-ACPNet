# -*- coding: utf-8 -*-
# runner.py

import os
os.environ.setdefault('MPLCONFIGDIR', os.path.join('/tmp', 'mplconfig_acp'))
os.makedirs(os.environ['MPLCONFIGDIR'], exist_ok=True)
import pickle
import datetime
import json
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.loader import DataLoader
from sklearn.metrics import roc_auc_score

from util import AsymmetricLoss, WeightedAsymmetricLoss, ensure_dir

# Output layout
str_time = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
run_root = os.environ.get('ACP_MAIN_RUN_ROOT', os.path.join('output', 'main_gnn_runs', f'main_gnn_{str_time}'))
tmp_dir = ''
result_dir = ''
pca_root_dir = ''
baseline_root_dir = ''


def configure_output(run_root_path: str = None, create: bool = True):
    """Configure ordered output directories for GNN training/prediction artifacts."""
    global run_root, tmp_dir, result_dir, pca_root_dir, baseline_root_dir
    run_root = run_root_path or run_root
    tmp_dir = os.path.join(run_root, 'checkpoints')
    result_dir = os.path.join(run_root, 'predictions')
    pca_root_dir = os.path.join(run_root, 'figures', 'pca')
    baseline_root_dir = os.path.join(run_root, 'baselines')
    if create:
        for path in [run_root, tmp_dir, result_dir, pca_root_dir, baseline_root_dir]:
            ensure_dir(path)
    return {
        'run_root': run_root,
        'checkpoints': tmp_dir,
        'predictions': result_dir,
        'pca': pca_root_dir,
        'baselines': baseline_root_dir,
    }


configure_output(run_root, create=False)


def _safe_torch_load(path, map_location=None):
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)


SUPPORTED_LOSSES = ('asymmetric', 'bce', 'weighted_bce', 'weighted_asymmetric')
SUPPORTED_SCHEDULERS = ('cosine', 'plateau')


class ExponentialMovingAverage:
    def __init__(self, model: nn.Module, decay: float):
        self.decay = float(decay)
        if not (0.0 < self.decay < 1.0):
            raise ValueError(f'ema_decay must be in (0, 1), got {decay}')
        self.shadow = {
            key: value.detach().clone()
            for key, value in model.state_dict().items()
        }
        self.backup = None

    def update(self, model: nn.Module):
        with torch.no_grad():
            for key, value in model.state_dict().items():
                shadow_value = self.shadow[key]
                if torch.is_floating_point(value):
                    shadow_value.mul_(self.decay).add_(value.detach(), alpha=1.0 - self.decay)
                else:
                    shadow_value.copy_(value.detach())

    def apply_shadow(self, model: nn.Module):
        if self.backup is not None:
            raise RuntimeError('EMA shadow is already applied.')
        self.backup = {
            key: value.detach().clone()
            for key, value in model.state_dict().items()
        }
        with torch.no_grad():
            for key, value in model.state_dict().items():
                value.copy_(self.shadow[key])

    def restore(self, model: nn.Module):
        if self.backup is None:
            return
        with torch.no_grad():
            for key, value in model.state_dict().items():
                value.copy_(self.backup[key])
        self.backup = None

    def state_dict(self):
        return {
            key: value.detach().clone()
            for key, value in self.shadow.items()
        }


def _labels_from_dataframe(df):
    rows = []
    for value in df['y_multi'].tolist():
        if isinstance(value, str):
            rows.append(np.asarray(json.loads(value), dtype=np.float32))
        else:
            rows.append(np.asarray(value, dtype=np.float32))
    return np.vstack(rows)


def _label_matrix_from_dataset(dataset):
    if hasattr(dataset, 'df'):
        return _labels_from_dataframe(dataset.df.reset_index(drop=True))

    if hasattr(dataset, 'dataset') and hasattr(dataset, 'indices') and hasattr(dataset.dataset, 'df'):
        base_df = dataset.dataset.df.iloc[list(dataset.indices)].reset_index(drop=True)
        return _labels_from_dataframe(base_df)

    rows = []
    for item in dataset:
        y = getattr(item, 'y', None)
        if y is None:
            raise ValueError('Cannot infer class weights: dataset items do not expose y labels.')
        rows.append(np.asarray(y.detach().cpu().numpy(), dtype=np.float32).reshape(-1))
    return np.vstack(rows)


def infer_pos_weight_from_dataset(dataset):
    labels = _label_matrix_from_dataset(dataset)
    pos = labels.sum(axis=0)
    neg = labels.shape[0] - pos
    pos_weight = neg / np.clip(pos, 1.0, None)
    return torch.tensor(pos_weight, dtype=torch.float32)


def _build_criterion(loss_type: str, device: torch.device, loss_kwargs=None):
    loss_type = str(loss_type).lower()
    loss_kwargs = dict(loss_kwargs or {})

    if loss_type == 'bce':
        return nn.BCEWithLogitsLoss()
    if loss_type == 'weighted_bce':
        pos_weight = loss_kwargs.get('pos_weight')
        if pos_weight is None:
            raise ValueError("weighted_bce requires loss_kwargs['pos_weight'].")
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))
    if loss_type == 'asymmetric':
        return AsymmetricLoss()
    if loss_type == 'weighted_asymmetric':
        pos_weight = loss_kwargs.get('pos_weight')
        if pos_weight is None:
            raise ValueError("weighted_asymmetric requires loss_kwargs['pos_weight'].")
        return WeightedAsymmetricLoss(pos_weight=pos_weight.to(device))

    raise ValueError(f'Unsupported loss_type: {loss_type}. Supported: {sorted(SUPPORTED_LOSSES)}')


def _group_labels_for_pca(labels: np.ndarray):
    labels = np.asarray(labels)

    if labels.ndim == 1:
        unique_labels = sorted(int(x) for x in np.unique(labels))
        legend_names = {idx: f'Class {idx}' for idx in unique_labels}
        return labels.astype(int), legend_names

    if labels.ndim == 2:
        group_labels = np.full(labels.shape[0], -1, dtype=int)
        positive_mask = labels > 0.5
        has_positive = positive_mask.any(axis=1)
        if np.any(has_positive):
            # 多标签样本可能对应多个正类；这里只取第一个正类用于可视化分组，避免图例爆炸。
            group_labels[has_positive] = positive_mask[has_positive].argmax(axis=1)
        legend_names = {-1: 'No label'}
        legend_names.update({idx: f'Class {idx}' for idx in range(labels.shape[1])})
        return group_labels, legend_names

    raise ValueError(f'Unsupported label shape for PCA: {labels.shape}')



def _plot_pca_on_axis(ax, features: np.ndarray, labels: np.ndarray, title: str):
    if features is None or len(features) < 2:
        ax.text(0.5, 0.5, 'Not enough samples for PCA', ha='center', va='center')
        ax.set_axis_off()
        return

    num_components = min(2, features.shape[0], features.shape[1])
    if num_components < 2:
        ax.text(0.5, 0.5, 'Feature dimension is too small for PCA', ha='center', va='center')
        ax.set_axis_off()
        return

    projected = PCA(n_components=2).fit_transform(features)
    grouped_labels, legend_names = _group_labels_for_pca(labels)
    unique_groups = sorted(int(x) for x in np.unique(grouped_labels))
    color_map = plt.cm.get_cmap('tab10' if len(unique_groups) <= 10 else 'tab20', max(len(unique_groups), 1))

    for color_idx, group_idx in enumerate(unique_groups):
        mask = grouped_labels == group_idx
        ax.scatter(
            projected[mask, 0],
            projected[mask, 1],
            s=18,
            alpha=0.75,
            label=legend_names.get(group_idx, f'Class {group_idx}'),
            color=color_map(color_idx),
        )

    ax.set_title(title)
    ax.set_xlabel('PC1')
    ax.set_ylabel('PC2')
    ax.grid(alpha=0.2)
    if len(unique_groups) <= 10:
        ax.legend(fontsize=8, loc='best')



def _save_train_val_pca(train_features, train_labels, val_features, val_labels, save_path: str, title: str):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    _plot_pca_on_axis(axes[0], train_features, train_labels, 'Train')
    _plot_pca_on_axis(axes[1], val_features, val_labels, 'Validation')
    fig.suptitle(title)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(save_path, dpi=200)
    plt.close(fig)



def _save_single_pca(features, labels, save_path: str, title: str):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    _plot_pca_on_axis(ax, features, labels, title)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def save_train_mean_baseline(train_dataset, model_name: str, fold_idx: int, save_root: str = None):
    """Save train-set mean baselines for IG node inputs."""
    baseline_dir = save_root or os.path.join(baseline_root_dir, model_name, f'fold_{fold_idx}')
    os.makedirs(baseline_dir, exist_ok=True)
    baseline_path = os.path.join(baseline_dir, 'train_mean_baseline.pt')
    phys_baseline_path = os.path.join(baseline_dir, 'train_mean_phys_baseline.pt')
    metadata_path = os.path.join(baseline_dir, 'train_mean_baseline_meta.json')

    sum_vec = None
    sum_phys = None
    total_nodes = 0
    total_phys_nodes = 0
    total_graphs = 0

    for data in tqdm(train_dataset, desc=f'Computing train mean baselines {model_name} (Fold {fold_idx})'):
        x = getattr(data, 'x', None)
        if x is not None and x.numel() > 0:
            x = x.detach().float().cpu()
            current_sum = x.sum(dim=0)
            sum_vec = current_sum if sum_vec is None else sum_vec + current_sum
            total_nodes += int(x.shape[0])

        phys = getattr(data, 'phys_feat', None)
        if phys is not None and phys.numel() > 0:
            phys = phys.detach().float().cpu()
            current_phys_sum = phys.sum(dim=0)
            sum_phys = current_phys_sum if sum_phys is None else sum_phys + current_phys_sum
            total_phys_nodes += int(phys.shape[0])

        total_graphs += 1

    if sum_vec is None or total_nodes == 0:
        raise ValueError(f'Cannot compute train_mean_baseline.pt: empty node features for {model_name} fold {fold_idx}')

    mean_vec = sum_vec / total_nodes
    torch.save(mean_vec, baseline_path)

    mean_phys = None
    if sum_phys is not None and total_phys_nodes > 0:
        mean_phys = sum_phys / total_phys_nodes
        torch.save(mean_phys, phys_baseline_path)

    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(
            {
                'model_name': model_name,
                'fold_idx': fold_idx,
                'num_graphs': total_graphs,
                'num_esm_nodes': total_nodes,
                'num_phys_nodes': total_phys_nodes,
                'esm_feature_dim': int(mean_vec.numel()),
                'phys_feature_dim': int(mean_phys.numel()) if mean_phys is not None else 0,
                'esm_baseline_path': baseline_path,
                'phys_baseline_path': phys_baseline_path if mean_phys is not None else None,
            },
            f,
            indent=2,
        )

    print(f'Train ESM mean baseline saved to {baseline_path}')
    if mean_phys is not None:
        print(f'Train AAindex mean baseline saved to {phys_baseline_path}')
    return baseline_path


class Runner:
    def __init__(
        self,
        model,
        lr=1e-4,
        loss_type='bce',
        weight_decay=0.0,
        loss_kwargs=None,
        scheduler_type=None,
        scheduler_kwargs=None,
        grad_clip_norm=None,
        ema_decay=None,
    ):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.loss_type = str(loss_type).lower()
        self.weight_decay = float(weight_decay)
        self.grad_clip_norm = None if grad_clip_norm is None else float(grad_clip_norm)
        self.scheduler_type = None if scheduler_type in (None, '', 'none') else str(scheduler_type).lower()
        self.scheduler_kwargs = dict(scheduler_kwargs or {})
        self.ema_decay = None if ema_decay in (None, 0, 0.0, '0', '0.0', '') else float(ema_decay)
        print(
            'Run on device: %s | loss: %s | weight_decay: %.2e | scheduler: %s | grad_clip: %s | ema: %s'
            % (
                self.device,
                self.loss_type,
                self.weight_decay,
                self.scheduler_type or 'none',
                'none' if self.grad_clip_norm is None else f'{self.grad_clip_norm:.2f}',
                'none' if self.ema_decay is None else f'{self.ema_decay:.5f}',
            )
        )

        self.model = model.to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=self.weight_decay)
        self.criterion = _build_criterion(self.loss_type, self.device, loss_kwargs=loss_kwargs)
        self.ema = None if self.ema_decay is None else ExponentialMovingAverage(self.model, self.ema_decay)

        self.scheduler = None
        if self.scheduler_type is not None:
            if self.scheduler_type == 'plateau':
                self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                    self.optimizer,
                    mode=self.scheduler_kwargs.get('mode', 'min'),
                    factor=float(self.scheduler_kwargs.get('factor', 0.5)),
                    patience=int(self.scheduler_kwargs.get('patience', 10)),
                    min_lr=float(self.scheduler_kwargs.get('min_lr', 1e-6)),
                )
            elif self.scheduler_type == 'cosine':
                self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                    self.optimizer,
                    T_max=int(self.scheduler_kwargs.get('T_max', 50)),
                    eta_min=float(self.scheduler_kwargs.get('eta_min', 1e-6)),
                )
            else:
                raise ValueError(f'Unsupported scheduler_type: {scheduler_type}. Supported: {sorted(SUPPORTED_SCHEDULERS)}')

    def export_state_dict(self):
        if self.ema is not None:
            return self.ema.state_dict()
        return {
            key: value.detach().clone()
            for key, value in self.model.state_dict().items()
        }

    def step_scheduler(self, monitored_value=None):
        if self.scheduler is None:
            return
        if self.scheduler_type == 'plateau':
            if monitored_value is None:
                raise ValueError('plateau scheduler requires a monitored value.')
            self.scheduler.step(float(monitored_value))
        else:
            self.scheduler.step()

    def current_lr(self):
        return float(self.optimizer.param_groups[0]['lr'])

    def _forward_batch(self, batch, collect_features=False):
        if collect_features:
            try:
                outputs = self.model(batch, return_features=True)
            except TypeError:
                outputs = self.model(batch)
            if isinstance(outputs, (tuple, list)):
                logits = outputs[0]
                features = outputs[1] if len(outputs) > 1 else None
                return logits, features
            return outputs, None

        outputs = self.model(batch)
        if isinstance(outputs, (tuple, list)):
            return outputs[0], None
        return outputs, None

    def train(self, train_loader, collect_features=False):
        self.model.train()
        train_loss = 0
        outputs_list, labels_list = [], []
        features_list = [] if collect_features else None

        for batch in train_loader:
            batch = batch.to(self.device)
            self.optimizer.zero_grad()

            outputs, graph_features = self._forward_batch(batch, collect_features=collect_features)
            labels = batch.y

            loss = self.criterion(outputs, labels)
            loss.backward()
            if self.grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
            self.optimizer.step()
            if self.ema is not None:
                self.ema.update(self.model)

            train_loss += loss.item()

            probs = torch.sigmoid(outputs).detach().cpu().numpy()
            outputs_list.append(probs)
            labels_list.append(labels.detach().cpu().numpy())
            if collect_features and graph_features is not None:
                features_list.append(graph_features.detach().cpu().numpy())

        train_loss /= len(train_loader)
        outputs_list = np.vstack(outputs_list)
        labels_list = np.vstack(labels_list)
        feature_array = np.vstack(features_list) if collect_features and features_list else None

        return train_loss, outputs_list, labels_list, feature_array

    def val(self, val_loader, collect_features=False):
        self.model.eval()
        val_loss = 0
        outputs_list, labels_list = [], []
        features_list = [] if collect_features else None

        if self.ema is not None:
            self.ema.apply_shadow(self.model)
        try:
            with torch.no_grad():
                for batch in val_loader:
                    batch = batch.to(self.device)

                    outputs, graph_features = self._forward_batch(batch, collect_features=collect_features)
                    labels = batch.y

                    loss = self.criterion(outputs, labels)
                    val_loss += loss.item()

                    probs = torch.sigmoid(outputs).detach().cpu().numpy()
                    outputs_list.append(probs)
                    labels_list.append(labels.detach().cpu().numpy())
                    if collect_features and graph_features is not None:
                        features_list.append(graph_features.detach().cpu().numpy())
        finally:
            if self.ema is not None:
                self.ema.restore(self.model)

        val_loss /= len(val_loader)
        outputs_list = np.vstack(outputs_list)
        labels_list = np.vstack(labels_list)
        feature_array = np.vstack(features_list) if collect_features and features_list else None

        return val_loss, outputs_list, labels_list, feature_array



def train_pipeline(
    train_dataset,
    val_dataset,
    model,
    lr,
    model_name,
    fold_idx,
    stop_sign='valid',
    batch_size=32,
    save_pca=True,
    pca_interval=5,
    loss_type='bce',
    weight_decay=0.0,
    save_ig_baseline=True,
    ig_baseline_dir=None,
    loss_kwargs=None,
    scheduler_type=None,
    scheduler_kwargs=None,
    grad_clip_norm=None,
    ema_decay=None,
):
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, drop_last=False)

    ig_baseline_path = None
    if save_ig_baseline:
        ig_baseline_path = save_train_mean_baseline(
            train_dataset=train_dataset,
            model_name=model_name,
            fold_idx=fold_idx,
            save_root=ig_baseline_dir,
        )

    if loss_type == 'weighted_bce' and loss_kwargs is None:
        loss_kwargs = {'pos_weight': infer_pos_weight_from_dataset(train_dataset)}

    best_loss, best_idx = float('inf'), -1
    train_loss_list, val_loss_list = [], []
    total_epoch, patience = 300, 40
    counter = 0

    runner = Runner(
        model,
        lr,
        loss_type=loss_type,
        weight_decay=weight_decay,
        loss_kwargs=loss_kwargs,
        scheduler_type=scheduler_type,
        scheduler_kwargs=scheduler_kwargs,
        grad_clip_norm=grad_clip_norm,
        ema_decay=ema_decay,
    )

    save_dir = os.path.join(tmp_dir, model_name, f'fold_{fold_idx}', 'best_model.pth')
    ensure_dir(os.path.dirname(save_dir))
    pca_dir = os.path.join(pca_root_dir, model_name, f'fold_{fold_idx}')
    last_train_features = last_train_labels = None
    last_val_features = last_val_labels = None
    last_epoch = 0

    with tqdm(total=total_epoch, desc=f'Training {model_name} (Fold {fold_idx})') as pbar:
        for epoch in range(total_epoch):
            train_loss, train_outputs, train_labels, train_features = runner.train(
                train_loader,
                collect_features=save_pca,
            )
            train_loss_list.append(train_loss)

            val_loss, val_outputs, val_labels, val_features = runner.val(
                val_loader,
                collect_features=save_pca,
            )
            val_loss_list.append(val_loss)
            last_epoch = epoch + 1

            if save_pca:
                last_train_features, last_train_labels = train_features, train_labels
                last_val_features, last_val_labels = val_features, val_labels
                if pca_interval > 0 and (epoch + 1) % pca_interval == 0:
                    pca_path = os.path.join(pca_dir, f'epoch_{epoch + 1:03d}_train_val.png')
                    _save_train_val_pca(
                        train_features,
                        train_labels,
                        val_features,
                        val_labels,
                        pca_path,
                        f'{model_name} Fold {fold_idx} Epoch {epoch + 1}',
                    )

            runner.step_scheduler(val_loss)
            loss_to_monitor = train_loss if stop_sign == 'train' else val_loss

            if loss_to_monitor < best_loss:
                best_loss = loss_to_monitor
                best_idx = epoch
                torch.save(runner.export_state_dict(), save_dir)
                counter = 0
            else:
                counter += 1
                if counter > patience:
                    print(f'\nEarly stopping at epoch {epoch}. Best epoch: {best_idx}.')
                    break

            pbar.set_postfix(train_loss=f'{train_loss:.4f}', val_loss=f'{val_loss:.4f}', lr=f'{runner.current_lr():.2e}')
            pbar.update()

    if save_pca and last_train_features is not None and last_val_features is not None:
        final_pca_path = os.path.join(pca_dir, 'final_train_val.png')
        _save_train_val_pca(
            last_train_features,
            last_train_labels,
            last_val_features,
            last_val_labels,
            final_pca_path,
            f'{model_name} Fold {fold_idx} Final Epoch {last_epoch}',
        )
        print(f'PCA figures saved under {pca_dir}')

    print(f'[{model_name}] Best model is from epoch {best_idx} with {stop_sign} loss: {best_loss:.4f}')
    if ig_baseline_path is not None:
        print(f'[{model_name}] IG train mean baseline: {ig_baseline_path}')
    return save_dir



def predict_pipeline(test_dataset, model, model_name, fold_idx, batch_size=32, save_pca=True, loss_type='bce', loss_kwargs=None):
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    model_path = os.path.join(tmp_dir, model_name, f'fold_{fold_idx}', 'best_model.pth')

    print(f'Loading model weights from {model_path}')
    model.load_state_dict(_safe_torch_load(model_path, map_location=torch.device('cpu')))

    runner = Runner(model, loss_type=loss_type, loss_kwargs=loss_kwargs)
    test_loss, outputs, labels, test_features = runner.val(test_loader, collect_features=save_pca)

    save_path = os.path.join(result_dir, model_name, f'fold_{fold_idx}')
    ensure_dir(save_path)
    pkl_file = os.path.join(save_path, 'predictions.pkl')

    with open(pkl_file, 'wb') as fw:
        pickle.dump({'outputs': outputs, 'labels': labels, 'loss': test_loss}, fw)

    print(f'Prediction finished. Results saved to {pkl_file}')

    if save_pca and test_features is not None:
        test_pca_path = os.path.join(pca_root_dir, model_name, f'fold_{fold_idx}', 'test.png')
        _save_single_pca(
            test_features,
            labels,
            test_pca_path,
            f'{model_name} Fold {fold_idx} Test',
        )
        print(f'Test PCA saved to {test_pca_path}')

    try:
        auc = roc_auc_score(labels, outputs, average='macro')
        print(f'Test Macro-AUC: {auc:.4f}')
    except ValueError:
        print('AUC cannot be computed (maybe only one class present in y_true).')

    return pkl_file
