from __future__ import annotations

# import os
# import numpy as np
# from torch.utils.tensorboard import SummaryWriter

# from mmengine.hooks import Hook
# from mmengine.registry import HOOKS


# def _to_numpy(x):
#     try:
#         import torch
#         if torch.is_tensor(x):
#             return x.detach().cpu().numpy()
#     except Exception:
#         pass
#     if isinstance(x, np.ndarray):
#         return x
#     try:
#         return np.asarray(x)
#     except Exception:
#         return None


# @HOOKS.register_module()
# class SegMetricHook(Hook):
#     """A Hook to compute confusion matrix, per-class IoU and mIoU and
#     log them to TensorBoard during validation.

#     Notes:
#     - Add this module to `custom_imports` in config so it is imported before
#       hooks are constructed. Example: `custom_imports = dict(imports=['tools.hooks.seg_metric_hook'])`.
#     - In config add a `custom_hooks` entry: `dict(type='SegMetricHook', num_classes=20, ignore_index=19)`.
#     - If `log_dir` is None the hook will use `runner.work_dir + '/tensorboard'`.
#     """

#     def __init__(self,
#                  num_classes: int,
#                  log_dir: str | None = None,
#                  ignore_index: int = 255,
#                  by_epoch: bool = False):
#         self.num_classes = int(num_classes)
#         self.log_dir = log_dir
#         self.ignore_index = int(ignore_index)
#         self.by_epoch = bool(by_epoch)
#         self.writer: SummaryWriter | None = None
#         self.confusion: np.ndarray | None = None

#     def before_val_epoch(self, runner, *args, **kwargs) -> None:
#         self.confusion = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)
#         if self.writer is None:
#             log_dir = self.log_dir or os.path.join(runner.work_dir, 'tensorboard')
#             os.makedirs(log_dir, exist_ok=True)
#             self.writer = SummaryWriter(log_dir)

#     def after_val_iter(self, runner, *args, **kwargs) -> None:
#         # Try to extract preds and gts from runner.outputs (common keys)
#         outputs = getattr(runner, 'outputs', None)
#         preds = None
#         gts = None

#         if isinstance(outputs, dict):
#             # common prediction keys
#             for k in ('preds', 'pred', 'seg_preds', 'pred_sem_seg', 'pred_semantic', 'seg_logit', 'seg_logits'):
#                 if k in outputs:
#                     preds = outputs[k]
#                     break
#             for k in ('gt_semantic_seg', 'gt_seg', 'gt_labels', 'gt_sem_seg'):
#                 if k in outputs:
#                     gts = outputs[k]
#                     break

#         # Fallbacks: try runner.data_batch
#         if gts is None and hasattr(runner, 'data_batch'):
#             db = runner.data_batch
#             if isinstance(db, dict):
#                 for k in ('gt_semantic_seg', 'gt_seg', 'semantic', 'labels'):
#                     if k in db:
#                         gts = db[k]
#                         break

#         # If still missing, give up on this iter (can't extract labels)
#         if preds is None or gts is None:
#             return

#         preds_np = _to_numpy(preds)
#         gts_np = _to_numpy(gts)
#         if preds_np is None or gts_np is None:
#             return

#         preds_flat = preds_np.reshape(-1)
#         gts_flat = gts_np.reshape(-1)

#         mask = (gts_flat != self.ignore_index)
#         preds_flat = preds_flat[mask].astype(np.int64)
#         gts_flat = gts_flat[mask].astype(np.int64)

#         if preds_flat.size == 0:
#             return

#         idx = preds_flat * self.num_classes + gts_flat
#         counts = np.bincount(idx, minlength=self.num_classes * self.num_classes)
#         self.confusion += counts.reshape((self.num_classes, self.num_classes))

#     def after_val_epoch(self, runner, *args, **kwargs) -> None:
#         if self.confusion is None:
#             return
#         inter = np.diag(self.confusion).astype(np.float64)
#         gt_set = self.confusion.sum(axis=1).astype(np.float64)
#         pred_set = self.confusion.sum(axis=0).astype(np.float64)
#         union = gt_set + pred_set - inter
#         iou = inter / (union + 1e-10)
#         valid = gt_set > 0
#         miou = float(np.nanmean(iou[valid])) if valid.any() else 0.0

#         step = runner.iter if not self.by_epoch else runner.epoch
#         if self.writer is not None:
#             self.writer.add_scalar('val/mIoU', miou, step)
#             for i, v in enumerate(iou):
#                 self.writer.add_scalar(f'val/IoU/class_{i}', float(v) if valid[i] else float('nan'), step)
#             self.writer.flush()

#         # Add to runner log so `save_best='miou'` in checkpoint hook can work
#         try:
#             runner.log_buffer.output['miou'] = miou
#             runner.log_buffer.output['val_mIoU'] = miou
#         except Exception:
#             pass

#         # Also log other common scalar metrics (if present) such as acc / acc_cls
#         try:
#             lb = getattr(runner, 'log_buffer', None)
#             if lb is not None:
#                 out = getattr(lb, 'output', {})
#             else:
#                 out = {}
#             # prefer values from log_buffer.output, fallback to runner.outputs
#             metrics = {}
#             for name in ('acc', 'acc_cls', 'miou'):
#                 if name in out:
#                     metrics[name] = out[name]
#                 elif isinstance(outputs, dict) and name in outputs:
#                     metrics[name] = outputs[name]

#             for name, val in metrics.items():
#                 try:
#                     v = float(val)
#                 except Exception:
#                     # if it's an array or nested, try to convert to scalar
#                     try:
#                         v = float(np.asarray(val).item())
#                     except Exception:
#                         continue
#                 self.writer.add_scalar(f'val/{name}', v, step)
#             if metrics:
#                 self.writer.flush()
#         except Exception:
#             pass

#     def after_run(self, runner, *args, **kwargs) -> None:
#         if self.writer is not None:
#             try:
#                 self.writer.close()
#             except Exception:
#                 pass
from __future__ import annotations

import os
import numpy as np
from torch.utils.tensorboard import SummaryWriter

from mmengine.hooks import Hook
from mmengine.registry import HOOKS


@HOOKS.register_module()
class SegMetricHook(Hook):
    """将验证阶段的评估指标（mIoU / acc / acc_cls / 各类 IoU）写入 TensorBoard。

    MMEngine 的 ValLoop 在验证结束后会将 evaluator 计算的 metrics dict
    作为 ``metrics`` 参数传给 ``after_val_epoch``，本 Hook 直接使用它。
    """

    def __init__(self,
                 num_classes: int,
                 log_dir: str | None = None,
                 ignore_index: int = 255,
                 by_epoch: bool = False):
        self.num_classes = int(num_classes)
        self.log_dir = log_dir
        self.ignore_index = int(ignore_index)
        self.by_epoch = bool(by_epoch)
        self.writer: SummaryWriter | None = None

    def _get_writer(self, runner) -> SummaryWriter:
        if self.writer is None:
            log_dir = self.log_dir or os.path.join(
                runner.work_dir, 'tensorboard')
            os.makedirs(log_dir, exist_ok=True)
            self.writer = SummaryWriter(log_dir)
        return self.writer

    def after_val_epoch(self, runner, metrics=None, **kwargs) -> None:
        """关键修复：显式接收 metrics 参数。"""
        if not metrics:
            return

        writer = self._get_writer(runner)
        step = runner.iter if not self.by_epoch else runner.epoch

        logged = 0
        for name, val in metrics.items():
            try:
                v = float(val)
            except (TypeError, ValueError):
                try:
                    v = float(np.asarray(val).item())
                except Exception:
                    continue
            writer.add_scalar(f'val/{name}', v, step)
            logged += 1

        writer.flush()
        runner.logger.info(
            f'[SegMetricHook] Logged {logged} metrics to TensorBoard '
            f'at step {step}.')

    def after_run(self, runner, *args, **kwargs) -> None:
        if self.writer is not None:
            try:
                self.writer.close()
            except Exception:
                pass
