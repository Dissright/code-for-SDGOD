"""Apply the existing SET-HBS auxiliary loss to the stock GIFT detector."""

from collections import defaultdict

import sethbs  # Registers HBS from the Cauvis layers directory.
import torch
from mmdet.evaluation.functional import eval_map
from mmdet.evaluation.metrics.s_dgod_voc_metric import SDGODMetric
from mmdet.models.detectors.dino import DINO
from mmdet.registry import METRICS, MODELS


@MODELS.register_module()
class GIFTWithSETHBS(DINO):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Preserve the seed sequence for the shared detector's init_weights().
        with torch.random.fork_rng(devices=[]):
            self.hbs = MODELS.build(dict(
                type='HierarchicalBackgroundSmoothing', in_channels=256,
                strides=(4, 8, 16, 32), reduction=4))

    def loss(self, batch_inputs, batch_data_samples):
        features = self.extract_feat(batch_inputs)
        head_inputs = self.forward_transformer(features, batch_data_samples)
        losses = self.bbox_head.loss(
            **head_inputs, batch_data_samples=batch_data_samples)

        hbs_features = self.hbs.forward_from_samples(
            features, batch_data_samples, batch_inputs)
        hbs_head_inputs = self.forward_transformer(hbs_features, batch_data_samples)
        hbs_losses = self.bbox_head.loss(
            **hbs_head_inputs, batch_data_samples=batch_data_samples)
        losses.update({f'hbs_{key}': value for key, value in hbs_losses.items()})
        return losses


@METRICS.register_module()
class SETHBSTargetMetric(SDGODMetric):
    """Report target AP50 overall and in the two smallest existing size bins."""

    def compute_metrics(self, results):
        by_domain = defaultdict(list)
        for domain, annotation, detections in results:
            by_domain[domain].append((annotation, detections))
        if set(by_domain) != set(self.dataset_keys):
            raise ValueError(f'Expected {self.dataset_keys}, received {list(by_domain)}')

        metrics = super().compute_metrics(results)
        bins = ((32, 48), (48, 64))
        for domain in self.dataset_keys:
            annotations, detections = zip(*by_domain[domain])
            bin_aps, _ = eval_map(
                detections, annotations, scale_ranges=list(bins), iou_thr=0.5,
                eval_mode=self.eval_mode, use_legacy_coordinate=True, logger='silent')
            for (lower, upper), ap in zip(bins, bin_aps):
                metrics[f'{domain}_AP50_{lower}-{upper}'] = float(ap)
        for lower, upper in bins:
            suffix = f'AP50_{lower}-{upper}'
            metrics[f'mPC_{suffix}'] = sum(
                metrics[f'{domain}_{suffix}'] for domain in self.dataset_keys
            ) / len(self.dataset_keys)
        return metrics
