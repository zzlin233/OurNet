"""Pixel metrics using the released inference head-fusion rule."""
import numpy as np


def binary_scores(matrix):
    tp, fp, fn = int(matrix[1, 1]), int(matrix[0, 1]), int(matrix[1, 0])
    def ratio(n, d):
        return 100.0 * n / d if d else None
    return {'precision': ratio(tp, tp + fp), 'recall': ratio(tp, tp + fn),
            'f1': ratio(2 * tp, 2 * tp + fp + fn), 'iou': ratio(tp, tp + fp + fn)}


class RoadMetrics:
    """Accumulate all pixels before calculating percentages; rows are truth."""
    def __init__(self, num_classes):
        self.num_classes = num_classes
        self.classes = np.zeros((num_classes, num_classes), dtype=np.int64)
        self.complete = np.zeros((2, 2), dtype=np.int64)

    def update(self, prediction, target):
        classes = prediction['roadocc_masks'].detach().argmax(1).cpu().numpy()
        head = prediction['roadwo_masks'].detach()[:, 0].cpu().numpy() >= .5
        truth = target.detach()[:, 0].cpu().numpy().astype(np.int64)
        if classes.shape != truth.shape or head.shape != truth.shape:
            raise ValueError('Predictions and labels must have matching shapes')
        if truth.min() < 0 or truth.max() >= self.num_classes:
            raise ValueError('Label outside the configured class range')
        self.classes += np.bincount((truth * self.num_classes + classes).ravel(),
                                   minlength=self.num_classes ** 2).reshape(self.classes.shape)
        complete = (classes > 0) | head
        self.complete += np.bincount(((truth > 0).astype(np.int64) * 2 + complete).ravel(),
                                    minlength=4).reshape(2, 2)

    def _group(self, selected):
        foreground = np.isin(np.arange(self.num_classes), selected)
        result = np.zeros((2, 2), dtype=np.int64)
        for i in range(self.num_classes):
            for j in range(self.num_classes):
                result[int(foreground[i]), int(foreground[j])] += self.classes[i, j]
        return result

    def compute(self):
        groups = {'visible': self._group([1]),
                  'occluded': self._group(range(2, self.num_classes)),
                  'complete': self.complete}
        if self.num_classes == 5:
            groups.update({name: self._group([i]) for i, name in
                           [(2, 'tree_occluded'), (3, 'building_occluded'), (4, 'other_occluded')]})
        return {f'{group}/{key}': value for group, matrix in groups.items()
                for key, value in binary_scores(matrix).items()}
