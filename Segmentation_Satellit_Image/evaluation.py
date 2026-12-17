"""Evaluation of the segmentation model, based on one confusion matrix."""
import numpy as np

# Class ids as stored in the masks. Same order as in the Streamlit apps.
CLASS_NAMES = ["unlabeled", "freespace", "water", "building", "tree"]


def confusion_from_labels(y_true, y_pred, n_classes=len(CLASS_NAMES)):
    """Rows = true class, columns = predicted class."""
    index = n_classes * np.asarray(y_true).ravel().astype(int) + np.asarray(y_pred).ravel().astype(int)
    return np.bincount(index, minlength=n_classes**2).reshape(n_classes, n_classes)


def evaluate_generator(model, generator, steps):
    """Add up the confusion matrix over all validation batches, not only one."""
    confusion = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.int64)
    for _ in range(steps):
        images, masks = next(generator)
        predictions = model.predict(images, verbose=0)
        confusion += confusion_from_labels(np.argmax(masks, axis=3), np.argmax(predictions, axis=3))
    return confusion


def _divide(a, b):
    """Division that gives NaN when a class does not occur."""
    return np.divide(a, b, out=np.full(len(a), np.nan), where=b > 0)


def metrics_per_class(confusion):
    """Return rows: class, share of pixels, precision, recall, F1, IoU."""
    confusion = confusion.astype(float)
    hit, true, pred = np.diag(confusion), confusion.sum(axis=1), confusion.sum(axis=0)
    columns = [
        true / confusion.sum(),
        _divide(hit, pred),
        _divide(hit, true),
        _divide(2 * hit, true + pred),
        _divide(hit, true + pred - hit),
    ]
    return [[name, *(float(c[i]) for c in columns)] for i, name in enumerate(CLASS_NAMES)]


def normalized(confusion):
    """Each row adds up to 1 (share of the true class)."""
    rows = confusion.sum(axis=1, keepdims=True)
    return np.divide(confusion, rows, out=np.zeros(confusion.shape), where=rows > 0)
