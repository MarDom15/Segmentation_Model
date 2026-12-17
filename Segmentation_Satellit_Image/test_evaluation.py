import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, jaccard_score, precision_score, recall_score

from evaluation import CLASS_NAMES, confusion_from_labels, evaluate_generator, metrics_per_class, normalized


def sample():
    rng = np.random.default_rng(0)
    y_true = rng.choice(5, size=(4, 32, 32), p=[0.05, 0.6, 0.1, 0.02, 0.23])
    noise = rng.integers(0, 5, size=y_true.shape)
    return y_true, np.where(rng.random(y_true.shape) < 0.8, y_true, noise)


def test_same_results_as_sklearn():
    t, p = sample()
    cm = confusion_from_labels(t, p)
    t, p = t.ravel(), p.ravel()
    assert (cm == confusion_matrix(t, p)).all()
    table = np.array([row[1:] for row in metrics_per_class(cm)])
    expected = [np.bincount(t) / t.size] + [
        f(t, p, average=None) for f in (precision_score, recall_score, f1_score, jaccard_score)
    ]
    assert np.allclose(table, np.array(expected).T)
    assert np.allclose(normalized(cm).sum(axis=1), 1)


def test_class_names_match_the_apps():
    assert CLASS_NAMES == ["unlabeled", "freespace", "water", "building", "tree"]


def test_all_batches_are_counted():
    t, p = sample()
    eye = np.eye(5)

    class Model:
        def predict(self, images, verbose=0):
            return eye[images]

    batches = iter([(p[:2], eye[t[:2]]), (p[2:], eye[t[2:]])])
    assert (evaluate_generator(Model(), batches, 2) == confusion_from_labels(t, p)).all()


def test_missing_class_gives_nan_instead_of_an_error():
    rows = metrics_per_class(confusion_from_labels([0, 1], [0, 1]))
    assert np.isnan(rows[3][-1])
