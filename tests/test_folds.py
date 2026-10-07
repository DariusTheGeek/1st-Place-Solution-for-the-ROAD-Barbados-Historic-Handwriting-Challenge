"""The fixed five-fold split and the tracked competition files."""
from common import data


def test_csvs_match_sha256sums():
    data.verify_csvs()


def test_fold_sizes_and_coverage():
    folds = data.folds()
    sizes = [sum(1 for f in folds.values() if f == k) for k in data.FOLDS]
    assert sizes == [820, 820, 820, 819, 819]
    assert set(folds) == {k for k, _ in data.train_rows()}


def test_fold_partitions_are_disjoint_and_ordered():
    order = [k for k, _ in data.train_rows()]
    seen = set()
    for f in data.FOLDS:
        held = data.fold_ids(f)
        assert held == [k for k in order if k in set(held)]  # Train.csv order
        assert not seen & set(held)
        seen |= set(held)
        assert set(data.training_ids(f)) == set(order) - set(held)
    assert len(seen) == 4098


def test_test_ids_are_not_training_ids():
    assert len(data.test_ids()) == 1374 and not set(data.test_ids()) & set(data.folds())


def test_parse_folds():
    assert data.parse_folds('0-4') == (0, 1, 2, 3, 4)
    assert data.parse_folds('3,1') == (1, 3)
