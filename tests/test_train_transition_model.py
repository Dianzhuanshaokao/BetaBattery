import numpy as np

from scripts.train_transition_model import split_transition_data


def test_training_respects_dataset_grouped_split(transition_arrays):
    train, validation = split_transition_data(transition_arrays, val_split=0.2, seed=42)

    assert set(np.unique(train["split"])) == {0}
    assert set(np.unique(validation["split"])) == {1}
    assert set(train["parent_trajectory_ids"]).isdisjoint(set(validation["parent_trajectory_ids"]))
