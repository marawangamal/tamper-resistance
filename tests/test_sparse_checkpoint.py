import pytest

from trainers.tr_sparse_checkpoint import parse_checkpoint_steps


def test_parse_checkpoint_steps():
    assert parse_checkpoint_steps("5, 10,50,100") == {5, 10, 50, 100}
    assert parse_checkpoint_steps([5, 10]) == {5, 10}
    with pytest.raises(ValueError):
        parse_checkpoint_steps("0")
