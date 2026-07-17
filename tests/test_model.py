"""model.py imports without the torch stack (lazy imports) and gates on weights."""

import model


def test_is_ready_false_without_weights():
    # A fresh checkout ships no trained weights, only weights/.gitkeep.
    assert model.is_ready() is False


def test_predict_raises_a_clear_error_when_no_weights():
    import pytest

    with pytest.raises(FileNotFoundError, match="Model weights not found"):
        model.load_model()
