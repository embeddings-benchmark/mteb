import pytest

from mteb._ranking import rank_documents


def test_rank_documents_validates_top_k():
    scores = [("d1", 0.5), ("d2", 1.0)]
    assert rank_documents(scores, top_k=1) == [("d2", 1.0)]
    assert rank_documents(scores, top_k=0) == []
    for bad in (-1, True):
        with pytest.raises(ValueError, match="top_k"):
            rank_documents(scores, top_k=bad)
