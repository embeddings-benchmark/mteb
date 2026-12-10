"""Tests for the similarity primitives in ``mteb.similarity_functions``.

Relevance scores must be computed in float32 even when the encoder returns
low-precision (float16/bfloat16) embeddings, so that reduced precision does not
collapse distinct scores into spurious ties.
"""

from __future__ import annotations

from types import ModuleType

import numpy as np
import pytest
import torch
from packaging.version import Version

from mteb.models.abs_encoder import AbsEncoder
from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.models.sentence_transformer_wrapper import SentenceTransformerEncoderWrapper
from mteb.similarity_functions import (
    _convert_to_tensor,
    _max_sim_ragged_core,
    _token_budget_chunks,
    cos_sim,
    dot_score,
    euclidean_sim,
    manhattan_sim,
    max_sim,
    pairwise_cos_sim,
    pairwise_dot_score,
    pairwise_euclidean_sim,
    pairwise_manhattan_sim,
    pairwise_max_sim,
    similarity,
)
from tests.mock_models import MockSentenceTransformer

LOW_PRECISION_DTYPES = [torch.float16, torch.bfloat16]


@pytest.fixture
def embeddings() -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    a = torch.randn(4, 32)
    b = torch.randn(50, 32)
    return a, b


@pytest.mark.parametrize("fn", [cos_sim, dot_score])
@pytest.mark.parametrize("dtype", LOW_PRECISION_DTYPES)
def test_scores_are_float32_for_low_precision_inputs(fn, dtype, embeddings):
    """Low-precision embeddings must still yield float32 scores (HPS)."""
    a, b = embeddings
    scores = fn(a.to(dtype), b.to(dtype))
    assert scores.dtype == torch.float32


@pytest.mark.parametrize("fn", [pairwise_cos_sim, pairwise_dot_score])
@pytest.mark.parametrize("dtype", LOW_PRECISION_DTYPES)
def test_pairwise_scores_are_float32_for_low_precision_inputs(fn, dtype):
    torch.manual_seed(0)
    a = torch.randn(16, 32).to(dtype)
    b = torch.randn(16, 32).to(dtype)
    scores = torch.as_tensor(fn(a, b))
    assert scores.dtype == torch.float32


@pytest.mark.parametrize("dtype", LOW_PRECISION_DTYPES)
def test_hps_collapses_spurious_ties(dtype, embeddings):
    """Upcasting the scoring step recovers the tie structure of float32.

    A naive low-precision matmul buckets scores coarsely and produces spurious
    ties; HPS (upcast-then-score) should recover essentially all of the unique
    scores that full float32 scoring produces.
    """
    if Version(torch.__version__) <= Version("2.5.0"):
        pytest.xfail('Torch will raise "clamp_min_scalar_cpu" not implemented for Half')

    a, b = embeddings
    reference = cos_sim(a, b)  # float32 reference
    hps = cos_sim(a.to(dtype), b.to(dtype))  # low-precision inputs, HPS scoring

    # Naive low-precision scoring (no upcast) for comparison.
    a_norm = torch.nn.functional.normalize(a.to(dtype), p=2, dim=1)
    b_norm = torch.nn.functional.normalize(b.to(dtype), p=2, dim=1)
    naive = a_norm @ b_norm.transpose(0, 1)

    n_ref = torch.unique(reference).numel()
    n_hps = torch.unique(hps).numel()
    n_naive = torch.unique(naive).numel()

    assert n_naive < n_ref, "expected the naive low-precision matmul to create ties"
    assert n_hps >= n_naive, "HPS must not introduce more ties than naive scoring"
    # HPS recovers the vast majority of the distinct float32 scores.
    assert n_hps >= n_ref - 1


@pytest.mark.parametrize("fn", [cos_sim, dot_score])
def test_float32_inputs_are_unchanged(fn, embeddings):
    """HPS is a no-op for embeddings that are already float32."""
    a, b = embeddings
    assert fn(a, b).dtype == torch.float32


@pytest.mark.parametrize("fn", [cos_sim, dot_score])
def test_numpy_inputs_still_supported(fn, embeddings):
    a, b = embeddings
    scores = fn(a.numpy().astype(np.float32), b.numpy().astype(np.float32))
    assert torch.as_tensor(scores).dtype == torch.float32


@pytest.mark.parametrize(
    "fn",
    [
        cos_sim,
        pairwise_cos_sim,
        dot_score,
        pairwise_dot_score,
        euclidean_sim,
        pairwise_euclidean_sim,
        manhattan_sim,
        pairwise_manhattan_sim,
        max_sim,
        pairwise_max_sim,
        similarity,
    ],
)
@pytest.mark.parametrize(
    ("dtype", "value"),
    [pytest.param(np.int8, -100, id="int8"), pytest.param(np.uint8, 200, id="uint8")],
)
def test_integer_tensor_scores_match_numpy_and_float32(fn, dtype, value, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    # These values exceed the 8-bit range when multiplied or subtracted.
    a = np.array([[value, 0, 9], [4, 18, 1]], dtype=dtype)
    b = np.array([[64, 25, 100], [93, 3, 2]], dtype=dtype)
    if fn in {max_sim, pairwise_max_sim}:
        a, b = a[None, ...], b[None, ...]  # Batch of one multi-token embedding.

    a_tensor, b_tensor = torch.from_numpy(a), torch.from_numpy(b)
    expected = fn(a_tensor.float(), b_tensor.float())
    torch.testing.assert_close(fn(a, b), expected, rtol=0, atol=0)
    torch.testing.assert_close(fn(a_tensor, b_tensor), expected, rtol=0, atol=0)


def test_convert_to_tensor_preserves_float64_by_default():
    a = torch.tensor([[1.0 + 2**-30, 2.0]], dtype=torch.float64)

    torch.testing.assert_close(_convert_to_tensor(a, dtype=None), a, rtol=0, atol=0)


def test_convert_to_tensor_respects_explicit_dtype():
    a = torch.tensor([127, -128], dtype=torch.int8)

    torch.testing.assert_close(
        _convert_to_tensor(a, dtype=torch.float64), a.double(), rtol=0, atol=0
    )


def _ragged(
    widths: list[int], dim: int = 16, *, non_negative: bool = False
) -> list[torch.Tensor]:
    vectors = [
        torch.nn.functional.normalize(torch.randn(w, dim), dim=-1) for w in widths
    ]
    return [v.abs() for v in vectors] if non_negative else vectors


def test_max_sim_ragged_matches_padded():
    torch.manual_seed(0)
    # zero padding clips negative similarities to 0, so use non-negative embeddings
    queries = _ragged([3, 5, 2, 40], non_negative=True)
    documents = _ragged([7, 4, 9, 6, 5], non_negative=True)
    padded = max_sim(
        torch.nn.utils.rnn.pad_sequence(queries, batch_first=True),
        torch.nn.utils.rnn.pad_sequence(documents, batch_first=True),
    )
    expected = torch.stack(
        [
            torch.stack([(q @ d.T).max(-1).values.sum() for d in documents])
            for q in queries
        ]
    )
    torch.testing.assert_close(max_sim(queries, documents), padded)
    torch.testing.assert_close(padded, expected)


def _unpadded_max_sim(
    queries: list[torch.Tensor], documents: list[torch.Tensor]
) -> torch.Tensor:
    """MaxSim of every query-document pair, scored one pair at a time so nothing is padded."""
    return torch.stack(
        [
            torch.stack([(q @ d.T).max(-1).values.sum() for d in documents])
            for q in queries
        ]
    )


def test_max_sim_ragged_grouped_matches_unpadded():
    """Scoring in length groups agrees with scoring each pair unpadded, also over several groups."""
    torch.manual_seed(0)
    queries = _ragged([2, 3, 2, 60, 3, 2])
    documents = _ragged([5, 8, 4, 30, 6])
    expected = _unpadded_max_sim(queries, documents)
    for max_chunk_tokens in (64, 10_000):
        scores = _max_sim_ragged_core(
            queries, documents, torch.device("cpu"), max_chunk_tokens=max_chunk_tokens
        )
        torch.testing.assert_close(scores, expected)


def test_token_budget_chunks_respect_budget():
    widths = [2, 3, 2, 60, 3, 2, 9]
    chunks = _token_budget_chunks(widths, max_tokens=20)

    assert sorted(i for chunk in chunks for i in chunk) == list(range(len(widths)))
    for chunk in chunks:
        padded_tokens = len(chunk) * max(widths[i] for i in chunk)
        assert len(chunk) == 1 or padded_tokens <= 20
    # the 60 token input exceeds the budget and sits in a group of its own
    assert [3] in chunks


def test_max_sim_ragged_accepts_tensor_and_list():
    torch.manual_seed(0)
    queries = torch.randn(3, 5, 16)
    documents = _ragged([7, 4, 9])
    scores = max_sim(queries, documents)
    expected = max_sim(list(queries), documents)
    assert scores.shape == (3, 3)
    torch.testing.assert_close(scores, expected)


@pytest.mark.parametrize(
    "document_widths",
    [
        pytest.param([2, 6], id="padded"),
        pytest.param([1, 1, 1, 20], id="grouped"),
    ],
)
def test_max_sim_ragged_ignores_padded_document_tokens(document_widths: list[int]):
    # All real similarities are -4; zero-padded document tokens must never win the max.
    queries = [torch.ones(3, 4)]
    documents = [-torch.ones(width, 4) for width in document_widths]
    expected = torch.full((1, len(document_widths)), -12.0)

    torch.testing.assert_close(max_sim(queries, documents), expected)


@pytest.fixture
def st_util() -> ModuleType:
    """`sentence_transformers.util`, skipped if it has no `maxsim` (needs sentence-transformers>=6)."""
    from sentence_transformers import util

    if not hasattr(util, "maxsim"):
        pytest.skip("sentence-transformers has no maxsim (requires >=6.0.0)")
    return util


MAX_SIM_WIDTHS = [
    pytest.param([3, 5, 2, 7], [6, 4, 9, 5, 8], id="mixed"),
    pytest.param([4, 4, 4], [6, 6], id="uniform"),
    pytest.param([2, 3, 2, 60, 3], [5, 8, 4, 30, 6, 5], id="skewed"),
]


@pytest.mark.parametrize(("query_widths", "document_widths"), MAX_SIM_WIDTHS)
def test_max_sim_matches_sentence_transformers(
    st_util: ModuleType, query_widths: list[int], document_widths: list[int]
):
    torch.manual_seed(0)
    # sentence-transformers masks padding while we zero-pad, so use non-negative embeddings
    queries = _ragged(query_widths, non_negative=True)
    documents = _ragged(document_widths, non_negative=True)

    expected = st_util.maxsim(queries, documents)
    torch.testing.assert_close(max_sim(queries, documents), expected)
    torch.testing.assert_close(
        max_sim(
            torch.nn.utils.rnn.pad_sequence(queries, batch_first=True),
            torch.nn.utils.rnn.pad_sequence(documents, batch_first=True),
        ),
        expected,
    )


def test_max_sim_grouped_matches_sentence_transformers(st_util: ModuleType):
    """With a tiny budget the length-grouped path splits queries and documents into groups."""
    torch.manual_seed(0)
    queries = _ragged([2, 3, 2, 60, 3, 2], non_negative=True)
    documents = _ragged([5, 8, 4, 30, 6], non_negative=True)

    torch.testing.assert_close(
        _max_sim_ragged_core(
            queries, documents, torch.device("cpu"), max_chunk_tokens=64
        ),
        st_util.maxsim(queries, documents),
    )


def test_pairwise_max_sim_matches_sentence_transformers(st_util: ModuleType):
    torch.manual_seed(0)
    queries = _ragged([3, 5, 2, 7], non_negative=True)
    documents = _ragged([6, 4, 9, 5], non_negative=True)

    torch.testing.assert_close(
        pairwise_max_sim(queries, documents),
        st_util.maxsim_pairwise(queries, documents),
    )


@pytest.mark.parametrize(
    ("similarity_fn", "pairwise_similarity_fn", "expected", "pairwise_expected"),
    [
        pytest.param(
            cos_sim,
            pairwise_cos_sim,
            [[1.0, 0.0], [0.0, 1.0]],
            [1.0, 1.0],
            id="cosine",
        ),
        pytest.param(
            dot_score,
            pairwise_dot_score,
            [[3.0, 0.0], [0.0, 8.0]],
            [3.0, 8.0],
            id="dot",
        ),
        pytest.param(
            euclidean_sim,
            pairwise_euclidean_sim,
            [[-2.0, -(17.0**0.5)], [-(13.0**0.5), -2.0]],
            [-2.0, -2.0],
            id="euclidean",
        ),
        pytest.param(
            manhattan_sim,
            pairwise_manhattan_sim,
            [[-2.0, -5.0], [-5.0, -2.0]],
            [-2.0, -2.0],
            id="manhattan",
        ),
    ],
)
def test_similarity_values(
    similarity_fn, pairwise_similarity_fn, expected, pairwise_expected
):
    a = [[1.0, 0.0], [0.0, 2.0]]
    b = [[3.0, 0.0], [0.0, 4.0]]

    torch.testing.assert_close(similarity_fn(a, b), torch.tensor(expected))
    torch.testing.assert_close(
        pairwise_similarity_fn(a, b), torch.tensor(pairwise_expected)
    )


def test_max_sim_values():
    # query tokens (1, 0) and (0, 1); document tokens (2, 0), (0, 3), (-1, -1)
    query = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    document = torch.tensor([[2.0, 0.0], [0.0, 3.0], [-1.0, -1.0]])
    # each query token takes its best document token: 2 + 3
    torch.testing.assert_close(max_sim(query, document), torch.tensor([[5.0]]))
    torch.testing.assert_close(
        pairwise_max_sim([query], [document]), torch.tensor([5.0])
    )


@pytest.mark.parametrize(
    ("ours", "st_similarity_fn"),
    [
        (cos_sim, lambda util: util.cos_sim),
        (dot_score, lambda util: util.dot_score),
        (euclidean_sim, lambda util: util.euclidean_sim),
        (manhattan_sim, lambda util: util.manhattan_sim),
    ],
)
def test_similarity_matches_sentence_transformers(
    st_util: ModuleType,
    ours,
    st_similarity_fn,
    embeddings: tuple[torch.Tensor, torch.Tensor],
):
    a, b = embeddings
    expected = st_similarity_fn(st_util)

    torch.testing.assert_close(torch.as_tensor(ours(a, b)), expected(a, b))
    # numpy inputs go through the same conversion
    torch.testing.assert_close(
        torch.as_tensor(ours(a.numpy(), b.numpy())), expected(a.numpy(), b.numpy())
    )


@pytest.mark.parametrize(
    ("ours", "st_similarity_fn"),
    [
        (pairwise_cos_sim, lambda util: util.pairwise_cos_sim),
        (pairwise_dot_score, lambda util: util.pairwise_dot_score),
        (pairwise_euclidean_sim, lambda util: util.pairwise_euclidean_sim),
        (pairwise_manhattan_sim, lambda util: util.pairwise_manhattan_sim),
    ],
)
def test_pairwise_similarity_matches_sentence_transformers(
    st_util: ModuleType,
    ours,
    st_similarity_fn,
    embeddings: tuple[torch.Tensor, torch.Tensor],
):
    a, b = embeddings
    b = b[: len(a)]  # one partner per row of `a`
    expected = st_similarity_fn(st_util)

    torch.testing.assert_close(torch.as_tensor(ours(a, b)), expected(a, b))
    torch.testing.assert_close(
        torch.as_tensor(ours(a.numpy(), b.numpy())), expected(a.numpy(), b.numpy())
    )


class _DtypeRecordingModel:
    """Stands in for a sentence-transformers model and records the dtypes it is asked to score."""

    def __init__(self) -> None:
        self.dtypes: list[torch.dtype] = []

    def _record(self, a, b) -> torch.Tensor:
        a, b = torch.as_tensor(a), torch.as_tensor(b)
        self.dtypes += [a.dtype, b.dtype]
        return a @ b.T

    def similarity(self, a, b) -> torch.Tensor:
        return self._record(a, b)

    def similarity_pairwise(self, a, b) -> torch.Tensor:
        return self._record(a, b)


@pytest.mark.parametrize("dtype", LOW_PRECISION_DTYPES)
@pytest.mark.parametrize("as_numpy", [False, True])
def test_st_wrapper_similarity_upcasts_before_delegating(dtype, as_numpy):
    """sentence-transformers < 6 scores in the embedding dtype, so the wrapper must upcast first."""
    if as_numpy and dtype == torch.bfloat16:
        pytest.skip("numpy has no bfloat16")
    wrapper = object.__new__(SentenceTransformerEncoderWrapper)
    wrapper.model = _DtypeRecordingModel()
    a = torch.randn(4, 8).to(dtype)
    b = torch.randn(6, 8).to(dtype)
    if as_numpy:
        a, b = a.numpy(), b.numpy()

    wrapper.similarity(a, b)

    assert wrapper.model.dtypes == [torch.float32, torch.float32]


@pytest.mark.parametrize(
    ("similarity_fn_name", "expected"),
    [("euclidean", [-5.0, 0.0]), ("manhattan", [-7.0, 0.0])],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_st_wrapper_similarity_pairwise_uses_model_similarity_fn(
    similarity_fn_name, expected, dtype
):
    """A sentence-transformers model scored with e.g. euclidean must work for pairwise tasks (STS, pair classification)."""
    st_model = MockSentenceTransformer()
    st_model.similarity_fn_name = similarity_fn_name
    wrapper = SentenceTransformerEncoderWrapper(st_model)
    a = torch.tensor([[0.0, 0.0], [1.0, 1.0]], dtype=dtype)
    b = torch.tensor([[3.0, 4.0], [1.0, 1.0]], dtype=dtype)

    scores = torch.as_tensor(wrapper.similarity_pairwise(a, b))

    assert scores.dtype == torch.float32
    torch.testing.assert_close(scores, torch.tensor(expected))


def test_st_wrapper_similarity_keeps_float64():
    wrapper = SentenceTransformerEncoderWrapper(MockSentenceTransformer())
    a = np.ones((2, 3), dtype=np.float64)

    assert wrapper.similarity(a, a).dtype == torch.float64


@pytest.mark.parametrize(
    "similarity_fn_name", ["cosine", "dot", "euclidean", "manhattan"]
)
@pytest.mark.parametrize("dtype", [np.int8, np.uint8])
def test_st_wrapper_integer_similarity_matches_float32(similarity_fn_name, dtype):
    st_model = MockSentenceTransformer()
    st_model.similarity_fn_name = similarity_fn_name
    wrapper = SentenceTransformerEncoderWrapper(st_model)
    # values that overflow or underflow in 8 bits
    a = np.array([[100, 10, 9], [4, 18, 1]], dtype=dtype)
    b = np.array([[28, 20, 100], [93, 3, 0]], dtype=dtype)

    a_float, b_float = a.astype(np.float32), b.astype(np.float32)

    torch.testing.assert_close(
        wrapper.similarity(a, b), st_model.similarity(a_float, b_float)
    )
    torch.testing.assert_close(
        wrapper.similarity_pairwise(a, b),
        st_model.similarity_pairwise(a_float, b_float),
    )


class _DelegatingEncoder(AbsEncoder):
    def __init__(self, similarity_fn_name: ScoringFunction | None = None):
        self.mteb_model_meta = ModelMeta.create_empty(
            overwrites={"similarity_fn_name": similarity_fn_name}
        )

    def encode(self, *args: object, **kwargs: object) -> None:
        raise NotImplementedError


@pytest.mark.parametrize("dtype", LOW_PRECISION_DTYPES)
def test_abs_encoder_delegated_similarity_upcasts(dtype):
    """Without a `similarity_fn_name`, AbsEncoder delegates to the model and must upcast first."""
    encoder = _DelegatingEncoder()
    encoder.model = _DtypeRecordingModel()
    a = torch.randn(4, 8).to(dtype)

    AbsEncoder.similarity(encoder, a, a)
    assert encoder.model.dtypes == [torch.float32, torch.float32]

    encoder.model.dtypes.clear()
    AbsEncoder.similarity_pairwise(encoder, a, a)
    assert encoder.model.dtypes == [torch.float32, torch.float32]


@pytest.mark.parametrize(
    ("similarity_fn_name", "expected_matrix", "expected_pairwise"),
    [
        (
            ScoringFunction.COSINE,
            [[0.0, 0.0], [7.0 / (5.0 * 2.0**0.5), 1.0]],
            [0.0, 1.0],
        ),
        (ScoringFunction.DOT_PRODUCT, [[0.0, 0.0], [7.0, 2.0]], [0.0, 2.0]),
        (
            ScoringFunction.EUCLIDEAN,
            [[-5.0, -(2.0**0.5)], [-(13.0**0.5), 0.0]],
            [-5.0, 0.0],
        ),
        (ScoringFunction.MANHATTAN, [[-7.0, -2.0], [-5.0, 0.0]], [-7.0, 0.0]),
    ],
)
def test_abs_encoder_distance_similarity_fn(
    similarity_fn_name, expected_matrix, expected_pairwise
):
    """AbsEncoder uses the scoring function declared in its model metadata."""
    encoder = _DelegatingEncoder(similarity_fn_name)
    a = torch.tensor([[0.0, 0.0], [1.0, 1.0]])
    b = torch.tensor([[3.0, 4.0], [1.0, 1.0]])

    matrix = torch.as_tensor(encoder.similarity(a, b))
    pairwise = torch.as_tensor(encoder.similarity_pairwise(a, b))

    torch.testing.assert_close(matrix, torch.tensor(expected_matrix))
    torch.testing.assert_close(pairwise, torch.tensor(expected_pairwise))


@pytest.mark.parametrize(
    ("similarity_fn", "expected_1d_1d", "expected_1d_2d", "expected_2d_1d"),
    [
        pytest.param(
            cos_sim,
            [[1.0]],
            [[1.0, 0.0]],
            [[1.0], [0.0]],
            id="cosine",
        ),
        pytest.param(
            dot_score,
            [[2.0]],
            [[2.0, 0.0]],
            [[2.0], [0.0]],
            id="dot",
        ),
        pytest.param(
            euclidean_sim,
            [[-1.0]],
            [[-1.0, -(5.0**0.5)]],
            [[-1.0], [-(5.0**0.5)]],
            id="euclidean",
        ),
        pytest.param(
            manhattan_sim,
            [[-1.0]],
            [[-1.0, -3.0]],
            [[-1.0], [-3.0]],
            id="manhattan",
        ),
    ],
)
def test_similarity_accepts_1d_vectors(
    similarity_fn, expected_1d_1d, expected_1d_2d, expected_2d_1d
):
    """1D embedding vectors are promoted to (1, D) for 1D-1D, 1D-2D, and 2D-1D calls."""
    v1 = torch.tensor([2.0, 0.0])
    v2 = torch.tensor([1.0, 0.0])
    m2 = torch.tensor([[1.0, 0.0], [0.0, 1.0]])

    torch.testing.assert_close(
        torch.as_tensor(similarity_fn(v1, v2)), torch.tensor(expected_1d_1d)
    )
    torch.testing.assert_close(
        torch.as_tensor(similarity_fn(v1, m2)), torch.tensor(expected_1d_2d)
    )
    torch.testing.assert_close(
        torch.as_tensor(similarity_fn(m2, v1)), torch.tensor(expected_2d_1d)
    )


@pytest.mark.parametrize(
    ("similarity_fn_name", "expected"),
    [
        (ScoringFunction.COSINE, [[1.0]]),
        (ScoringFunction.DOT_PRODUCT, [[2.0]]),
        (ScoringFunction.EUCLIDEAN, [[-1.0]]),
        (ScoringFunction.MANHATTAN, [[-1.0]]),
    ],
)
def test_abs_encoder_similarity_accepts_1d_vectors(similarity_fn_name, expected):
    """AbsEncoder.similarity supports 1D [embedding_dim] inputs for all scoring functions."""
    encoder = _DelegatingEncoder(similarity_fn_name)
    v1 = np.array([2.0, 0.0], dtype=np.float32)
    v2 = np.array([1.0, 0.0], dtype=np.float32)

    torch.testing.assert_close(
        torch.as_tensor(encoder.similarity(v1, v2)), torch.tensor(expected)
    )
