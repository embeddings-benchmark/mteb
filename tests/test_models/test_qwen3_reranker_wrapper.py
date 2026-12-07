from __future__ import annotations

from types import SimpleNamespace
from typing import Any, NoReturn

import numpy as np
import pytest
import torch
from datasets import Dataset
from transformers import Qwen2Config, Qwen2ForCausalLM

from mteb._create_dataloaders import create_dataloader
from mteb.mocks.mock_tasks import MockRetrievalTask
from mteb.models.model_implementations.qwen3_reranker import Qwen3RerankerWrapper


class _MiniLeftPadTokenizer:
    """Minimal offline tokenizer exercising left padding and yes/no token IDs."""

    _TOKEN_IDS = {"yes": 2, "no": 3}

    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = vocab_size
        self.eos_token = "<eos>"  # noqa: S105
        self.eos_token_id = 1
        self.pad_token = "<eos>"  # noqa: S105
        self.pad_token_id = 1
        self.padding_side = "left"

    def convert_tokens_to_ids(self, text: str) -> int:
        return self._TOKEN_IDS.get(text, 4)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [((b + 7) % (self.vocab_size - 8)) + 8 for b in text.encode("utf-8")]

    def __call__(
        self,
        texts: list[str],
        padding: bool = False,
        truncation: str | bool = True,
        return_attention_mask: bool = False,
        max_length: int = 256,
    ) -> dict[str, Any]:
        ids = [self.encode(t)[:max_length] for t in texts]
        return {"input_ids": ids}

    def pad(
        self,
        encoded: dict[str, list[list[int]]],
        padding: bool = True,
        return_tensors: str = "pt",
        max_length: int | None = None,
    ) -> dict[str, torch.Tensor]:
        seqs = encoded["input_ids"]
        max_len = max(len(s) for s in seqs)
        input_ids = torch.full(
            (len(seqs), max_len), self.pad_token_id, dtype=torch.long
        )
        attention_mask = torch.zeros((len(seqs), max_len), dtype=torch.long)
        for i, seq in enumerate(seqs):
            input_ids[i, max_len - len(seq) :] = torch.tensor(seq, dtype=torch.long)
            attention_mask[i, max_len - len(seq) :] = 1
        return {"input_ids": input_ids, "attention_mask": attention_mask}


def _build_mini_lm(
    *,
    dtype: torch.dtype = torch.float32,
    with_bias: bool = False,
    vocab_size: int = 256,
) -> Qwen2ForCausalLM:
    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=vocab_size,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=False,
    )
    model = Qwen2ForCausalLM(cfg).to(dtype=dtype).eval()
    if with_bias:
        old = model.lm_head
        new_head = torch.nn.Linear(
            old.in_features, old.out_features, bias=True, dtype=dtype
        )
        with torch.no_grad():
            new_head.weight.copy_(old.weight)
            new_head.bias.normal_(0.0, 0.5)
        model.lm_head = new_head
    return model


def _make_wrapper(
    monkeypatch: pytest.MonkeyPatch,
    model: Qwen2ForCausalLM,
) -> Qwen3RerankerWrapper:
    tok = _MiniLeftPadTokenizer(vocab_size=model.config.vocab_size)
    monkeypatch.setattr(
        "transformers.AutoTokenizer.from_pretrained", lambda *args, **kwargs: tok
    )
    monkeypatch.setattr(
        "transformers.AutoModelForCausalLM.from_pretrained",
        lambda *args, **kwargs: model,
    )
    return Qwen3RerankerWrapper("mock/qwen3-reranker", device="cpu", max_length=512)


@pytest.mark.parametrize("with_bias", [False, True])
def test_qwen3_reranker_diff_head_matches_full_lm_head(
    monkeypatch: pytest.MonkeyPatch, with_bias: bool
) -> None:
    """FP32 differential head matches full lm_head probability without calling lm_head."""
    lm = _build_mini_lm(dtype=torch.float32, with_bias=with_bias)
    wrapper = _make_wrapper(monkeypatch, lm)

    pairs = [
        wrapper.format_instruction(None, "capital of china", "beijing"),
        wrapper.format_instruction(
            None, "explain gravity", "gravity attracts mass " * 12
        ),
    ]
    inputs = wrapper.process_inputs(pairs)
    pos = (inputs["attention_mask"].long().cumsum(dim=-1) - 1).clamp(min=0)
    with torch.no_grad():
        ref_logits = lm(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            position_ids=pos,
            use_cache=False,
        ).logits[:, -1, :]
        expected = torch.sigmoid(
            (
                ref_logits[:, wrapper.token_true_id]
                - ref_logits[:, wrapper.token_false_id]
            ).double()
        ).tolist()

    def _fail_lm_head(*_args: object, **_kwargs: object) -> NoReturn:
        pytest.fail("Full lm_head projection should be bypassed during scoring.")

    monkeypatch.setattr(lm.lm_head, "forward", _fail_lm_head)
    got = wrapper.compute_logits(inputs)
    assert got == pytest.approx(expected, rel=1e-6, abs=1e-7)


def test_qwen3_reranker_bf16_and_autocast_avoid_ties(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Differential scoring stays FP32 in BF16/autocast and avoids FP32 exp() 1.0 ties."""
    lm = _build_mini_lm(dtype=torch.bfloat16)
    with torch.no_grad():
        lm.lm_head.weight.zero_()
        # W_yes - W_no = [1, 1, 0, ...]: in BF16 accumulation, 16.0 + 0.01 and
        # 16.0 + 0.04 both collapse to 16.0, whereas FP32 scoring keeps them distinct.
        lm.lm_head.weight[2, 0] = 1.0
        lm.lm_head.weight[2, 1] = 1.0
    wrapper = _make_wrapper(monkeypatch, lm)

    hidden = torch.zeros(4, 1, 64, dtype=torch.bfloat16)
    hidden[:, 0, 0] = 16.0
    hidden[:, 0, 1] = torch.tensor([0.01, 0.04, 4.0, 12.0], dtype=torch.bfloat16)

    monkeypatch.setattr(
        lm.base_model,
        "forward",
        lambda **kwargs: SimpleNamespace(last_hidden_state=hidden),
    )
    inputs = {
        "input_ids": torch.ones((4, 1), dtype=torch.long),
        "attention_mask": torch.ones((4, 1), dtype=torch.long),
    }
    with torch.autocast("cpu", dtype=torch.bfloat16):
        scores = wrapper.compute_logits(inputs)

    assert len(set(scores)) == 4
    assert scores[0] < scores[1] < scores[2] < scores[3] < 1.0


def test_qwen3_reranker_left_padding_position_ids_and_use_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Left-padded inputs receive exact 0-based position_ids and use_cache=False."""
    lm = _build_mini_lm(dtype=torch.float32)
    wrapper = _make_wrapper(monkeypatch, lm)

    short_pair = wrapper.format_instruction(None, "short", "doc")
    long_pair = wrapper.format_instruction(None, "long query", "padding text " * 25)

    single_inputs = wrapper.process_inputs([short_pair])
    batched_inputs: dict[str, Any] = dict(
        wrapper.process_inputs([short_pair, long_pair])
    )
    batched_inputs["position_ids"] = None
    batched_inputs["use_cache"] = None

    captured: list[dict[str, Any]] = []
    orig_forward = lm.base_model.forward

    def _spy_forward(*args: Any, **kwargs: Any) -> object:
        captured.append(dict(kwargs))
        return orig_forward(*args, **kwargs)

    monkeypatch.setattr(lm.base_model, "forward", _spy_forward)

    single_score = wrapper.compute_logits(single_inputs)[0]
    batched_score = wrapper.compute_logits(batched_inputs)[0]

    assert batched_inputs["position_ids"] is None
    assert batched_inputs["use_cache"] is None
    assert captured[-1]["use_cache"] is False
    expected_pos = (batched_inputs["attention_mask"].long().cumsum(dim=-1) - 1).clamp(
        min=0
    )
    torch.testing.assert_close(captured[-1]["position_ids"], expected_pos)
    assert batched_score == pytest.approx(single_score, rel=1e-5, abs=1e-6)


def test_qwen3_reranker_predict_and_missing_output_embeddings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """predict() returns float64 probabilities in (0, 1); missing head raises ValueError."""
    lm = _build_mini_lm(dtype=torch.float32)
    wrapper = _make_wrapper(monkeypatch, lm)

    task_metadata = MockRetrievalTask.metadata
    queries = ["what is a cat", "capital of france"]
    docs = ["a small feline", "paris"]
    scores = wrapper.predict(
        create_dataloader(
            Dataset.from_dict({"text": queries}),
            task_metadata=task_metadata,
            batch_size=2,
        ),
        create_dataloader(
            Dataset.from_dict({"text": docs}),
            task_metadata=task_metadata,
            batch_size=2,
        ),
        task_metadata=task_metadata,
        hf_split="test",
        hf_subset="default",
        batch_size=2,
        show_progress_bar=False,
    )
    assert isinstance(scores, np.ndarray)
    assert scores.dtype == np.float64
    assert scores.shape == (2,)
    assert np.all((scores > 0.0) & (scores < 1.0))

    monkeypatch.setattr(lm, "get_output_embeddings", lambda: None)
    with pytest.raises(ValueError, match="output embeddings"):
        _make_wrapper(monkeypatch, lm)
