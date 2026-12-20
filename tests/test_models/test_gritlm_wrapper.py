from __future__ import annotations

import pytest
from packaging.version import Version

from mteb.models.model_implementations.gritlm_models import (
    GritLMWrapper,
    gritlm_instruction,
)

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
sentence_transformers = pytest.importorskip("sentence_transformers")

pytestmark = pytest.mark.skipif(
    Version(transformers.__version__) < Version("5.2.0")
    or Version(sentence_transformers.__version__) < Version("6.0.0"),
    reason="GritLM needs transformers>=5.2 and sentence-transformers>=6",
)

TINY_MODELS = [
    "hf-internal-testing/tiny-random-MistralForCausalLM",
    "hf-internal-testing/tiny-random-MixtralForCausalLM",
]


# The chat template of the GritLM tokenizers
GRITLM_CHAT_TEMPLATE = (
    "{{ bos_token }}{% for message in messages %}\n{% if message['role'] == 'user' %}\n"
    "{{ '<|user|>\\n' + message['content'] }}\n{% elif message['role'] == 'assistant' %}\n"
    "{{ '<|assistant|>\\n'  + message['content'] + eos_token }}\n{% endif %}\n"
    "{% if loop.last and add_generation_prompt %}\n{{ '<|assistant|>' }}\n{% endif %}\n"
    "{% endfor %}"
)


@pytest.fixture(scope="module", params=TINY_MODELS)
def wrapper(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> GritLMWrapper:
    # Like the GritLM tokenizers: a chat template, a pad token and right padding.
    path = tmp_path_factory.mktemp("gritlm")
    tokenizer = transformers.AutoTokenizer.from_pretrained(request.param)
    tokenizer.chat_template = GRITLM_CHAT_TEMPLATE
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    tokenizer.padding_side = "right"
    tokenizer.save_pretrained(path)
    transformers.AutoModelForCausalLM.from_pretrained(request.param).save_pretrained(
        path
    )
    return GritLMWrapper(
        str(path),
        revision="main",
        device="cpu",
        instruction_template=gritlm_instruction,
        model_kwargs={"dtype": torch.float32},
    )


def _token_embeddings(wrapper: GritLMWrapper, texts: list[str]) -> torch.Tensor:
    transformer = wrapper.model[0]
    features = transformer.tokenize(texts)
    with torch.no_grad():
        return transformer(features)["token_embeddings"]


def test_attention_is_bidirectional(wrapper: GritLMWrapper):
    # Changing only the last word must change the first token's state, both for
    # a single unpadded input and inside a padded batch.
    first, second = "the cat sat on the mat", "the cat sat on the rug"
    longer = "a much longer sentence so that the other inputs get padded"
    for batch in ([first], [first, longer]):
        a = _token_embeddings(wrapper, batch)[0, 1]
        b = _token_embeddings(wrapper, [second, *batch[1:]])[0, 1]
        assert not torch.allclose(a, b)


def test_padding_does_not_change_embeddings(wrapper: GritLMWrapper):
    prompt = gritlm_instruction("Retrieve relevant passages")
    text = "the cat sat on the mat"
    alone = wrapper.model.encode([text], prompt=prompt, convert_to_tensor=True)
    batched = wrapper.model.encode(
        [text, "a much longer sentence so that the first input gets padded"],
        prompt=prompt,
        convert_to_tensor=True,
    )
    torch.testing.assert_close(alone[0], batched[0], atol=1e-5, rtol=1e-4)


def test_normalized_mean_of_tokens_after_the_instruction(wrapper: GritLMWrapper):
    prompt = gritlm_instruction("Retrieve relevant passages")
    text = "the cat sat on the mat"
    embedding = wrapper.model.encode([text], prompt=prompt, convert_to_tensor=True)

    # Same as the reference implementation: drop the tokens of the instruction,
    # including BOS, average the rest and normalize.
    prompt_length = len(wrapper.model.tokenizer(prompt)["input_ids"])
    token_embeddings = _token_embeddings(wrapper, [prompt + text])[0]
    expected = torch.nn.functional.normalize(
        token_embeddings[prompt_length:].mean(dim=0), dim=-1
    )
    torch.testing.assert_close(embedding[0], expected, atol=1e-5, rtol=1e-4)
