"""Tests for OpenAIAPIEncodeWrapper.

All tests are fully mocked and do not require a running vLLM server.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import requests

if TYPE_CHECKING:
    from torch.utils.data import DataLoader

    from mteb.types import BatchedInput

from mteb.models.openai_wrappers import (
    OpenAIAPIEncodeWrapper,
    OpenAIAPIRerankWrapper,
    OpenAIAPITokenEmbedWrapper,
    _collect_multimodal_items,
)


class TestOpenAIAPIEncodeWrapper:
    """Test OpenAIAPIEncodeWrapper functionality."""

    @patch("requests.get")
    def test_initialization(self, mock_get: MagicMock):
        """Test that wrapper initializes and connects to server."""
        # Mock the /models endpoint
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "data": [
                {
                    "id": "test-model",
                    "max_model_len": 512,
                }
            ]
        }
        mock_get.return_value = mock_response

        wrapper = OpenAIAPIEncodeWrapper(
            endpoint_url="http://localhost:8000/v1",
            model_name="test-model",
        )
        assert wrapper.endpoint_url == "http://localhost:8000/v1"
        assert wrapper.mteb_model_meta.name == "test-model"
        assert wrapper.max_length == 512  # Auto-detected

    def test_invalid_endpoint(self):
        """Test that invalid endpoint raises ConnectionError."""
        with patch("requests.get") as mock_get:
            mock_get.side_effect = requests.exceptions.ConnectionError(
                "Connection failed"
            )
            with pytest.raises(ConnectionError):
                OpenAIAPIEncodeWrapper(
                    endpoint_url="http://invalid-endpoint:9999",
                    model_name="test-model",
                )

    @patch("requests.get")
    def test_instruction_template_validation(self, mock_get: MagicMock):
        """Test instruction template validation."""
        # Mock server response
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"data": [{"id": "test-model"}]}
        mock_get.return_value = mock_response

        # Missing instruction template when use_instructions=True
        with pytest.raises(ValueError, match="instruction_template must be"):
            OpenAIAPIEncodeWrapper(
                endpoint_url="http://localhost:8000/v1",
                model_name="test-model",
                use_instructions=True,
            )

        # Template missing {instruction} placeholder
        with pytest.raises(ValueError, match="must contain.*instruction"):
            OpenAIAPIEncodeWrapper(
                endpoint_url="http://localhost:8000/v1",
                model_name="test-model",
                use_instructions=True,
                instruction_template="query: ",
            )

    @patch("requests.post")
    @patch("requests.get")
    def test_basic_encoding(self, mock_get: MagicMock, mock_post: MagicMock):
        """Test basic text encoding functionality with mocked responses."""
        from mteb.abstasks.task_metadata import TaskMetadata
        from mteb.types import PromptType

        # Mock server initialization
        mock_get_response = MagicMock()
        mock_get_response.status_code = 200
        mock_get_response.json.return_value = {"data": [{"id": "test-model"}]}
        mock_get.return_value = mock_get_response

        # Mock embeddings response
        mock_post_response = MagicMock()
        mock_post_response.status_code = 200
        mock_post_response.json.return_value = {
            "data": [
                {"index": 0, "embedding": [0.1, 0.2, 0.3]},
                {"index": 1, "embedding": [0.4, 0.5, 0.6]},
            ]
        }
        mock_post.return_value = mock_post_response

        wrapper = OpenAIAPIEncodeWrapper(
            endpoint_url="http://localhost:8000/v1",
            model_name="test-model",
        )

        # Create mock dataloader
        texts = ["Hello world", "Test sentence"]
        mock_dataloader = [{"text": texts}]

        # Mock task metadata
        mock_metadata = MagicMock(spec=TaskMetadata)
        mock_metadata.name = "test_task"

        # Encode
        embeddings = wrapper.encode(
            mock_dataloader,
            task_metadata=mock_metadata,
            hf_split="test",
            hf_subset="default",
            prompt_type=PromptType.query,
            show_progress_bar=False,
        )

        # Verify output
        assert isinstance(embeddings, np.ndarray)
        assert embeddings.shape == (2, 3)
        assert embeddings.dtype == np.float32

    @patch("requests.get")
    def test_ssl_verification(self, mock_get: MagicMock):
        """Test SSL verification can be disabled."""
        # Mock successful response when SSL verification is disabled
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"data": []}

        mock_get.return_value = mock_response

        wrapper = OpenAIAPIEncodeWrapper(
            endpoint_url="https://self-signed-cert:8000",
            model_name="test-model",
            verify_ssl=False,
        )
        assert wrapper.verify_ssl is False

        # Verify that requests.get was called with verify=False
        assert (
            mock_get.call_count >= 1
        )  # Called in _verify_server and _detect_max_length
        call_kwargs = mock_get.call_args[1]
        assert call_kwargs["verify"] is False

    @patch("requests.get")
    def test_api_key_header(self, mock_get: MagicMock):
        """Test that Bearer auth header is sent on /models verification and max_length detection."""

        def auth_get(url: str, **kwargs: Any) -> MagicMock:
            headers = kwargs.get("headers") or {}
            resp = MagicMock()
            if headers.get("Authorization") != "Bearer test-key-123":
                resp.status_code = 401
                resp.raise_for_status.side_effect = requests.HTTPError(
                    "401 Unauthorized"
                )
                return resp
            resp.status_code = 200
            resp.json.return_value = {
                "data": [{"id": "test-model", "max_model_len": 8192}]
            }
            return resp

        mock_get.side_effect = auth_get

        wrapper = OpenAIAPIEncodeWrapper(
            endpoint_url="http://localhost:8000/v1",
            model_name="test-model",
            api_key="test-key-123\n",  # whitespace is stripped
        )
        assert wrapper.api_key == "test-key-123"
        assert wrapper.max_length == 8192
        assert mock_get.call_count >= 1
        for call in mock_get.call_args_list:
            assert call.kwargs["headers"] == {"Authorization": "Bearer test-key-123"}

        rerank_wrapper = OpenAIAPIRerankWrapper(
            endpoint_url="http://localhost:8000/v1",
            model_name="test-model",
            api_key="test-key-123",
        )
        assert rerank_wrapper.api_key == "test-key-123"

        token_wrapper = OpenAIAPITokenEmbedWrapper(
            endpoint_url="http://localhost:8000/v1",
            model_name="test-model",
            api_key="test-key-123",
        )
        assert token_wrapper.api_key == "test-key-123"

    @patch("requests.get")
    def test_no_auth_header_without_api_key(self, mock_get: MagicMock):
        """Test that no Authorization header is sent when api_key is None."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"data": [{"id": "test-model"}]}
        mock_get.return_value = mock_response

        OpenAIAPIEncodeWrapper(
            endpoint_url="http://localhost:8000/v1",
            model_name="test-model",
        )
        assert mock_get.call_count >= 1
        for call in mock_get.call_args_list:
            assert call.kwargs["headers"] == {}

    @patch("requests.post")
    @patch("requests.get")
    def test_request_urls(self, mock_get: MagicMock, mock_post: MagicMock):
        """Test that endpoint_url is used as the versioned API base, and /pooling goes to the server root."""
        mock_get_response = MagicMock()
        mock_get_response.status_code = 200
        mock_get_response.json.return_value = {"data": [{"id": "test-model"}]}
        mock_get.return_value = mock_get_response

        mock_post_response = MagicMock()
        mock_post_response.status_code = 200
        mock_post_response.json.return_value = {
            "data": [{"index": 0, "data": [[0.1, 0.2]]}]
        }
        mock_post.return_value = mock_post_response

        wrapper = OpenAIAPIEncodeWrapper(
            endpoint_url="http://localhost:8000/v1/",
            model_name="test-model",
        )
        for call in mock_get.call_args_list:
            assert call.args[0] == "http://localhost:8000/v1/models"

        wrapper._make_request("/embeddings", {"input": ["x"]})
        assert mock_post.call_args.args[0] == "http://localhost:8000/v1/embeddings"

        token_wrapper = OpenAIAPITokenEmbedWrapper(
            endpoint_url="http://localhost:8002/v1",
            model_name="test-model",
        )
        token_wrapper._pooling_request({"input": ["x"]})
        assert mock_post.call_args.args[0] == "http://localhost:8002/pooling"

    @patch("requests.post")
    @patch("requests.get")
    def test_encode_with_mock_task(self, mock_get: MagicMock, mock_post: MagicMock):
        """Test encoding with a mock task and actual data return."""
        # Mock server initialization
        mock_get_response = MagicMock()
        mock_get_response.status_code = 200
        mock_get_response.json.return_value = {
            "data": [{"id": "test-model", "max_model_len": 512}]
        }
        mock_get.return_value = mock_get_response

        # Mock embeddings response - 768-dim embeddings
        # This will be called twice (once for queries, once for corpus)
        def create_embeddings(count):
            return {
                "data": [
                    {
                        "index": j,
                        "embedding": np.random.default_rng().random(768).tolist(),
                    }
                    for j in range(count)
                ]
            }

        mock_post_response = MagicMock()
        mock_post_response.status_code = 200

        # Return different responses based on input size
        def mock_post_side_effect(*args: Any, **kwargs: Any):
            input_data = kwargs.get("json", {}).get("input", [])
            response = MagicMock()
            response.status_code = 200
            response.json.return_value = create_embeddings(len(input_data))
            return response

        mock_post.side_effect = mock_post_side_effect

        wrapper = OpenAIAPIEncodeWrapper(
            endpoint_url="http://localhost:8000/v1",
            model_name="test-model",
            # This test asserts on the plain `input`-based payload.
            use_chat_template=False,
            prompt_dict={"query": "query: "},
        )

        # Create a simple mock task metadata
        from mteb.abstasks.task_metadata import TaskMetadata

        mock_metadata = MagicMock(spec=TaskMetadata)
        mock_metadata.name = "MockRetrievalTask"
        mock_metadata.type = "Retrieval"

        # Simulate encoding queries and corpus
        queries = ["What is AI?", "How does ML work?"]
        corpus = ["AI is artificial intelligence", "ML is machine learning"]

        query_dataloader = [{"text": queries}]
        corpus_dataloader = [{"text": corpus}]

        from mteb.types import PromptType

        query_embeddings = wrapper.encode(
            query_dataloader,
            task_metadata=mock_metadata,
            hf_split="test",
            hf_subset="default",
            prompt_type=PromptType.query,
            show_progress_bar=False,
        )

        corpus_embeddings = wrapper.encode(
            corpus_dataloader,
            task_metadata=mock_metadata,
            hf_split="test",
            hf_subset="default",
            prompt_type=PromptType.document,
            show_progress_bar=False,
        )

        # Only queries get the prompt from `prompt_dict`
        query_call, corpus_call = mock_post.call_args_list
        assert query_call.kwargs["json"]["input"] == [f"query: {q}" for q in queries]
        assert corpus_call.kwargs["json"]["input"] == corpus

        # Verify shapes
        assert query_embeddings.shape == (2, 768)
        assert corpus_embeddings.shape == (2, 768)
        assert query_embeddings.dtype == np.float32
        assert corpus_embeddings.dtype == np.float32

    @patch("requests.post")
    @patch("requests.get")
    def test_batch_size_override(self, mock_get: MagicMock, mock_post: MagicMock):
        """Test that batch_size can be overridden in encode()."""
        from mteb.abstasks.task_metadata import TaskMetadata
        from mteb.types import PromptType

        # Mock server
        mock_get.return_value = MagicMock(
            status_code=200, json=MagicMock(return_value={"data": [{"id": "test"}]})
        )

        # Mock embeddings - should be called twice for batch_size=2 with 4 texts
        mock_post.return_value = MagicMock(
            status_code=200,
            json=MagicMock(
                return_value={
                    "data": [
                        {"index": 0, "embedding": [0.1, 0.2]},
                        {"index": 1, "embedding": [0.3, 0.4]},
                    ]
                }
            ),
        )

        wrapper = OpenAIAPIEncodeWrapper(
            endpoint_url="http://localhost:8000/v1",
            model_name="test",
        )

        texts = ["text1", "text2", "text3", "text4"]
        dataloader = [{"text": texts}]

        mock_metadata = MagicMock(spec=TaskMetadata)
        mock_metadata.name = "test"

        # Pass batch_size=2 to encode()
        wrapper.encode(
            dataloader,
            task_metadata=mock_metadata,
            hf_split="test",
            hf_subset="default",
            prompt_type=PromptType.query,
            batch_size=2,
            show_progress_bar=False,
        )

        # Should be called twice (4 texts / batch_size=2)
        assert mock_post.call_count == 2

    @pytest.mark.parametrize(
        "error",
        [requests.exceptions.ConnectionError, requests.exceptions.Timeout],
    )
    @pytest.mark.parametrize(
        ("max_retries", "expected_calls"),
        [(0, 1), (2, 3)],
    )
    @patch("time.sleep")
    @patch("requests.post")
    @patch("requests.get")
    def test_max_retries_counts_retries(
        self,
        mock_get: MagicMock,
        mock_post: MagicMock,
        mock_sleep: MagicMock,
        error: type[requests.exceptions.RequestException],
        max_retries: int,
        expected_calls: int,
    ):
        """max_retries is the number of retries, so attempts = max_retries + 1."""
        mock_get.return_value = MagicMock(
            status_code=200, json=MagicMock(return_value={"data": [{"id": "test"}]})
        )
        mock_post.side_effect = error("boom")

        wrapper = OpenAIAPIEncodeWrapper(
            endpoint_url="http://localhost:8000/v1",
            model_name="test",
            max_retries=max_retries,
        )

        with pytest.raises(RuntimeError, match="Failed to get response"):
            wrapper._make_request("/embeddings", {"input": ["a"]})

        assert mock_post.call_count == expected_calls
        assert [c.args[0] for c in mock_sleep.call_args_list] == [1, 2][:max_retries]

    @patch("requests.post")
    @patch("requests.get")
    def test_max_retries_zero_still_sends_request(
        self, mock_get: MagicMock, mock_post: MagicMock
    ):
        """max_retries=0 must still make one attempt and return its result."""
        mock_get.return_value = MagicMock(
            status_code=200, json=MagicMock(return_value={"data": [{"id": "test"}]})
        )
        mock_post.return_value = MagicMock(
            status_code=200, json=MagicMock(return_value={"ok": True})
        )

        wrapper = OpenAIAPIEncodeWrapper(
            endpoint_url="http://localhost:8000/v1",
            model_name="test",
            max_retries=0,
        )

        result = wrapper._make_request("/embeddings", {"input": ["a"]})

        assert result == {"ok": True}
        assert mock_post.call_count == 1

    @pytest.mark.parametrize(
        ("headers", "expected_delay"),
        [
            ({}, 1),
            ({"Retry-After": "5"}, 5),
            ({"Retry-After": "3600"}, 60),
            ({"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"}, 1),
        ],
    )
    @patch("time.sleep")
    @patch("requests.post")
    @patch("requests.get")
    def test_rate_limit_is_retried(
        self,
        mock_get: MagicMock,
        mock_post: MagicMock,
        mock_sleep: MagicMock,
        headers: dict[str, str],
        expected_delay: float,
    ):
        """429 is retried, waiting for Retry-After up to a cap."""
        mock_get.return_value = MagicMock(
            status_code=200, json=MagicMock(return_value={"data": [{"id": "test"}]})
        )
        rate_limited = requests.Response()
        rate_limited.status_code = 429
        rate_limited.headers.update(headers)
        mock_post.side_effect = [
            rate_limited,
            MagicMock(status_code=200, json=MagicMock(return_value={"ok": True})),
        ]

        wrapper = OpenAIAPIEncodeWrapper(
            endpoint_url="http://localhost:8000/v1", model_name="test"
        )

        assert wrapper._make_request("/embeddings", {"input": ["a"]}) == {"ok": True}
        mock_sleep.assert_called_once_with(expected_delay)

    def test_negative_max_retries_is_rejected(self):
        with pytest.raises(ValueError, match="max_retries"):
            OpenAIAPIEncodeWrapper(
                endpoint_url="http://localhost:8000/v1",
                model_name="test",
                max_retries=-1,
            )

    @pytest.mark.parametrize(
        ("results", "top_k"),
        [([], None), ([{"index": 0, "relevance_score": 0.5}], None), ([], 1)],
    )
    @patch("requests.get")
    def test_incomplete_rerank_output_raises(
        self, mock_get: MagicMock, results: list[dict], top_k: int | None
    ):
        """Missing scores must not be silently reported as 0."""
        mock_get.return_value = MagicMock(
            status_code=200, json=MagicMock(return_value={"data": [{"id": "test"}]})
        )
        wrapper = OpenAIAPIRerankWrapper(
            endpoint_url="http://localhost:8000/v1", model_name="test"
        )

        with (
            patch.object(wrapper, "_make_request", return_value={"results": results}),
            pytest.raises(RuntimeError, match="Incomplete rerank output"),
        ):
            wrapper._rerank("q", ["a", "b"], top_k)

    @patch("requests.get")
    def test_rerank_top_k_allows_partial_output(self, mock_get: MagicMock):
        mock_get.return_value = MagicMock(
            status_code=200, json=MagicMock(return_value={"data": [{"id": "test"}]})
        )
        wrapper = OpenAIAPIRerankWrapper(
            endpoint_url="http://localhost:8000/v1", model_name="test"
        )
        response = {"results": [{"index": 1, "relevance_score": 0.5}]}

        with patch.object(wrapper, "_make_request", return_value=response):
            scores = wrapper._rerank("q", ["a", "b"], top_k=1)

        assert scores.tolist() == [0.0, 0.5]

    def test_token_embed_rejects_invalid_prompt_key(self):
        with pytest.raises(KeyError):
            OpenAIAPITokenEmbedWrapper(
                endpoint_url="http://localhost:8000/v1",
                model_name="test",
                prompt_dict={"NotARealTask": "p"},
            )


class TestOpenAIAPIModalityFiltering:
    """Ensure OpenAI-compatible wrappers ignore dataset modalities not in model metadata."""

    @staticmethod
    def _mock_models_response() -> MagicMock:
        return MagicMock(
            status_code=200, json=MagicMock(return_value={"data": [{"id": "test"}]})
        )

    @staticmethod
    def _loader(data: dict[str, Any]) -> DataLoader[BatchedInput]:
        from datasets import Dataset
        from torch.utils.data import DataLoader

        from mteb._create_dataloaders import _custom_collate_fn

        return DataLoader(Dataset.from_dict(data), collate_fn=_custom_collate_fn)

    @pytest.mark.parametrize("extra_col", ["audio", "image"])
    @patch("requests.get")
    def test_encode_ignores_unsupported_modality(
        self, mock_get: MagicMock, extra_col: str
    ):
        from mteb.mocks.mock_tasks import MockRetrievalTask

        mock_get.return_value = self._mock_models_response()
        wrapper = OpenAIAPIEncodeWrapper(
            endpoint_url="http://localhost:8000/v1",
            model_name="test",
            modalities=["text"],
            use_chat_template=False,
        )
        with patch.object(
            wrapper,
            "_make_request",
            return_value={"data": [{"index": 0, "embedding": [0.1, 0.2]}]},
        ) as mock_req:
            wrapper.encode(
                self._loader({"text": ["hello"], extra_col: ["unused"]}),
                task_metadata=MockRetrievalTask.metadata,
                hf_split="test",
                hf_subset="default",
                show_progress_bar=False,
            )

        _, payload = mock_req.call_args.args
        assert payload["input"] == ["hello"]
        assert "messages" not in payload

    @patch("requests.get")
    def test_encode_video_skips_unsupported_audio(self, mock_get: MagicMock):
        pytest.importorskip("torchcodec")
        from datasets import Dataset, Video
        from torch.utils.data import DataLoader

        from mteb._create_dataloaders import _custom_collate_fn
        from mteb.mocks.mock_tasks import MockRetrievalTask
        from mteb.mocks.mock_tasks.create_mock_samples import create_mock_video_bytes

        mock_get.return_value = self._mock_models_response()
        wrapper = OpenAIAPIEncodeWrapper(
            endpoint_url="http://localhost:8000/v1",
            model_name="test",
            modalities=["video"],
            num_frames=2,
        )
        clips = create_mock_video_bytes(np.random.default_rng(0), n=1, fps=4)
        dataset = Dataset.from_dict({"video": clips, "audio": ["unused"]}).cast_column(
            "video", Video()
        )
        loader = DataLoader(dataset, collate_fn=_custom_collate_fn)

        with (
            patch(
                "mteb.models.openai_wrappers._video_to_data_url",
                return_value="data:video/mp4;base64,fake",
            ),
            patch.object(
                wrapper,
                "_make_request",
                return_value={"data": [{"index": 0, "embedding": [0.1, 0.2]}]},
            ) as mock_req,
        ):
            wrapper.encode(
                loader,
                task_metadata=MockRetrievalTask.metadata,
                hf_split="test",
                hf_subset="default",
                show_progress_bar=False,
            )

        _, payload = mock_req.call_args.args
        parts = payload["messages"][0][0]["content"]
        assert [p["type"] for p in parts] == ["video_url"]

    @pytest.mark.parametrize(
        ("modalities", "extra_col"),
        [
            (None, "audio"),  # default reranker modalities omit audio
            (["text"], "image"),
        ],
    )
    @patch("requests.get")
    def test_rerank_ignores_unsupported_modality(
        self, mock_get: MagicMock, modalities: list[str] | None, extra_col: str
    ):
        from mteb.mocks.mock_tasks import MockRetrievalTask

        mock_get.return_value = self._mock_models_response()
        wrapper = OpenAIAPIRerankWrapper(
            endpoint_url="http://localhost:8000/v1",
            model_name="test",
            modalities=modalities,
        )
        with patch.object(
            wrapper,
            "_make_request",
            return_value={"results": [{"index": 0, "relevance_score": 0.9}]},
        ) as mock_req:
            scores = wrapper.predict(
                self._loader({"text": ["query"], extra_col: ["unused"]}),
                self._loader({"text": ["doc"], extra_col: ["unused"]}),
                task_metadata=MockRetrievalTask.metadata,
                hf_split="test",
                hf_subset="default",
                show_progress_bar=False,
            )

        assert scores.tolist() == pytest.approx([0.9])
        _, payload = mock_req.call_args.args
        assert payload["query"] == "query"
        assert payload["documents"] == ["doc"]

    @pytest.mark.parametrize("extra_col", ["audio", "image"])
    @patch("requests.get")
    def test_token_embed_ignores_unsupported_modality(
        self, mock_get: MagicMock, extra_col: str
    ):
        from mteb.mocks.mock_tasks import MockRetrievalTask

        mock_get.return_value = self._mock_models_response()
        wrapper = OpenAIAPITokenEmbedWrapper(
            endpoint_url="http://localhost:8000/v1",
            model_name="test",
            modalities=["text"],
            use_chat_template=False,
        )
        with patch.object(
            wrapper,
            "_make_request",
            return_value={"data": [{"index": 0, "data": [[0.1, 0.2]]}]},
        ) as mock_req:
            embeddings = wrapper._encode(
                self._loader({"text": ["hello"], extra_col: ["unused"]}),
                task_metadata=MockRetrievalTask.metadata,
                hf_split="test",
                hf_subset="default",
                show_progress_bar=False,
            )

        assert len(embeddings) == 1
        _, payload = mock_req.call_args.args
        assert payload["input"] == ["hello"]
        assert "messages" not in payload

    def test_collect_multimodal_items_rejects_batch_without_supported_modality(self):
        with pytest.raises(ValueError, match="supported modalities"):
            _collect_multimodal_items(
                [{"image": ["unused"]}],  # type: ignore[arg-type]
                supported_modalities=["text"],
            )
