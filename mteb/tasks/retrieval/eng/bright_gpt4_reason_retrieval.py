from __future__ import annotations

from typing import TYPE_CHECKING, Any

from mteb.abstasks import AbsTaskRetrieval

from .bright_v1_1_retrieval import (
    BrightAopsRetrieval,
    BrightBiologyRetrieval,
    BrightEarthScienceRetrieval,
    BrightEconomicsRetrieval,
    BrightLeetcodeRetrieval,
    BrightPonyRetrieval,
    BrightPsychologyRetrieval,
    BrightRoboticsRetrieval,
    BrightStackoverflowRetrieval,
    BrightSustainableLivingRetrieval,
    BrightTheoremQAQuestionsRetrieval,
    BrightTheoremQATheoremsRetrieval,
    load_bright_data,
)

if TYPE_CHECKING:
    from mteb.abstasks.task_metadata import TaskMetadata


def _gpt4_reason_metadata(base: TaskMetadata, name: str) -> TaskMetadata:
    metadata = base.model_copy()
    metadata.name = name
    metadata.description = (
        base.description
        + " Queries are the GPT-4 reasoning-expanded versions from the BRIGHT paper:"
        " each post is followed by GPT-4's step-by-step reasoning about what the"
        " answer needs. Documents and relevance labels are unchanged."
    )
    return metadata


class _BrightGPT4ReasonRetrieval(AbsTaskRetrieval):
    domain: str

    def load_data(self, **kwargs: Any) -> None:
        if self.data_loaded:
            return

        self.dataset = {
            "default": {
                self.eval_splits[0]: load_bright_data(
                    path=self.metadata.dataset["path"],
                    domain=self.domain,
                    cache_dir=kwargs.get("cache_dir"),
                    revision=self.metadata.dataset["revision"],
                    query_config="gpt4_reason",
                )
            }
        }
        self.data_loaded = True


class BrightBiologyGPT4ReasonRetrieval(_BrightGPT4ReasonRetrieval):
    domain = "biology"
    metadata = _gpt4_reason_metadata(
        BrightBiologyRetrieval.metadata, "BrightBiologyGPT4ReasonRetrieval"
    )


class BrightEarthScienceGPT4ReasonRetrieval(_BrightGPT4ReasonRetrieval):
    domain = "earth_science"
    metadata = _gpt4_reason_metadata(
        BrightEarthScienceRetrieval.metadata, "BrightEarthScienceGPT4ReasonRetrieval"
    )


class BrightEconomicsGPT4ReasonRetrieval(_BrightGPT4ReasonRetrieval):
    domain = "economics"
    metadata = _gpt4_reason_metadata(
        BrightEconomicsRetrieval.metadata, "BrightEconomicsGPT4ReasonRetrieval"
    )


class BrightPsychologyGPT4ReasonRetrieval(_BrightGPT4ReasonRetrieval):
    domain = "psychology"
    metadata = _gpt4_reason_metadata(
        BrightPsychologyRetrieval.metadata, "BrightPsychologyGPT4ReasonRetrieval"
    )


class BrightRoboticsGPT4ReasonRetrieval(_BrightGPT4ReasonRetrieval):
    domain = "robotics"
    metadata = _gpt4_reason_metadata(
        BrightRoboticsRetrieval.metadata, "BrightRoboticsGPT4ReasonRetrieval"
    )


class BrightStackoverflowGPT4ReasonRetrieval(_BrightGPT4ReasonRetrieval):
    domain = "stackoverflow"
    metadata = _gpt4_reason_metadata(
        BrightStackoverflowRetrieval.metadata,
        "BrightStackoverflowGPT4ReasonRetrieval",
    )


class BrightSustainableLivingGPT4ReasonRetrieval(_BrightGPT4ReasonRetrieval):
    domain = "sustainable_living"
    metadata = _gpt4_reason_metadata(
        BrightSustainableLivingRetrieval.metadata,
        "BrightSustainableLivingGPT4ReasonRetrieval",
    )


class BrightPonyGPT4ReasonRetrieval(_BrightGPT4ReasonRetrieval):
    domain = "pony"
    metadata = _gpt4_reason_metadata(
        BrightPonyRetrieval.metadata, "BrightPonyGPT4ReasonRetrieval"
    )


class BrightLeetcodeGPT4ReasonRetrieval(_BrightGPT4ReasonRetrieval):
    domain = "leetcode"
    metadata = _gpt4_reason_metadata(
        BrightLeetcodeRetrieval.metadata, "BrightLeetcodeGPT4ReasonRetrieval"
    )


class BrightAopsGPT4ReasonRetrieval(_BrightGPT4ReasonRetrieval):
    domain = "aops"
    metadata = _gpt4_reason_metadata(
        BrightAopsRetrieval.metadata, "BrightAopsGPT4ReasonRetrieval"
    )


class BrightTheoremQATheoremsGPT4ReasonRetrieval(_BrightGPT4ReasonRetrieval):
    domain = "theoremqa_theorems"
    metadata = _gpt4_reason_metadata(
        BrightTheoremQATheoremsRetrieval.metadata,
        "BrightTheoremQATheoremsGPT4ReasonRetrieval",
    )


class BrightTheoremQAQuestionsGPT4ReasonRetrieval(_BrightGPT4ReasonRetrieval):
    domain = "theoremqa_questions"
    metadata = _gpt4_reason_metadata(
        BrightTheoremQAQuestionsRetrieval.metadata,
        "BrightTheoremQAQuestionsGPT4ReasonRetrieval",
    )
