from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Protocol

from sklearn.base import clone
from sklearn.linear_model import LogisticRegression

from mteb._fast_column import fast_column_to_list

from .evaluator import Evaluator

if TYPE_CHECKING:
    from typing import Self

    import numpy as np
    from datasets import Dataset
    from numpy.typing import NDArray

    from mteb.types import Array

logger = logging.getLogger(__name__)


class SklearnModelProtocol(Protocol):
    def fit(
        self, X: Array, y: NDArray[np.integer | np.floating] | list[int | float]
    ) -> None: ...
    def predict(self, X: Array) -> NDArray[np.integer | np.floating]: ...
    def get_params(self) -> dict[str, Any]: ...
    def set_params(self, **params: Any) -> Self: ...
    def score(
        self, X: Array, y: NDArray[np.integer | np.floating] | list[int | float]
    ) -> float: ...


class SklearnEvaluator(Evaluator):
    def __init__(
        self,
        train_dataset: Dataset,
        eval_dataset: Dataset,
        *,
        label_column_name: str,
        evaluator_model: SklearnModelProtocol,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.label_column_name = label_column_name
        self.evaluator_model = evaluator_model

    def __call__(  # type: ignore[override]  # ty: ignore[incompatible-method-override]
        self,
        train_embeddings: Array,
        test_embeddings: Array,
    ) -> NDArray[np.integer | np.floating]:
        y_train = fast_column_to_list(self.train_dataset, self.label_column_name)
        logger.info("Running - Fitting classifier...")
        evaluator_model = self.evaluator_model
        evaluator_model.fit(train_embeddings, y_train)
        if (
            isinstance(evaluator_model, LogisticRegression)
            and evaluator_model.n_iter_.max() == 0
        ):
            # With many balanced classes the initial gradient can already be below `tol`, which leaves all weights at
            # zero. Only refit in this case, so that scores of other fits do not change.
            # https://github.com/embeddings-benchmark/mteb/issues/6511
            tol = evaluator_model.tol * 1e-2
            logger.warning(
                f"LogisticRegression stopped before the first iteration, refitting with tol={tol:g}."
            )
            evaluator_model = clone(evaluator_model).set_params(tol=tol)
            evaluator_model.fit(train_embeddings, y_train)
        return evaluator_model.predict(test_embeddings)
