---
title: "Adding a Task"
icon: lucide/square
---

# Adding a Task

To add a new task or dataset to MTEB, you need to do four things:

1. **Implement a new task**: Implement a task with the desired dataset, by subclassing an abstract task
2. **Fill out the metadata** describing the task, main scores, languages etc.
3. **Calculate descriptive statistics**, which is used to detect duplicates, few number of samples or very short documents
4. **Submit a Pull Request** of the edits to the [MTEB](https://github.com/embeddings-benchmark/mteb/blob/main) repository

We go through these steps below, but if you have any questions regarding this process feel free to open a discussion [thread](https://github.com/embeddings-benchmark/mteb/discussions). It is also reasonable to look at [tasks already implemented](https://github.com/embeddings-benchmark/mteb/tree/main/mteb/tasks) to get an idea about the structure.


## Implement a new task

### Overview of the task

Implementing a task in `mteb`, typically has the following structure:

```python
from datasets import load_dataset

from mteb.abstasks.task_metadata import TaskMetadata
from mteb.abstasks.classification import AbsTaskClassification


class MyNewTask(AbsTaskClassification):
    # metadata contains information such as title, description, metrics etc.
    metadata = TaskMetadata(...)

    # task specific setting e.g. specifying the column names
    label_column_name = "label"
    input_column_name = "text"

    # This is the function that loads the dataset, this is typically untouched
    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        self.dataset = load_dataset(
            **self.metadata.dataset,
        )
        self.dataset_transform()  # optional processing
        self.data_loaded = True

    # dataset transform, which allow you to process the dataset
    # including downsampling, filtering etc.
    def dataset_transform(self, num_proc: int | None = None, **kwargs: Any) -> None:
        # some processing
        ...
```

### Select an appropriate task

To add a dataset you first need to figure out which type of task is the best suited for the dataset. Below we will give you an overview of the most common,
but do see [abstasks](../api/task.md#multimodal-tasks) for an overview of all the tasks available.

| Task (Abstask)                                                                                | Description                                                                                                                                                                                                                                                                                                                                                                                                                                 | Common Metric                                                                                       |
|-----------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------|
| Classification, [`AbsTaskClassification`][mteb.abstasks.classification.AbsTaskClassification] | Fits a classifier on the embeddings derived from the model. The goal is to predict the labels correctly. This does not change the weights of the model itself. See also classes for [multi label classification][mteb.abstasks.multilabel_classification.AbsTaskMultilabelClassification], [regression][mteb.abstasks.regression.AbsTaskRegression] and [pair classification][mteb.abstasks.pair_classification.AbsTaskPairClassification]. | [accuracy](https://en.wikipedia.org/wiki/Accuracy_and_precision)                                    |
| Clustering, [`AbsTaskClustering`][mteb.abstasks.clustering.AbsTaskClustering]                 | Cluster documents based on their embeddings. The goal is to cluster documents according to predefined categories. Support clustering in multiple hierarchies.                                                                                                                                                                                                                                                                               | [v_measure](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.v_measure_score.html) |
| Retrieval, [`AbsTaskRetrieval`][mteb.abstasks.retrieval.AbsTaskRetrieval]                     | Retrieval tasks include a corpus from which you retrieve from using a query. The goal is to retrieve relevant documents. See also [`convert_to_reranking`][mteb.abstasks.retrieval.AbsTaskRetrieval.convert_to_reranking] for how to convert a retrieval task into a reranking task.                                                                                                                                                        | [ndcg_at_10](https://en.wikipedia.org/wiki/Discounted_cumulative_gain#Normalized_DCG)               |
| Semantic Text Similarity, [`AbsTaskSTS`][mteb.abstasks.sts.AbsTaskSTS]                        | Compares the (semantic) similarity of pairs of documents. The goal is to embed documents such that semantically similar statements appear close.                                                                                                                                                                                                                                                                                            | [spearman](https://en.wikipedia.org/wiki/Spearman%27s_rank_correlation_coefficient)                 |

!!! Note
    While each task has a main score we compute multiple and it is possible to select any of these are the main metric for your task.


### Implementing the task

Once we have decided on task, we can implement them as follows:

=== "Classification"

    For our classification task we use the [poem sentiment](https://huggingface.co/datasets/mteb/poem_sentiment) dataset, which consist of verses
    with four labels 0 (negative), 1 (positive), 2 (no_impact) and 3 (mixed). Let us say that we just want to look at the labels 0 and 1.

    We can then implement the task as follows:

    ```python
    import mteb
    from mteb.abstasks import AbsTaskClassification


    class MyClassificationtask(AbsTaskClassification):
        metadata = mteb.TaskMetadata(  # minimal metadata
            name="MyClassificationTask",
            description="A dummy classification task based on poems sentiment classification.",
            main_score="accuracy",
            eval_langs=["eng-Latn"],
            eval_splits=["test"],
            type="Classification",
            dataset={
                "path": "mteb/poem_sentiment",
                "revision": "9fdc57b89ccc09a8d9256f376112d626878e51a7",
            },
            prompt="Classify poem verses as positive or negative",
        )

        label_column_name = "label"
        input_column_name = "text"

        def dataset_transform(self, num_proc=None, **kwargs) -> None:
            # filter to only include label 1 positive and label 0 negative
            self.dataset = self.dataset.filter(
                lambda x: x[self.label_column_name] in [0, 1], num_proc=num_proc
            )
    ```

    Once we have the task we can then test to make sure that everything works as intended:

    ```python
    # ensure that the dataset can be loaded and transformed properly
    task = MyClassificationtask()
    task.load_data()

    print(task.dataset["test"][0])  # check one of the samples:
    # {'id': 1, 'text': 'shall yet be glad for him, and he shall bless', 'label': 1}

    # ensure that we can evaluate the model on the task
    mdl = mteb.get_model("mteb/baseline-random-encoder")
    results = mteb.evaluate(mdl, task)
    print(results[0].get_score())  # print the accuracy score of the random baseline
    # 0.49428571428571433
    ```

=== "Clustering"

    For our clustering task we use the [AlloProf](https://huggingface.co/datasets/mteb/AlloProfClusteringS2S.v2) dataset of French
    educational resources, where the titles of the resources are clustered by subject.

    The clustering task performs multiple experiments to get a more consistent estimate and reports the average. Here we set it to 10 experiments
    using 1000 samples, but typically you would set it higher. Using the default is also a reasonable idea.

    We can then implement the task as follows:

    ```python
    import mteb
    from mteb.abstasks import AbsTaskClustering


    class MyClusteringTask(AbsTaskClustering):
        metadata = mteb.TaskMetadata(  # minimal metadata
            name="MyClusteringTask",
            description="A dummy clustering task on French educational resources",
            main_score="v_measure",
            eval_langs=["fra-Latn"],
            eval_splits=["test"],
            type="Clustering",
            dataset={
                "path": "mteb/AlloProfClusteringS2S.v2",
                "revision": "c802b993cf2a8dcaeadb6f9cc8ccd364e251feaa",
            },
        )

        label_column_name = "labels"
        input_column_name = "sentences"
        n_clusters = 10  # number of clustering experiments to run
        max_documents_per_cluster = (
            1000  # numberof documents to sample per each clustering experiment
        )
    ```

    Once we have the task we can then test to make sure that everything works as intended:

    ```python
    # ensure that the dataset can be loaded and transformed properly
    task = MyClusteringTask()
    task.load_data()

    print(task.dataset["test"][3])  # check one of the samples:
    # {'sentences': 'Charles Darwin', 'labels': 6}

    # ensure that we can evaluate the model on the task
    mdl = mteb.get_model("mteb/baseline-random-encoder")
    results = mteb.evaluate(mdl, task)
    print(results[0].get_score())  # print the v_measure score of the random baseline
    # 0.253484514457549
    ```


=== "Retrieval"

    For our retrieval dataset we use the a dataset consisting of [android-related questions and answer](https://huggingface.co/datasets/mteb/CQADupstackAndroidRetrieval). The dataset consist of a corpus of questions and a set of queries, where each query has a set of relevant documents in the corpus. The goal is to retrieve the relevant documents for each query.

    ```python
    import mteb
    from mteb.abstasks import AbsTaskRetrieval


    class MyRetrievalTask(AbsTaskRetrieval):
        metadata = mteb.TaskMetadata(  # minimal metadata
            name="MyRetrievalTask",
            description="A dummy retrieval task on a community question-answering dataset on android-related questions.",
            main_score="ndcg_at_10",
            eval_langs=["eng-Latn"],
            eval_splits=["test"],
            type="Retrieval",
            dataset={
                "path": "mteb/CQADupstackAndroidRetrieval",
                "revision": "9be4c0e46342e8e3aff577a89b9a1ec9bc6b4af3",
            },
            prompt="Given a question, retrieve the most relevant question from the corpus.",
        )
    ```

    Once we have the task we can then test to make sure that everything works as intended:

    ```python
    # ensure that the dataset can be loaded without errors
    task = MyRetrievalTask()
    task.load_data()

    test_set = task.dataset["default"]["test"]  # default unless there are multiple subsets
    print(test_set["corpus"][0])  # print the first item in the corpus
    # {'id': '51829', 'title': 'How can show android tablet as a external storage to PC?', 'text': "I want to send files to android tablet ..."}
    print(test_set["queries"][0])  # print the first query
    # {'id': '11546', 'text': 'Android chroot ubuntu - is it possible to get ubuntu to recognise usb devices'}
    test_set["relevant_docs"]["11546"]  # print the relevant documents for the first query
    # {'18572': 1}

    # ensure that we can evaluate the model on the task
    mdl = mteb.get_model("mteb/baseline-random-encoder")
    results = mteb.evaluate(mdl, task)
    print(results[0].get_score())  # print the ndcg_at_10 score of the random baseline
    # 0.021194685839832323
    ```

    By default, queries are encoded with `PromptType.query` and documents with `PromptType.document`. For a symmetric
    task, e.g. one where queries and documents are both statutes, set `document_prompt_type = PromptType.query` on the task
    (or `query_prompt_type = PromptType.document`) so both sides get the same prompt.


=== "Multiple Choice Retrieval"

    A multiple choice retrieval task is a retrieval task where each query is only compared against a fixed set of
    candidate documents (the "choices") instead of the full corpus, and the goal is to pick the single correct one.
    This is expressed by populating the `top_ranked` split, which maps each query to the list of candidate document
    ids that should be ranked for it. Because there is exactly one correct choice per query, the main score is usually
    `accuracy` rather than `ndcg_at_10`.

    In practice the candidates are often already encoded in `relevant_docs` (with the correct choice(s) marked as
    relevant and the distractors as non-relevant), so we can build the `top_ranked` split from it in
    `dataset_transform`. Below we use the [BLINK](https://huggingface.co/datasets/mteb/blink-it2t-multi) dataset, where
    the model must retrieve the correct text answer given an image and a question:

    ```python
    from collections import defaultdict

    import mteb
    from mteb.abstasks import AbsTaskRetrieval


    class MyMultipleChoiceRetrievalTask(AbsTaskRetrieval):
        metadata = mteb.TaskMetadata(  # minimal metadata
            name="MyMultipleChoiceRetrievalTask",
            description="Retrieve the correct text answer based on images and specific retrieval instructions.",
            main_score="accuracy",  # accuracy since there is a single correct choice per query
            eval_langs=["eng-Latn"],
            eval_splits=["test"],
            type="VisionCentricQA",  # a retrieval-style type; use "Retrieval" for a text-only task
            category="it2t",
            modalities=["text", "image"],
            dataset={
                "path": "mteb/blink-it2t-multi",
                "revision": "772e1c8461c0dff10b32f52326d55a67f0d3ca94",
            },
        )

        def dataset_transform(self, **kwargs) -> None:
            # build the `top_ranked` (candidate) split from the relevant documents:
            # every scored document for a query - both the correct choice and the
            # distractors - becomes a candidate that gets ranked for that query.
            for subset, split_data in self.dataset.items():
                for split, dataset in split_data.items():
                    top_ranked = defaultdict(list)
                    for query_id, relevant in dataset["relevant_docs"].items():
                        for corpus_id, score in relevant.items():
                            top_ranked[query_id].append(corpus_id)
                    dataset["top_ranked"] = top_ranked
    ```

    Once we have the task we can then test to make sure that everything works as intended:

    ```python
    # ensure that the dataset can be loaded and transformed properly
    task = MyMultipleChoiceRetrievalTask()
    task.load_data()

    test_set = task.dataset["default"]["test"]  # default unless there are multiple subsets
    query_id = next(iter(test_set["relevant_docs"]))
    print(test_set["top_ranked"][query_id])  # the candidate documents ranked for this query
    # ['<candidate_id_1>', '<candidate_id_2>', ...]

    # ensure that we can evaluate a model on the task
    mdl = mteb.get_model("mteb/baseline-random-encoder")
    results = mteb.evaluate(mdl, task)
    print(results[0].get_score())  # print the accuracy score of the random baseline
    ```

=== "Zero-shot Classification"

    Zero-shot classification is implemented as a retrieval task: the inputs (e.g. images) are the queries, the
    candidate labels (e.g. "a photo of a cat.") are the corpus, and the qrels mark the correct label of each input
    as its only relevant document. Besides the retrieval metrics, classification metrics (`accuracy`, `f1`, ...) are
    reported, so `accuracy` is usually the main score. Below we use [CIFAR10](https://huggingface.co/datasets/mteb/CIFAR10ZeroShot):

    ```python
    import mteb
    from mteb.abstasks import AbsTaskRetrieval


    class MyZeroShotClassificationTask(AbsTaskRetrieval):
        # encode inputs and labels without a prompt type, like the other zero-shot classification tasks
        query_prompt_type = None
        document_prompt_type = None

        metadata = mteb.TaskMetadata(  # minimal metadata
            name="MyZeroShotClassificationTask",
            description="Classifying images from 10 classes.",
            main_score="accuracy",
            eval_langs=["eng-Latn"],
            eval_splits=["test"],
            type="ZeroShotClassification",
            category="i2t",  # image inputs (queries) are matched to text labels (corpus)
            modalities=["image", "text"],
            dataset={
                "path": "mteb/CIFAR10ZeroShot",
                "revision": "a56fb36de8a8d9d81dcf0f16554c3cb36f44e68b",
            },
        )
    ```

    Once we have the task we can then test to make sure that everything works as intended:

    ```python
    # ensure that the dataset can be loaded without errors
    task = MyZeroShotClassificationTask()
    task.load_data()

    test_set = task.dataset["default"]["test"]
    print(test_set["corpus"][0])  # the candidate labels
    # {'id': '0', 'text': 'a photo of a airplane.'}
    print(test_set["relevant_docs"]["0"])  # the correct label of the first image
    # {'3': 1}

    # ensure that we can evaluate the model on the task
    mdl = mteb.get_model("mteb/baseline-random-encoder")
    results = mteb.evaluate(mdl, task)
    print(results[0].get_score())  # print the accuracy score of the random baseline
    ```

    If your dataset is stored as inputs with a label column, convert it by building the corpus from the label names
    and a qrel from each input to its label, then push it with [`push_dataset_to_hub`][mteb.AbsTask.push_dataset_to_hub].

=== "Multilingual Semantic Similarity"

    We kick up the notch here an do a multilingual example using a [Indic Cross-lingual semantic similarity corpus](https://huggingface.co/datasets/mteb/IndicCrosslingualSTS). We will use just three of the languages as an example, but we can easily add more. The subsets on huggingface we will
    be using is "en-as", "en-bn", and "en-gu". The dataset consist of pairs of sentences between English and an Indic language which are rated based
    on their similarity on a score from 0-5.

    We will implement this as follows:

    ```python
    import mteb
    from mteb.abstasks import AbsTaskSTS


    class MySTSTask(AbsTaskSTS):
        metadata = mteb.TaskMetadata(  # minimal metadata
            name="MySTSTask",
            description="A dummy STS task on a cross-lingual dataset between English and 3 indic languages",
            main_score="spearman",
            # for multilingual tasks, we need to specify the eval_langs as a mapping between the huggingface subset (e.g. "en-as")
            # and their respective language codes in the dataset.
            eval_langs={
                "en-as": ["eng-Latn", "asm-Beng"],
                "en-bn": ["eng-Latn", "ben-Beng"],
                "en-gu": ["eng-Latn", "guj-Gujr"],
            },
            eval_splits=["test"],
            type="STS",
            dataset={
                "path": "mteb/IndicCrosslingualSTS",
                "revision": "217bb120770a619b091d77aa06421a770821b22b",
            },
        )

        column_names = ("sentence1", "sentence2")
        min_score = 0
        max_score = 5
    ```

    Once we have the task we can then test to make sure that everything works as intended:

    ```python
    # ensure that the dataset can be loaded without errors
    task = MySTSTask()
    task.load_data()

    print(task.dataset["en-gu"]["test"][0])  # check one of the samples:
    # {'sentence1': 'Akrund is a small village in Dhansura Taluka of Aravalli district of northern Gujarat in western India.', 'sentence2': 'રાહતલાવ ભારત દેશના પશ્ચિમ ભાગમાં આવેલા ગુજરાત રાજ્યના ચરોતર પ્રદેશમાં આવેલા આણંદ જિલ્લામાં આવેલા આણંદ તાલુકામાં આવેલું એક ગામ છે.', 'score': 1.0}

    # ensure that we can evaluate the model on the task
    mdl = mteb.get_model("mteb/baseline-random-encoder")
    results = mteb.evaluate(mdl, task)
    print(results[0].get_score())  # print the spearman score of the random baseline
    # 0.021194685839832323
    ```

=== "Multimodal Pair Classification"

    For multimodal PairClassification task, you need to specify columns types in `input1_column_name` & `input2_column_name` as a mapping `{column_name: modality}`, e.g.
    ```python
    input1_column_name = {"video_column_name": "video"}
    input2_column_name = {"audio_column_name": "audio"}
    ```
    Full example:
    ```python
    from mteb.abstasks import AbsTaskPairClassification
    from mteb.abstasks.task_metadata import TaskMetadata


    class VideoConPairClassification(AbsTaskPairClassification):
        metadata = TaskMetadata(
            name="VideoConPairClassification",
            description=(
                "Pair classification on the VideoCon dataset: "
                "determining whether a text caption correctly describes "
                "a video or is a semantically-plausible contrast caption "
                "(e.g. entity/action/attribute swaps, event order flips). "
                "Tests video-language alignment robustness."
            ),
            reference="https://arxiv.org/abs/2311.10111",
            dataset={
                "path": "zachz/VideoCon-PC",
                "revision": "b0cb7112a3edfccf8ae697602442a828712b056b",
            },
            type="VideoPairClassification",
            category="v2t",
            eval_splits=["test"],
            eval_langs=["eng-Latn"],
            main_score="max_ap",
            date=("2023-11-01", "2023-11-30"),
            domains=["Scene"],
            task_subtypes=["Caption Pairing"],
            license="mit",
            annotations_creators="LM-generated and reviewed",
            dialect=[],
            modalities=["video", "text"],
            sample_creation="LM-generated and verified",
            is_beta=True,
            bibtex_citation=r"""
    @article{bansal2023videocon,
      author = {Bansal, Hritik and Bitton, Yonatan and Szpektor, Idan and Chang, Kai-Wei and Grover, Aditya},
      journal = {arXiv preprint arXiv:2311.10111},
      title = {VideoCon: Robust Video-Language Alignment via Contrast Captions},
      year = {2023},
    }
    """,
        )

        input1_column_name = {"video": "video"}
        input2_column_name = {"text": "text"}
        label_column_name: str = "label"
    ```


??? example "Overwriting `load_data`"

    While we do not recommend overwriting `load_data` it can often be useful, when developing tasks and can also be used in conjunction with
    [`push_dataset_to_hub`][mteb.AbsTask.push_dataset_to_hub] to push datasets to the hub in the correct format.

    === "Classification"
         For our classification task we use a dummy dataset consisting of two samples with labels 0 and 1. We can implement the task as follows:
        ```python
        import mteb
        from mteb.abstasks import AbsTaskClassification


        class MyClassificationtask(AbsTaskClassification):
            metadata = mteb.TaskMetadata(  # minimal metadata
                name="MyClassificationTask",
                description="A dummy classification just for testing",
                main_score="accuracy",
                eval_langs=["eng-Latn"],
                eval_splits=["test"],
                type="Classification",
                dataset={"path": "na", "revision": "na"},
            )

            label_column_name = "label"
            input_column_name = "text"

            def load_data(self, num_proc=None, **kwargs) -> None:
                self.dataset = {
                    "test": [
                        {"text": "sample text 1", "label": 1},
                        {"text": "sample text 2", "label": 0},
                    ]
                }
                self.data_loaded = True
        ```
        which can then be run as follows:
        ```py
        task = MyClassificationtask()
        mdl = mteb.get_model("mteb/baseline-random-encoder")
        results = mteb.evaluate(mdl, task)
        ```
    === "Retrieval"
        Retrieval tasks often have a more complex structure, with a corpus, queries and relevant documents. Here we implement a dummy retrieval task with a small corpus and a few queries.
        ```python
        import mteb
        from mteb.abstasks import AbsTaskRetrieval
        from mteb.abstasks.retrieval_dataset_loaders import RetrievalSplitData
        from datasets import Dataset


        class MyRetrievalTask(AbsTaskRetrieval):
            metadata = mteb.TaskMetadata(  # minimal metadata
                name="MyRetrievalTask",
                description="A dummy retrieval task on a community question-answering dataset on android-related questions.",
                main_score="ndcg_at_10",
                eval_langs=["eng-Latn"],
                eval_splits=["test"],
                type="Retrieval",
                dataset={
                    "path": "mteb/CQADupstackAndroidRetrieval",
                    "revision": "9be4c0e46342e8e3aff577a89b9a1ec9bc6b4af3",
                },
                prompt="Given a question, retrieve the most relevant question from the corpus.",
            )

            def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
                # corpus should have `id` and (`text` + `title`)/`image`/`audio` or any combination of these columns
                corpus = Dataset.from_dict(
                    {
                        "id": ["doc1", "doc2", "doc3"],
                        "text": [
                            "This is the first document.",
                            "This is the second document.",
                            "This is the third document.",
                        ],
                        "title": ["Doc 1", "Doc 2", "Doc 3"],
                    }
                )

                # queries should have `id` and `text`/`image`/`audio` or any combination of these columns
                queries = Dataset.from_dict(
                    {
                        "id": ["query1", "query2"],
                        "text": [
                            "What is the first document about?",
                            "What is the second document about?",
                        ],
                    }
                )

                # qrels should be a dictionary `dict[query_id][document_id] = relevance_score`
                qrels = {
                    "query1": {"doc1": 1, "doc2": 0, "doc3": 0},
                    "query2": {"doc1": 0, "doc2": 1, "doc3": 0},
                }

                # for reranking only
                # should be a dictionary `dict[query_id] = [document_id1, document_id2, ...]` with the top ranked documents
                top_ranked = {
                    "query1": ["doc1", "doc2", "doc3"],
                    "query2": ["doc2", "doc1", "doc3"],
                }

                self.dataset = {
                    "default": {
                        "test": RetrievalSplitData(
                            corpus=corpus,
                            queries=queries,
                            relevant_docs=qrels,
                            top_ranked=top_ranked,  # only for reranking
                        )
                    }
                }
        ```
        which can then be run as follows:
        ```py
        task = MyRetrievalTask()
        mdl = mteb.get_model("mteb/baseline-random-encoder")
        results = mteb.evaluate(mdl, task)
        ```


### Filling out the TaskMetadata

To run a task locally you do not necessarily need to fill out all the fields in the `TaskMetadata`, but if you want to include the dataset in
`mteb` we require that all fields are filled out. This is to ensure that we have enough information about the dataset to be able to include it in the benchmark and to make it easier for users to understand the dataset and its characteristics.

If you are making a PR, feel free to leave fields as `None` if you are unsure about how to fill. You can always ask about it during the PR.

Here is an example of how to fill out the `TaskMetadata` for the poem sentiment classification dataset, we implemented above and which is also
available within `mteb` as `PoemSentimentClassification.v2`, for more details about the fields see the [TaskMetadata documentation](../api/task.md#metadata).

```python
TaskMetadata(
    name="PoemSentimentClassification.v2",
    # description should provide a concise overview of the dataset
    description="Poem Sentiment consists of poem verses from Project Gutenberg annotated for sentiment using the labels negative (0), positive (1), no_impact (2), and mixed (3). This version was corrected as part of [pull request](https://github.com/embeddings-benchmark/mteb/pull/2900) to fix common issues in the original dataset, including removing duplicates and train-test leakage.",
    reference="https://arxiv.org/abs/2011.02686",
    dataset={
        "path": "mteb/poem_sentiment",
        "revision": "9fdc57b89ccc09a8d9256f376112d626878e51a7",
    },
    type="Classification",
    category="t2c",  # text-2-class
    modalities=["text"],
    eval_splits=["validation", "test"],
    eval_langs=["eng-Latn"],
    main_score="accuracy",
    date=(
        "1700-01-01",
        "1900-01-01",
    ),  # a very rough guess of the date range of the poems, we do not have exact dates for all poems
    domains=["Written", "Fiction", "Poetry"],
    task_subtypes=["Sentiment/Hate speech"],  # if no subtypes match then just use []
    license="cc-by-4.0",
    annotations_creators="human-annotated",
    dialect=[
        "en-US",
        "en-GB",
    ],  # dialects is often unknown if so just use []
    sample_creation="found",  # the text was not created for the purpose of the dataset, but rather found and annotated
    adapted_from=[
        "PoemSentimentClassification"
    ],  # Previous version of the dataset, can be None
    bibtex_citation=r"""
@misc{sheng2020investigating,
  archiveprefix = {arXiv},
  author = {Emily Sheng and David Uthus},
  eprint = {2011.02686},
  primaryclass = {cs.CL},
  title = {Investigating Societal Biases in a Poetry Composition System},
  year = {2020},
}
""",
)
```


### Pushing the dataset to the hub

Once a dataset is added to the repository, it can be pushed to the hub using the [`push_dataset_to_hub`][mteb.AbsTask.push_dataset_to_hub] method. This will reupload the dataset to the hub in the correct format and with all the processing applied. This means that
if you have done some processing in the `dataset_transform` method, this will be reflected in the dataset pushed to the hub.
You can then update class to utilize the new dataset on the hub and remove the `dataset_transform` method. This avoid the need to do the processing every time the dataset is loaded, which can be time consuming for large datasets.

```python
import mteb


class MyTask(...): ...


task = MyTask()
repo_name = f"myorg/{task.metadata.name}"
# Push the dataset to the Hub
task.push_dataset_to_hub(repo_name)
```


## Create a Pull Request

Once you have your task you can create a pull request (PR) to the main repository. To do so place task inside the [`mteb/tasks`](https://github.com/embeddings-benchmark/mteb/tree/main/mteb/tasks) directory, and make sure to import the task in the `__init__.py` file in the same directory.


### Calculate descriptive statistics

Before creating a pull request, it is important to calculate some descriptive statistics about the dataset. This is to ensure that the dataset is not too small, does not contain duplicates and that the documents are not too short. This is important to ensure that the dataset is of high quality and that it can be used to evaluate models in a meaningful way.

To calculate the descriptive statistics, you can run [`task.calculate_descriptive_statistics()`][mteb.AbsTask.calculate_descriptive_statistics].
By default, this method caches the results and loads them from cache on subsequent calls. To recalculate the statistics (overwriting the cached results), use the `overwrite_results=True`.

If the statistics show that the dataset does contain duplicates, very short documents or other quality concerns, see [Cleaning task data](../get_started/advanced_usage/cleaning_task_data.md) for how to find and remove them.


### Improving or cleaning a task

If a dataset needs cleaning, everyone benefits from fixing it once rather than in each user's script. Submit the
cleaned data as a **new version of the task** rather than as scores. A new version:

- bumps the version suffix of the task name, so `MassiveIntentClassification` becomes `MassiveIntentClassification.v2`. The suffix replaces rather than accumulates, so a task already at `.v2` becomes `.v3`.
- points `adapted_from` at the task it was derived from, and sets `superseded_by` on every older version so that users of those are warned towards the current one.
- fills out its own `TaskMetadata` and descriptive statistics, following the sections above.

A task cleaned locally carries a name recording what was done to it, such as
`MassiveIntentClassification (remove_duplicates)`. That name is for your own runs; a contributed version takes a
version id instead, so it can be evaluated and compared like any other task in `mteb`.

Use [`push_dataset_to_hub`][mteb.AbsTask.push_dataset_to_hub] to upload the cleaned data.
`scripts/data/clean_and_update_tasks.py` automates the version bump, including finding the highest existing
version and setting `superseded_by` on the older classes.

That way the fix keeps its own identity, and results on the old and the new version remain distinguishable.


### Common review issues

??? tip "Check these before you open a PR"

    - **License**: Check the license at the original source of the data and make sure it permits redistribution. The license of a dataset doesn't always cover the underlying data, e.g. FineWeb's ODC-BY covers the collection, not the web pages in it.
    - **Quality**: Check for labels leaking through the text, file names, recording conditions or speaker identity, and for overlap between train and test. Our tests catch only some of these.
    - **Novelty**: Check that `mteb` doesn't already have a task built on the same data.
    - **Format**: Upload the data already in the [`mteb` format](#pushing-the-dataset-to-the-hub), so `load_data` and `dataset_transform` aren't needed. If you converted or sampled it, include the script and say how many rows were dropped and why.
    - **Evaluation**: Don't override evaluation methods or add model-specific code to a task. If a task needs new evaluation behaviour, open an issue first.
    - **Existing tasks**: Don't change the data or scoring of an existing task or benchmark, as this breaks reproducibility. Add a [new version](#improving-or-cleaning-a-task) instead.
    - **Metadata**: Fill the fields as described in [`TaskMetadata`][mteb.TaskMetadata], and run `make format-citation-keys format-citations` after adding a citation.

### Submit a Pull Request

Once added, here is a checklist to ensure that everything works before you submit the PR:

```markdown
- [ ] I have outlined why this dataset is filling an existing gap in `mteb`
- [ ] I have tested that the dataset runs with the `mteb` package.
- [ ] I have run the following models on the task (adding the results to the pr). These can be run using the `mteb evaluate -m {model_name} -t {task_name}` command.
  - [ ] `mteb/baseline-random-encoder`
  - [ ] `intfloat/multilingual-e5-small` or another small model
- [ ] I have checked that the performance is neither trivial (close to perfect scores) nor random.
- [ ] I have considered the size of the dataset and reduced it if it is too big (e.g. 2048 examples for binary classification)
- [ ] I reproduced scores from the original paper (if applicable) and added them to the PR description for reference.
```

An easy way to test it is using:

=== "Python"
    ```python
    import mteb

    # sample model:
    model = mteb.get_model("mteb/baseline-random-encoder")
    task = mteb.get_task("{name of your task}")

    results = mteb.evaluate(model, task)
    ```
=== "CLI"
    ```bash
    mteb evaluate -m mteb/baseline-random-encoder -t {name of your task}
    ```


Once submitted the PR will be reviewed by one of the organizers or contributors who might ask you to change things. Once the PR is approved the dataset will be added into the main repository.
