import json
from copy import deepcopy
from pathlib import Path

import pytest

import mteb
from mteb.mocks.mock_tasks import MockRetrievalTask
from mteb.models import SearchEncoderWrapper
from mteb.models.model_meta import ScoringFunction
from mteb.models.search_encoder_index import WeaviateSearchIndex


def _weaviate_available() -> bool:
    try:
        import weaviate

        client = weaviate.connect_to_local()
        ready = client.is_ready()
        client.close()
        return bool(ready)
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _weaviate_available(),
    reason="Local Weaviate instance is not reachable on localhost:8080/50051",
)


@pytest.mark.parametrize(
    "similarity",
    [ScoringFunction.COSINE],
)
def test_weaviate_retrieval_backend(similarity: ScoringFunction, tmp_path: Path) -> None:
    pytest.importorskip("weaviate", reason="weaviate-client is not installed")
    task = MockRetrievalTask()
    model = mteb.get_model("mteb/baseline-random-encoder")
    model_meta = deepcopy(model.mteb_model_meta).model_copy(
        update={"similarity_fn_name": similarity}
    )
    model.mteb_model_meta = model_meta

    backend = WeaviateSearchIndex()
    try:
        wrapper = SearchEncoderWrapper(model, index_backend=backend)

        python_predictions_dir = tmp_path / "python_predictions"
        weaviate_predictions_dir = tmp_path / "weaviate_predictions"

        python_results = mteb.evaluate(
            model,
            task,
            prediction_folder=python_predictions_dir,
            cache=None,
        )
        weaviate_results = mteb.evaluate(
            wrapper,
            task,
            prediction_folder=weaviate_predictions_dir,
            cache=None,
        )

        assert weaviate_results.task_results[0].get_score() == pytest.approx(
            python_results.task_results[0].get_score()
        )

        with task._predictions_path(python_predictions_dir).open(
            encoding="utf-8"
        ) as f:
            python_preds = json.load(f)["default"]["test"]

        with task._predictions_path(weaviate_predictions_dir).open(
            encoding="utf-8"
        ) as f:
            weaviate_preds = json.load(f)["default"]["test"]

        assert sorted(python_preds.keys()) == sorted(weaviate_preds.keys())
        for qid in sorted(python_preds.keys()):
            assert set(python_preds[qid].keys()) == set(weaviate_preds[qid].keys())
            for doc_id in python_preds[qid]:
                assert weaviate_preds[qid][doc_id] == pytest.approx(
                    python_preds[qid][doc_id], rel=1e-4, abs=1e-4
                )
    finally:
        backend.close()