from __future__ import annotations

import datetime
import json
from unittest.mock import MagicMock, patch

import mteb
from mteb.abstasks import AbsTaskRetrieval
from mteb.cache import LoadExperimentEnum, ResultCache
from mteb.results import TaskResult


def _make_fake_eval_side_effect(calls: list[tuple[str, str]]):
    def _side_effect(model, task, **kwargs):
        split = task.eval_splits[0]
        subset = task.hf_subsets[0]
        calls.append((task.metadata.name, split))
        return TaskResult.from_task_results(
            task,
            {split: {subset: {"languages": ["eng-Latn"], "main_score": 0.5}}},
            evaluation_time=0.1,
            kg_co2_emissions=None,
            date=datetime.datetime.now(tz=datetime.UTC),
        )

    return _side_effect


def test_retrieval_cache_isolation_and_hit_metadata(tmp_path):
    cache = ResultCache(cache_path=tmp_path)
    retrieval_task = next(
        t
        for t in mteb.get_tasks(task_types=["Retrieval"])
        if isinstance(t, AbsTaskRetrieval)
    )
    meta = mteb.get_model_meta("sentence-transformers/all-MiniLM-L6-v2")
    model = MagicMock()
    model.mteb_model_meta = meta

    calls: list[tuple[str, str]] = []
    subset = retrieval_task.hf_subsets[0]

    with (
        patch(
            "mteb.models.search_encoder_index.search_indexes.weaviate_search_index.WeaviateSearchIndex",
            return_value=MagicMock(),
        ),
        patch.object(retrieval_task, "load_data"),
        patch.object(retrieval_task, "unload_data"),
        patch.object(
            retrieval_task,
            "evaluate",
            side_effect=lambda *args, **kwargs: (
                calls.append((retrieval_task.metadata.name, kwargs.get("split", "") or "eval"))
                or {subset: {"languages": ["eng-Latn"], "main_score": 0.5}}
            ),
        ),
    ):
        # 1. Default retrieval run -> base path
        res_default_1 = mteb.evaluate(
            model, retrieval_task, cache=cache, search_index="default", show_progress_bar=False
        )
        assert len(calls) == 1
        assert res_default_1.experiment_name is None

        # 2. Repeat default retrieval -> cache hit (no new evaluate call)
        res_default_hit = mteb.evaluate(
            model, retrieval_task, cache=cache, search_index="default", show_progress_bar=False
        )
        assert len(calls) == 1
        assert res_default_hit.experiment_name is None

        # 3. Weaviate retrieval run -> isolated experiment path, does NOT hit default cache
        res_weav_1 = mteb.evaluate(
            model, retrieval_task, cache=cache, search_index="weaviate", show_progress_bar=False
        )
        assert len(calls) == 2
        assert res_weav_1.experiment_name == "search_index_weaviate"
        assert res_weav_1.model_meta is not None
        assert (res_weav_1.model_meta.experiment_kwargs or {}).get("search_index") == "weaviate"

        # 4. Repeat weaviate retrieval -> cache hit + preserves experiment metadata
        res_weav_hit = mteb.evaluate(
            model, retrieval_task, cache=cache, search_index="weaviate", show_progress_bar=False
        )
        assert len(calls) == 2
        assert res_weav_hit.experiment_name == "search_index_weaviate"
        assert res_weav_hit.model_meta is not None
        assert (res_weav_hit.model_meta.experiment_kwargs or {}).get("search_index") == "weaviate"

        # 5. Back to default retrieval -> still hits default cache (no cross-contamination)
        res_default_2 = mteb.evaluate(
            model, retrieval_task, cache=cache, search_index="default", show_progress_bar=False
        )
        assert len(calls) == 2
        assert res_default_2.experiment_name is None

    weaviate_meta = meta.model_copy(
        update={"experiment_kwargs": {"search_index": "weaviate"}},
        deep=True,
    )
    weaviate_path = cache.get_task_result_path(retrieval_task.metadata.name, weaviate_meta)
    assert "experiments" in weaviate_path.parts
    run_settings_lines = [
        json.loads(line)
        for line in (weaviate_path.parent / "run_settings.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert any(entry.get("search_index") == "weaviate" for entry in run_settings_lines)

    no_exp = cache.load_results(
        models=[meta],
        tasks=[retrieval_task.metadata.name],
        load_experiments=LoadExperimentEnum.NO_EXPERIMENTS,
        include_remote=False,
    )
    all_exp = cache.load_results(
        models=[meta],
        tasks=[retrieval_task.metadata.name],
        load_experiments=LoadExperimentEnum.MATCH_NAME,
        include_remote=False,
    )
    assert len(no_exp.model_results) == 1
    assert len(all_exp.model_results) == 2


def test_non_retrieval_task_shares_cache_across_search_index(tmp_path):
    cache = ResultCache(cache_path=tmp_path)
    sts_task = next(iter(mteb.get_tasks(task_types=["STS"])))
    meta = mteb.get_model_meta("sentence-transformers/all-MiniLM-L6-v2")
    model = MagicMock()
    model.mteb_model_meta = meta

    eval_count = 0
    subsets = list(sts_task.hf_subsets)

    def _fake_eval(*args, **kwargs):
        nonlocal eval_count
        eval_count += 1
        requested = kwargs.get("subsets_to_run") or subsets
        return {
            ss: {"languages": ["eng-Latn"], "main_score": 0.7}
            for ss in requested
        }
    
    with (
        patch(
            "mteb.models.search_encoder_index.search_indexes.weaviate_search_index.WeaviateSearchIndex",
            return_value=MagicMock(),
        ),
        patch.object(sts_task, "load_data"),
        patch.object(sts_task, "unload_data"),
        patch.object(sts_task, "evaluate", side_effect=_fake_eval),
    ):
        r1 = mteb.evaluate(
            model, sts_task, cache=cache, search_index="default", show_progress_bar=False
        )
        calls_after_r1 = eval_count
        assert calls_after_r1 == len(subsets)
        r2 = mteb.evaluate(
            model, sts_task, cache=cache, search_index="weaviate", show_progress_bar=False
        )
        assert eval_count == calls_after_r1

    assert r1.experiment_name is None
    assert r2.experiment_name is None
    sts_path = cache.get_task_result_path(sts_task.metadata.name, meta)
    assert sts_path.exists()
    assert "experiments" not in sts_path.parts