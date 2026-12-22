from __future__ import annotations

import logging
import time
import uuid
from typing import TYPE_CHECKING,Any,cast

import numpy as np

from mteb._requires_package import _is_package_available

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from mteb.types import Array, TopRankedDocumentsType

logger = logging.getLogger(__name__)

class WeaviateSearchIndex:
    """Weaviate HNSW backend implementing IndexEncoderSearchProtocol."""

    def __init__(
        self,
        *,
        host: str = "localhost",
        http_port: int = 8080,
        grpc_port: int = 50051,
        readiness_timeout_s: float = 30.0,
        collection_prefix: str = "MtebCorpus",
    ) -> None:
        if not _is_package_available("weaviate"):
            raise ImportError(
                "weaviate-client is required for WeaviateSearchIndex. "
                "Install it with `pip install weaviate-client`."
            )

        import weaviate
        from weaviate.classes.config import Configure, DataType, Property
        from weaviate.classes.query import MetadataQuery

        self._configure = Configure
        self._data_type = DataType
        self._property = Property
        self._metadata_query = MetadataQuery

        self.collection_prefix = collection_prefix
        self.client = weaviate.connect_to_local(
            host=host,
            port=http_port,
            grpc_port=grpc_port,
        )
        self._wait_until_ready(readiness_timeout_s)
        self.idxs: list[str] = []
        self._doc_id_to_idx: dict[str, int] = {}
        self._collection_name: str | None = None

    def _wait_until_ready(self, timeout_s: float) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.client.is_ready():
                return
            time.sleep(0.5)
        raise RuntimeError(f"Weaviate did not become ready within {timeout_s}s.")

    @staticmethod
    def _prepare_embeddings(embeddings: Array) -> NDArray[np.float32]:
        import torch

        if isinstance(embeddings, torch.Tensor):
            vectors = (
                embeddings.detach()
                .to(device="cpu", dtype=torch.float32, copy=True)
                .numpy()
            )
        else:
            vectors = np.asarray(embeddings, dtype=np.float32)
        return cast("NDArray[np.float32]", vectors)

    def add_documents(self, embeddings: Array, idxs: list[str]) -> None:
        vectors = self._prepare_embeddings(embeddings)
        doc_ids = [str(doc_id) for doc_id in idxs]
        if vectors.ndim != 2 or vectors.shape[0] != len(doc_ids):
            raise ValueError("Embeddings must be 2D and match idxs length.")

        self.clear()
        self.idxs = doc_ids
        self._doc_id_to_idx = {doc_id: i for i, doc_id in enumerate(doc_ids)}
        self._collection_name = f"{self.collection_prefix}_{uuid.uuid4().hex[:12]}"

        collection = self.client.collections.create(
            name=self._collection_name,
            properties=[self._property(name="doc_id", data_type=self._data_type.TEXT)],
            vector_config=self._configure.Vectors.self_provided(),
        )

        with collection.batch.dynamic() as batch:
            for doc_id, vec in zip(doc_ids, vectors, strict=True):
                batch.add_object(
                    properties={"doc_id": doc_id},
                    vector=vec.tolist(),
                )

        failed: list[Any] = collection.batch.failed_objects
        if failed:
            raise RuntimeError(
                f"Weaviate batch import failed for {len(failed)} objects."
            )

    def search(
        self,
        embeddings: Array,
        top_k: int,
        similarity_fn: Callable[[Array, Array], Array],
        top_ranked: TopRankedDocumentsType | None = None,
        query_idx_to_id: dict[int, str] | None = None,
    ) -> tuple[list[list[float]], list[list[int]]]:
        if top_ranked is not None:
            raise NotImplementedError(
                "Reranking (top_ranked) is not yet implemented for WeaviateSearchIndex."
            )
        if self._collection_name is None:
            raise ValueError("No index built. Call add_documents() first.")

        queries = self._prepare_embeddings(embeddings)
        collection = self.client.collections.get(self._collection_name)

        all_scores: list[list[float]] = []
        all_indices: list[list[int]] = []

        for q_vec in queries:
            resp = collection.query.near_vector(
                near_vector=q_vec.tolist(),
                limit=min(top_k, len(self.idxs)),
                return_properties=["doc_id"],
                return_metadata=self._metadata_query(distance=True),
            )
            scores: list[float] = []
            indices: list[int] = []
            for obj in resp.objects:
                doc_id = str(obj.properties.get("doc_id", ""))
                corpus_idx = self._doc_id_to_idx.get(doc_id)
                if corpus_idx is None:
                    continue
                indices.append(corpus_idx)
                dist = obj.metadata.distance if obj.metadata else None
                scores.append(1.0-float(dist) if dist is not None else 0.0)
            all_scores.append(scores)
            all_indices.append(indices)

        return all_scores, all_indices

    def clear(self) -> None:
        if self._collection_name and self.client.collections.exists(
            self._collection_name
        ):
            self.client.collections.delete(self._collection_name)
        self._collection_name = None
        self._doc_id_to_idx = {}
        self.idxs = []

    def close(self) -> None:
        self.clear()
        self.client.close()