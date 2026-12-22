from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mteb.models.protocols import EncoderProtocol

    from .search_indexes.faiss_search_index import FaissSearchIndex
    from .search_indexes.weaviate_search_index import WeaviateSearchIndex

__all__ = ["FaissSearchIndex", "WeaviateSearchIndex", "resolve_search_index"]


def __getattr__(name: str) -> Any:
    """Lazily expose optional search-index implementations."""
    if name == "FaissSearchIndex":
        from .search_indexes.faiss_search_index import FaissSearchIndex

        return FaissSearchIndex
    if name == "WeaviateSearchIndex":
        from .search_indexes.weaviate_search_index import WeaviateSearchIndex

        return WeaviateSearchIndex
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def resolve_search_index(
    backend: str | None,
    model: EncoderProtocol,
) -> FaissSearchIndex | WeaviateSearchIndex | None:
    if backend is None or backend in ("default", "python"):
        return None
    if backend == "faiss":
        from .search_indexes.faiss_search_index import FaissSearchIndex

        return FaissSearchIndex(model)
    if backend == "weaviate":
        from .search_indexes.weaviate_search_index import WeaviateSearchIndex

        return WeaviateSearchIndex()
    raise ValueError(
        f"Unknown search index backend: {backend!r}. "
        "Expected one of: default, python, faiss, weaviate."
    )