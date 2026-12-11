"""evkb - a retrieval-augmented question answering system over EV hardware documents.

Public surface:

    from evkb.index import SparseIndex
    from evkb.retrieve import HybridRetriever
    from evkb.answer import AnswerEngine
"""

from .answer import Answer, AnswerEngine, Citation
from .chunk import Chunk, chunk_document, chunk_documents
from .corpus import load_documents, load_manifest
from .index import IndexConfig, SparseIndex
from .retrieve import GuardrailConfig, Hit, HybridRetriever, RetrievalResult

__version__ = "0.1.0"

__all__ = [
    "Answer",
    "AnswerEngine",
    "Chunk",
    "Citation",
    "GuardrailConfig",
    "Hit",
    "HybridRetriever",
    "IndexConfig",
    "RetrievalResult",
    "SparseIndex",
    "chunk_document",
    "chunk_documents",
    "load_documents",
    "load_manifest",
]
