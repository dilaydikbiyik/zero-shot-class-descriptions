"""
Embedding Service for Keyword Extraction

Provides embeddings for texts and sector descriptions using
sentence-transformers for multilingual support.
"""

import hashlib
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class EmbeddingService:
    """
    Service for generating and managing embeddings using SentenceTransformers.

    Supports multilingual embeddings for German, Turkish, and English.
    """

    def __init__(
        self,
        model_name: str = "paraphrase-multilingual-MiniLM-L12-v2",
        cache_dir: Optional[str] = None,
        device: str = "cpu"
    ):
        """
        Initialize the embedding service.

        Args:
            model_name: Name of the SentenceTransformer model
            cache_dir: Directory to cache embeddings
            device: Device to use ('cpu' or 'cuda')
        """
        self.model_name = model_name
        self.cache_dir = cache_dir or "data/cache"
        self.device = device

        Path(self.cache_dir).mkdir(parents=True, exist_ok=True)

        logger.info(f"Loading model: {model_name}")
        self.model = SentenceTransformer(model_name, device=device)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        logger.info(f"Model loaded. Embedding dimension: {self.embedding_dim}")

        # Cache for embeddings
        self._embedding_cache: Dict[str, np.ndarray] = {}
        self._load_cache()

    def embed_text(self, text: str, use_cache: bool = True) -> np.ndarray:
        """
        Generate embedding for a single text.

        Args:
            text: Text to embed
            use_cache: Whether to use cached embedding if available

        Returns:
            Embedding vector (ndarray)
        """
        cache_key = self._get_cache_key(text)

        if use_cache and cache_key in self._embedding_cache:
            return self._embedding_cache[cache_key]

        embedding = self.model.encode(text, convert_to_numpy=True)

        # Store in cache
        if use_cache:
            self._embedding_cache[cache_key] = embedding

        return embedding

    def embed_texts(
        self,
        texts: List[str],
        batch_size: int = 32,
        use_cache: bool = True,
        show_progress: bool = False
    ) -> List[np.ndarray]:
        """
        Generate embeddings for multiple texts in batches.

        Args:
            texts: List of texts to embed
            batch_size: Batch size for encoding
            use_cache: Whether to use cached embeddings
            show_progress: Whether to show progress bar

        Returns:
            List of embedding vectors
        """
        if not texts:
            return []

        if not use_cache:
            encoded = self.model.encode(
                texts,
                batch_size=batch_size,
                convert_to_numpy=True,
                show_progress_bar=show_progress,
            )
            return [np.asarray(vec) for vec in encoded]

        keys = [self._get_cache_key(t) for t in texts]
        uncached_keys: List[str] = []
        uncached_texts: List[str] = []
        seen_uncached = set()

        for key, text in zip(keys, texts):
            if key not in self._embedding_cache and key not in seen_uncached:
                seen_uncached.add(key)
                uncached_keys.append(key)
                uncached_texts.append(text)

        if uncached_texts:
            encoded = self.model.encode(
                uncached_texts,
                batch_size=batch_size,
                convert_to_numpy=True,
                show_progress_bar=show_progress,
            )
            for key, vec in zip(uncached_keys, encoded):
                self._embedding_cache[key] = np.asarray(vec)

        return [self._embedding_cache[key] for key in keys]

    def similarity(
        self,
        embedding1: np.ndarray,
        embedding2: np.ndarray,
        metric: str = "cosine"
    ) -> float:
        """
        Calculate similarity between two embeddings.

        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector
            metric: Similarity metric ('cosine', 'euclidean')

        Returns:
            Similarity score
        """
        v1 = np.asarray(embedding1, dtype=np.float64).ravel()
        v2 = np.asarray(embedding2, dtype=np.float64).ravel()

        if metric == "cosine":
            denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
            if denom == 0.0:
                return 0.0
            return float(np.dot(v1, v2) / denom)

        if metric == "euclidean":
            distance = float(np.linalg.norm(v1 - v2))
            return float(1.0 / (1.0 + distance))

        raise ValueError(f"Unknown metric: {metric}")

    def cosine_similarities(
        self,
        query: np.ndarray,
        candidates: np.ndarray,
        candidates_normalized: bool = False,
    ) -> np.ndarray:
        """Compute cosine similarities between query vector(s) and candidate rows.

        Args:
            query: 1D vector of shape ``(D,)`` or 2D matrix of shape ``(N, D)``
            candidates: 2D matrix of shape ``(M, D)``
            candidates_normalized: Set True if rows of *candidates* already have
                unit L2 norm (or zero norm)

        Returns:
            1D array of shape ``(M,)`` for a 1D query, or 2D ``(N, M)`` for a 2D query
        """
        cand = np.asarray(candidates, dtype=np.float64)
        if cand.size == 0:
            q_arr = np.asarray(query, dtype=np.float64)
            return np.empty((q_arr.shape[0], 0), dtype=np.float64) if q_arr.ndim == 2 else np.empty(0, dtype=np.float64)

        if not candidates_normalized:
            cand_norms = np.linalg.norm(cand, axis=1, keepdims=True)
            cand = np.divide(cand, cand_norms, out=np.zeros_like(cand), where=cand_norms > 0.0)

        q = np.asarray(query, dtype=np.float64)
        # Transformer forward passes can leave a sticky FPE flag in BLAS on
        # Apple Silicon; guard the matmul and explicitly verify finiteness.
        if q.ndim == 1:
            q_norm = float(np.linalg.norm(q))
            if q_norm == 0.0:
                return np.zeros(cand.shape[0], dtype=np.float64)
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                out = cand @ (q / q_norm)
            if not np.isfinite(out).all():
                raise ValueError("Non-finite cosine similarity encountered")
            return out

        q_norms = np.linalg.norm(q, axis=1, keepdims=True)
        q_unit = np.divide(q, q_norms, out=np.zeros_like(q), where=q_norms > 0.0)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            out = q_unit @ cand.T
        if not np.isfinite(out).all():
            raise ValueError("Non-finite cosine similarity encountered")
        return out

    def _get_cache_key(self, text: str) -> str:
        """Generate model-scoped SHA-256 cache key for text."""
        payload = f"{self.model_name}\0{text}".encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def _load_cache(self):
        """Load cached embeddings from disk without pickle deserialization."""
        cache_file = os.path.join(self.cache_dir, "embeddings.npz")
        try:
            if os.path.exists(cache_file):
                with np.load(cache_file, allow_pickle=False) as data:
                    if "keys" in data and "vectors" in data:
                        keys = data["keys"].tolist()
                        vectors = data["vectors"]
                        self._embedding_cache = {
                            str(k): np.asarray(v) for k, v in zip(keys, vectors)
                        }
                        logger.info(f"Loaded {len(self._embedding_cache)} cached embeddings")
        except Exception as e:
            logger.warning(f"Could not load cache: {e}")

    def save_cache(self) -> None:
        """Persist the in-memory embedding cache atomically without pickle."""
        if not self._embedding_cache:
            return
        cache_file = os.path.join(self.cache_dir, "embeddings.npz")
        tmp_file = os.path.join(self.cache_dir, ".embeddings.tmp.npz")
        try:
            Path(self.cache_dir).mkdir(parents=True, exist_ok=True)
            keys = np.array(list(self._embedding_cache.keys()), dtype=str)
            vectors = np.stack([np.asarray(v) for v in self._embedding_cache.values()])
            np.savez(tmp_file, keys=keys, vectors=vectors)
            os.replace(tmp_file, cache_file)
            logger.info(f"Saved {len(self._embedding_cache)} cached embeddings")
        except Exception as e:
            if os.path.exists(tmp_file):
                try:
                    os.remove(tmp_file)
                except OSError:
                    pass
            logger.warning(f"Could not save cache: {e}")
