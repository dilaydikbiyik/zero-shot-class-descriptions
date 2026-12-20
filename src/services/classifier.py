"""
Sector Classifier Service

Classifies business descriptions into sectors using embedding similarity.
"""

from models.taxonomy import load_sectors
import logging
from typing import Dict, List, Optional, Tuple
import numpy as np

logger = logging.getLogger(__name__)


class SectorClassifier:
    """
    Sector classification service using embedding-based similarity.

    Predicts the most likely sector(s) for a business description.
    """

    def __init__(
        self,
        embedding_service,
        sectors_file: str = "data/taxonomy/sectors.json",
        confidence_threshold: float = 0.5
    ):
        """
        Initialize the sector classifier.

        Args:
            embedding_service: Initialized EmbeddingService instance
            sectors_file: Path to sectors configuration file
            confidence_threshold: Minimum confidence score (0-1)
        """
        self.embedding_service = embedding_service
        self.sectors_file = sectors_file
        self.confidence_threshold = confidence_threshold

        self.sectors_info = self._load_sectors_info()
        logger.info(f"Loaded {len(self.sectors_info)} sectors")

        self.sector_embeddings = self._build_sector_embeddings()
        self._sector_codes: Tuple[str, ...] = ()
        self._sector_matrix: Optional[np.ndarray] = None
        self._sector_matrix_fingerprint: Optional[Tuple] = None
        self._sync_sector_matrix()
        logger.info(f"Built embeddings for {len(self.sector_embeddings)} sectors")

    def _load_sectors_info(self) -> Dict[str, dict]:
        """
        Load sector information from JSON file.

        Returns:
            Dictionary mapping sector codes to sector info
        """
        return load_sectors(self.sectors_file)

    def _build_sector_embeddings(self) -> Dict[str, np.ndarray]:
        """
        Build embeddings for sector descriptions.

        Each sector vector is the average of:
          1. The name + description embedding
          2. The seed-keywords-only embedding (all seeds, not just 10)

        Averaging the two gives more discriminative power to narrow sectors
        (e.g. dental within Health-Q) whose seeds are very specific.

        Returns:
            Dictionary mapping sector codes to embeddings
        """
        if not self.sectors_info:
            return {}

        codes = list(self.sectors_info.keys())
        desc_texts: List[str] = []
        seed_entries: List[Tuple[int, str]] = []

        for idx, code in enumerate(codes):
            sector_info = self.sectors_info[code]
            name = sector_info.get('name', '')
            description = sector_info.get('description', '')
            seed_keywords = sector_info.get('seed_keywords', [])

            desc_texts.append(f"{name}. {description}")
            if seed_keywords:
                seed_entries.append((idx, ", ".join(seed_keywords)))

        if hasattr(self.embedding_service, "embed_texts"):
            all_texts = desc_texts + [seed_text for _, seed_text in seed_entries]
            all_embs = self.embedding_service.embed_texts(all_texts)
            desc_embs = all_embs[:len(desc_texts)]
            seed_embs = {
                idx: emb for (idx, _), emb in zip(seed_entries, all_embs[len(desc_texts):])
            }
        else:
            desc_embs = [self.embedding_service.embed_text(t) for t in desc_texts]
            seed_embs = {
                idx: self.embedding_service.embed_text(seed_text)
                for idx, seed_text in seed_entries
            }

        sector_embeddings: Dict[str, np.ndarray] = {}
        for idx, code in enumerate(codes):
            desc_emb = desc_embs[idx]
            if idx in seed_embs:
                combined = np.mean(np.vstack([desc_emb, seed_embs[idx]]), axis=0)
            else:
                combined = desc_emb
            sector_embeddings[code] = combined

        return sector_embeddings

    def _sync_sector_matrix(self) -> Tuple[Tuple[str, ...], Optional[np.ndarray]]:
        """Keep a pre-normalized 2D matrix aligned with ``self.sector_embeddings``."""
        embeddings = getattr(self, "sector_embeddings", None) or {}
        if not embeddings:
            self._sector_codes = ()
            self._sector_matrix = None
            self._sector_matrix_fingerprint = ()
            return (), None

        fingerprint = tuple((code, id(vec)) for code, vec in embeddings.items())
        if (
            getattr(self, "_sector_matrix_fingerprint", None) == fingerprint
            and getattr(self, "_sector_matrix", None) is not None
        ):
            return self._sector_codes, self._sector_matrix

        codes = tuple(embeddings.keys())
        matrix = np.vstack([
            np.asarray(embeddings[code], dtype=np.float64).ravel() for code in codes
        ])
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        normalized = np.divide(matrix, norms, out=np.zeros_like(matrix), where=norms > 0.0)

        self._sector_codes = codes
        self._sector_matrix = normalized
        self._sector_matrix_fingerprint = fingerprint
        return codes, normalized

    def _format_details(
        self,
        text: str,
        similarities: List[Tuple[str, float]],
        top_k: int,
    ) -> Dict:
        """Build the standard classification detail dictionary from ranked pairs."""
        results = {
            'text': text[:100] + '...' if len(text) > 100 else text,
            'classifications': [],
            'top_sector': similarities[0][0] if similarities else None
        }

        count = 0
        for sector_code, confidence in similarities:
            if confidence < self.confidence_threshold:
                continue
            sector_info = self.sectors_info.get(sector_code, {})
            results['classifications'].append({
                'rank': count + 1,
                'sector_code': sector_code,
                'sector_name': sector_info.get('name', 'Unknown'),
                'confidence': confidence
            })
            count += 1
            if count >= top_k:
                break

        # If no classification passed the threshold, include the best match anyway
        if not results['classifications'] and similarities:
            best_code, best_conf = similarities[0]
            sector_info = self.sectors_info.get(best_code, {})
            results['classifications'].append({
                'rank': 1,
                'sector_code': best_code,
                'sector_name': sector_info.get('name', 'Unknown'),
                'confidence': best_conf
            })

        return results

    def classify_with_details(
        self,
        text: str,
        top_k: int = 3
    ) -> Dict:
        """
        Classify text with detailed information.

        Args:
            text: Input text
            top_k: Number of top sectors to return

        Returns:
            Dictionary with classification results and details
        """
        text_embedding = self.embedding_service.embed_text(text)

        if hasattr(self.embedding_service, "cosine_similarities") and self.sector_embeddings:
            codes, matrix = self._sync_sector_matrix()
            scores = self.embedding_service.cosine_similarities(
                text_embedding, matrix, candidates_normalized=True
            )
            similarities = [(code, float(score)) for code, score in zip(codes, scores)]
        else:
            similarities = [
                (
                    sector_code,
                    float(self.embedding_service.similarity(
                        text_embedding, sector_embedding, metric="cosine"
                    )),
                )
                for sector_code, sector_embedding in self.sector_embeddings.items()
            ]

        similarities.sort(key=lambda x: x[1], reverse=True)
        return self._format_details(text, similarities, top_k)

    def classify_batch(
        self,
        texts: List[str],
        top_k: int = 3,
        batch_size: int = 32,
    ) -> List[Dict]:
        """Classify multiple texts using batched embedding and vectorized scoring.

        Produces identical results to calling :meth:`classify_with_details` on
        each text individually.
        """
        if not texts:
            return []

        if (
            hasattr(self.embedding_service, "embed_texts")
            and hasattr(self.embedding_service, "cosine_similarities")
            and self.sector_embeddings
        ):
            text_embeddings = self.embedding_service.embed_texts(
                texts, batch_size=batch_size
            )
            codes, matrix = self._sync_sector_matrix()
            query_matrix = np.vstack([
                np.asarray(vec, dtype=np.float64).ravel() for vec in text_embeddings
            ])
            score_matrix = self.embedding_service.cosine_similarities(
                query_matrix, matrix, candidates_normalized=True
            )
            results: List[Dict] = []
            for text, row in zip(texts, score_matrix):
                similarities = [(code, float(score)) for code, score in zip(codes, row)]
                similarities.sort(key=lambda x: x[1], reverse=True)
                results.append(self._format_details(text, similarities, top_k))
            return results

        return [self.classify_with_details(text, top_k=top_k) for text in texts]
