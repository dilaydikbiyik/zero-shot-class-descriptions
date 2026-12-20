"""
Keyword Extractor Service

Provides guided keyword extraction using KeyBERT with sector-specific seed keywords.
"""

from models.taxonomy import load_sectors
import logging
from typing import List, Dict, Tuple, Optional
from keybert import KeyBERT

logger = logging.getLogger(__name__)


class KeywordExtractor:
    """
    Guided keyword extraction service using KeyBERT.

    Uses sector-specific seed keywords to guide extraction toward domain-relevant terms.
    """

    def __init__(
        self,
        model_name: str = "paraphrase-multilingual-MiniLM-L12-v2",
        sectors_file: str = "data/taxonomy/sectors.json",
        device: str = "cpu",
        embedding_model=None,
    ):
        """
        Initialize the keyword extractor.

        Args:
            model_name: Name of the embedding model
            sectors_file: Path to sectors configuration file
            device: Device to use ('cpu', 'cuda', or 'mps')
            embedding_model: Optional pre-loaded SentenceTransformer instance
                to share with EmbeddingService instead of loading a second copy
        """
        self.model_name = model_name
        self.device = device

        if embedding_model is not None:
            logger.info(f"Initializing KeyBERT with shared model: {model_name}")
            self.kw_model = KeyBERT(model=embedding_model)
        elif device != "cpu":
            from sentence_transformers import SentenceTransformer

            logger.info(f"Initializing KeyBERT with model: {model_name} on {device}")
            self.kw_model = KeyBERT(model=SentenceTransformer(model_name, device=device))
        else:
            logger.info(f"Initializing KeyBERT with model: {model_name}")
            self.kw_model = KeyBERT(model=model_name)

        self.sector_keywords = self._load_sector_keywords(sectors_file)
        logger.info(f"Loaded seed keywords for {len(self.sector_keywords)} sectors")

    def _load_sector_keywords(self, sectors_file: str) -> Dict[str, List[str]]:
        """
        Load seed keywords for each sector from JSON file.

        Args:
            sectors_file: Path to sectors.json

        Returns:
            Dictionary mapping sector codes to seed keyword lists
        """
        return {code: info['seed_keywords'] for code, info in load_sectors(sectors_file).items()
                if info.get('seed_keywords')}

    def extract_keywords(
        self,
        text: str,
        top_n: int = 10,
        seed_keywords: Optional[List[str]] = None,
        diversity: float = 0.5
    ) -> List[Tuple[str, float]]:
        """
        Extract keywords from text using KeyBERT.

        Args:
            text: Input text
            top_n: Number of keywords to extract
            seed_keywords: List of seed keywords for guided extraction
            diversity: Diversity parameter (0-1, higher = more diverse)

        Returns:
            List of (keyword, score) tuples sorted by score
        """
        try:
            if seed_keywords:
                # Guided extraction with seed keywords
                keywords = self.kw_model.extract_keywords(
                    text,
                    seed_keywords=seed_keywords,
                    top_n=top_n,
                    use_mmr=True,  # Maximal Marginal Relevance for diversity
                    diversity=diversity
                )
            else:
                # Unguided extraction
                keywords = self.kw_model.extract_keywords(
                    text,
                    top_n=top_n,
                    use_mmr=True,
                    diversity=diversity
                )

            return keywords

        except Exception as e:
            logger.error(f"Error extracting keywords: {e}")
            return []

    def extract_keywords_guided_by_sector(
        self,
        text: str,
        sector_code: str,
        top_n: int = 10,
        # Accepted for API compatibility; the multilingual model needs no language hint.
        language: Optional[str] = None,
        diversity: float = 0.7
    ) -> List[Tuple[str, float]]:
        """
        Extract keywords with guidance from sector-specific seed keywords.

        KeyBERT blends the document embedding with the mean seed embedding at a
        fixed 3:1 ratio before ranking candidates; the seeds tilt the ranking,
        they do not filter it.

        Args:
            text: Input text
            sector_code: Sector code (e.g., 'C' for Manufacturing)
            top_n: Number of keywords to extract
            language: Language of the text (informational; the multilingual model
                      handles all supported languages automatically)
            diversity: MMR diversity, higher means less redundant keywords

        Returns:
            List of (keyword, score) tuples
        """
        seed_keywords = self.sector_keywords.get(sector_code, [])

        if not seed_keywords:
            logger.warning(f"No seed keywords found for sector {sector_code}")
            return self.extract_keywords(text, top_n=top_n, diversity=diversity)

        # Extract with sector guidance
        keywords = self.extract_keywords(
            text,
            top_n=top_n,
            seed_keywords=seed_keywords,
            diversity=diversity
        )

        return keywords
