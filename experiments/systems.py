"""Systems under comparison: baselines, the full pipeline, and its ablations.

Every system is a pair of components — a *sector classifier* and a *keyword
extractor* — so a baseline and an ablation are the same thing structurally:
a different composition.  That is what makes the ablation table honest; the
"full" row here is the same code path the shipped pipeline runs.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from services.embedder import EmbeddingService  # noqa: E402
from services.extractor import KeywordExtractor  # noqa: E402
from services.filter import KeywordFilter  # noqa: E402
from utils.preprocessing import TextPreprocessor  # noqa: E402

from experiments.config import EMBEDDING_MODEL, SEED  # noqa: E402
from experiments.corpus_stats import CorpusStatistics  # noqa: E402
from experiments.data import load_taxonomy  # noqa: E402


# ─────────────────────────────────────────────────────────────────────────────
# Shared, expensive singletons
# ─────────────────────────────────────────────────────────────────────────────

@lru_cache(maxsize=4)
def get_embedder(model_name: str = EMBEDDING_MODEL, device: str = "cpu") -> EmbeddingService:
    """The default is the CPU, which every machine has and every result here used."""
    return EmbeddingService(model_name=model_name, device=device)


@lru_cache(maxsize=4)
def get_extractor(model_name: str = EMBEDDING_MODEL) -> KeywordExtractor:
    return KeywordExtractor(
        model_name=model_name,
        embedding_model=get_embedder(model_name).model,
    )


@lru_cache(maxsize=1)
def get_filter() -> KeywordFilter:
    return KeywordFilter()


@lru_cache(maxsize=1)
def get_preprocessor() -> TextPreprocessor:
    return TextPreprocessor()


MPNET_MODEL = "paraphrase-multilingual-mpnet-base-v2"
# Trained by translation ranking rather than distilled from the same teacher as
# the two encoders above, so a result that holds on it holds across families.
LABSE_MODEL = "sentence-transformers/LaBSE"
TRANSLATION_MODEL = "Helsinki-NLP/opus-mt-de-en"


@lru_cache(maxsize=1)
def _translation_pipeline(model_name: str = TRANSLATION_MODEL):
    from transformers import pipeline

    return pipeline("translation", model=model_name, device=-1)


@lru_cache(maxsize=8192)
def translate_de_en(text: str) -> str:
    """German → English, cached per text.

    Used only by the translation ablation: it asks whether the multilingual
    model is doing real cross-lingual work or would do just as well on an
    English pivot.
    """
    if not text.strip():
        return text
    # One sentence per call. Batching several into a chunk is faster, but the
    # Marian model silently drops clauses from multi-sentence input — on these
    # legalistic company purposes it was losing the actual business activity
    # and keeping only the boilerplate that followed it. Sentence at a time
    # costs more calls and guarantees nothing disappears.
    pieces = [p for p in re.split(r"(?<=[.;])\s+", text) if p.strip()] or [text]

    # A single sentence longer than the model's window is split further on
    # commas rather than truncated.
    chunks: List[str] = []
    for piece in pieces:
        if len(piece) <= 350:
            chunks.append(piece)
            continue
        current = ""
        for part in re.split(r",\s*", piece):
            if len(current) + len(part) > 350 and current:
                chunks.append(current)
                current = part
            else:
                current = f"{current}, {part}".strip(", ")
        if current:
            chunks.append(current)

    pipe = _translation_pipeline()
    return " ".join(
        pipe(chunk, max_length=512)[0]["translation_text"] for chunk in chunks
    )


class TranslatingRanker:
    """Wraps a ranker so it sees an English translation of the input."""

    needs_corpus = False

    def __init__(self, inner):
        self.inner = inner

    def fit(self, corpus: Sequence[str]) -> None:
        self.inner.fit([translate_de_en(t) for t in corpus] if self.inner.needs_corpus else corpus)

    def rank(self, text: str) -> List[Tuple[str, float]]:
        return self.inner.rank(translate_de_en(text))


class TranslatingKeywords:
    """Wraps a keyword strategy so it extracts from the translation."""

    def __init__(self, inner):
        self.inner = inner

    def keywords(self, text: str, sector: str, top_n: int) -> List[str]:
        return self.inner.keywords(translate_de_en(text), sector, top_n)


# ─────────────────────────────────────────────────────────────────────────────
# Sector classifiers
# ─────────────────────────────────────────────────────────────────────────────


class RandomRanker:
    """Uniform random ranking — the floor any real method must clear."""

    needs_corpus = False

    def __init__(self, seed: int = SEED):
        self.codes = sorted(load_taxonomy())
        self.rng = np.random.default_rng(seed)

    def fit(self, corpus: Sequence[str]) -> None:
        return None

    def rank(self, text: str) -> List[Tuple[str, float]]:
        order = self.rng.permutation(len(self.codes))
        return [(self.codes[i], float(len(order) - r)) for r, i in enumerate(order)]


class PriorRanker:
    """Always predicts the most frequent sector, then the next most frequent.

    This peeks at the label distribution, so it is an *oracle* floor: it is
    reported to show how much of the headline accuracy is explained by class
    imbalance alone, not as a legitimate unsupervised competitor.
    """

    needs_corpus = False

    def __init__(self, label_counts: Dict[str, int]):
        codes = sorted(load_taxonomy())
        self.order = sorted(codes, key=lambda c: (-label_counts.get(c, 0), c))

    def fit(self, corpus: Sequence[str]) -> None:
        return None

    def rank(self, text: str) -> List[Tuple[str, float]]:
        n = len(self.order)
        return [(c, float(n - i)) for i, c in enumerate(self.order)]


class TfidfRanker:
    """Classic lexical baseline: TF-IDF cosine against a per-sector pseudo-document.

    The sector pseudo-document is its NACE name, description and seed list —
    the same taxonomy text our method uses, so the comparison isolates
    *lexical matching vs. multilingual embeddings*, not access to information.
    """

    needs_corpus = True

    def __init__(self, use_seeds: bool = True, ngram_range: Tuple[int, int] = (1, 2)):
        self.use_seeds = use_seeds
        self.ngram_range = ngram_range
        self.taxonomy = load_taxonomy()
        self.codes = sorted(self.taxonomy)
        self.vectorizer = None
        self.stats = None
        self.sector_matrix = None
        self._sector_unit = None

    def _sector_document(self, code: str) -> str:
        info = self.taxonomy[code]
        parts = [info.get("name", ""), info.get("description", "")]
        if self.use_seeds:
            parts.extend(info.get("seed_keywords", []))
        return " ".join(parts)

    def _new_vectorizer(self):
        from sklearn.feature_extraction.text import TfidfVectorizer

        return TfidfVectorizer(
            lowercase=True,
            ngram_range=self.ngram_range,
            min_df=2,
            max_df=0.6,
            sublinear_tf=True,
        )

    def fit(self, corpus: Sequence[str]) -> None:
        """Fit on the corpus, or fall back to the committed corpus statistics.

        The raw trade register records are not redistributed, so a clone has no
        corpus to fit on.  The vocabulary and IDF weights derived from it are
        committed instead, which is enough to reproduce this baseline exactly.
        """
        sector_docs = [self._sector_document(c) for c in self.codes]
        if corpus:
            self.vectorizer = self._new_vectorizer()
            # IDF statistics come from the unlabelled corpus only.
            self.vectorizer.fit(list(corpus) + sector_docs)
            self.stats = CorpusStatistics.from_vectorizer(
                self.vectorizer, n_documents=len(corpus)
            )
        else:
            self.vectorizer = None
            self.stats = CorpusStatistics.load()
        self.sector_matrix = np.vstack([self._vector(d) for d in sector_docs])
        mat = np.asarray(self.sector_matrix, dtype=np.float64)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        self._sector_unit = np.divide(mat, norms, out=np.zeros_like(mat), where=norms > 0.0)

    def _vector(self, text: str) -> np.ndarray:
        if self.vectorizer is not None:
            return self.vectorizer.transform([text]).toarray()[0]
        return self.stats.transform(text)

    def rank(self, text: str) -> List[Tuple[str, float]]:
        vec = np.asarray(self._vector(text), dtype=np.float64)
        v_norm = float(np.linalg.norm(vec))
        if v_norm == 0.0:
            sims = np.zeros(len(self.codes), dtype=np.float64)
        else:
            with np.errstate(all="ignore"):
                sims = self._sector_unit @ (vec / v_norm)
            if not np.isfinite(sims).all():
                raise ValueError(f"Non-finite TF-IDF similarity for text: {text[:80]!r}")
        order = np.argsort(-sims)
        return [(self.codes[i], float(sims[i])) for i in order]

    def top_terms(self, text: str, top_n: int = 10) -> List[str]:
        """Highest-weighted TF-IDF terms of the document, as its keywords."""
        weights = self._vector(text)
        names = (
            self.vectorizer.get_feature_names_out()
            if self.vectorizer is not None
            else self.stats.feature_names
        )
        order = np.argsort(-weights)[:top_n]
        return [names[i] for i in order if weights[i] > 0]


class EmbeddingRanker:
    """Zero-shot cosine ranking in multilingual embedding space.

    ``use_description`` / ``use_seeds`` select which halves of the taxonomy go
    into the sector vector.  With both on this reproduces ``SectorClassifier``
    exactly; with seeds off it is the plain zero-shot baseline.
    """

    needs_corpus = False

    def __init__(
        self,
        use_description: bool = True,
        use_seeds: bool = True,
        model_name: str = EMBEDDING_MODEL,
        preprocess_input: bool = False,
        taxonomy_path=None,
    ):
        if not (use_description or use_seeds):
            raise ValueError("EmbeddingRanker needs at least one taxonomy source")
        self.use_description = use_description
        self.use_seeds = use_seeds
        self.model_name = model_name
        self.preprocess_input = preprocess_input
        self.embedder = get_embedder(model_name)
        self.taxonomy = load_taxonomy(taxonomy_path)
        self.codes = sorted(self.taxonomy)
        self.sector_vectors = self._build_sector_vectors()
        mat = np.asarray(self.sector_vectors, dtype=np.float64)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        self._sector_unit = np.divide(mat, norms, out=np.zeros_like(mat), where=norms > 0.0)

    def _build_sector_vectors(self) -> np.ndarray:
        desc_entries: List[Tuple[int, str]] = []
        seed_entries: List[Tuple[int, str]] = []
        for idx, code in enumerate(self.codes):
            info = self.taxonomy[code]
            if self.use_description:
                desc_entries.append(
                    (idx, f"{info.get('name', '')}. {info.get('description', '')}")
                )
            seeds = info.get("seed_keywords", [])
            if self.use_seeds and seeds:
                seed_entries.append((idx, ", ".join(seeds)))

        all_texts = [t for _, t in desc_entries] + [t for _, t in seed_entries]
        all_embs = self.embedder.embed_texts(all_texts) if all_texts else []
        desc_map = {idx: emb for (idx, _), emb in zip(desc_entries, all_embs[:len(desc_entries)])}
        seed_map = {idx: emb for (idx, _), emb in zip(seed_entries, all_embs[len(desc_entries):])}

        vectors = []
        for idx in range(len(self.codes)):
            parts = []
            if idx in desc_map:
                parts.append(desc_map[idx])
            if idx in seed_map:
                parts.append(seed_map[idx])
            if parts:
                vectors.append(np.mean(np.vstack(parts), axis=0))
            else:
                vectors.append(np.zeros(self.embedder.embedding_dim, dtype=np.float32))
        return np.vstack(vectors)

    def rank(self, text: str) -> List[Tuple[str, float]]:
        if self.preprocess_input:
            text = get_preprocessor().clean_text(text) or text
        vec = np.asarray(self.embedder.embed_text(text), dtype=np.float64)
        v_norm = float(np.linalg.norm(vec))
        # The model's forward pass leaves a floating-point flag set in BLAS,
        # which numpy then reports against the *next* matmul it sees — ours.
        # The inputs are checked below, so the flag is not about this code.
        if v_norm == 0.0:
            sims = np.zeros(len(self.codes), dtype=np.float64)
        else:
            with np.errstate(all="ignore"):
                sims = self._sector_unit @ (vec / v_norm)
        if not np.isfinite(sims).all():
            raise ValueError(f"Non-finite similarity for text: {text[:80]!r}")
        order = np.argsort(-sims)
        return [(self.codes[i], float(sims[i])) for i in order]

    def fit(self, corpus: Sequence[str]) -> None:
        return None


LOCAL_LLM = "Qwen/Qwen2.5-7B-Instruct"


def llm_prompt(menu: str, text: str) -> str:
    """The one prompt both LLM baselines use, so their results are comparable."""
    return (
        "Classify the German business purpose into NACE Rev. 2 sections.\n"
        f"{menu}\n\n"
        f"Business purpose:\n{text}\n\n"
        "Answer with the three most likely section letters, best first, "
        "comma-separated, nothing else."
    )


STRICT_REPLY = re.compile(r"^\s*[A-Z](\s*[,;/]\s*[A-Z])*\s*\.?\s*$")


def parsed_letters(reply: str, taxonomy: Dict) -> Tuple[List[str], bool]:
    """Section letters in the order given, and whether the reply kept the format.

    A reply in the requested form ("M, J, N") is read exactly. Anything else
    falls back to standalone capital letters, which recovers "Section M" but can
    also pick up an English "I" or "A"; the flag lets a run report how often
    that fallback was needed instead of hiding it.
    """
    letters = re.findall(r"\b([A-Z])\b", reply)
    return list(dict.fromkeys(c for c in letters if c in taxonomy)), bool(STRICT_REPLY.match(reply.strip()))


def ranking_from_reply(reply: str, taxonomy: Dict, codes: Sequence[str]) -> List[Tuple[str, float]]:
    """Section letters in the order the model gave them, then the rest."""
    ranked, _ = parsed_letters(reply, taxonomy)
    ranked += [c for c in codes if c not in ranked]
    n = len(ranked)
    return [(c, float(n - i)) for i, c in enumerate(ranked)]


class LLMRanker:
    """Zero-shot sector assignment by a small LLM.

    Optional and off by default: it needs ``OPENAI_API_KEY`` and makes one
    paid call per document, so ``make reproduce`` never depends on it.
    """

    needs_corpus = False

    def __init__(self, model: str = "gpt-4o-mini"):
        self.model = model
        self.taxonomy = load_taxonomy()
        self.codes = sorted(self.taxonomy)
        from openai import OpenAI

        self.client = OpenAI()
        self._menu = "\n".join(
            f"{c}: {self.taxonomy[c].get('name', c)}" for c in self.codes
        )

    def fit(self, corpus: Sequence[str]) -> None:
        return None

    def rank(self, text: str) -> List[Tuple[str, float]]:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": llm_prompt(self._menu, text)}],
            temperature=0,
            max_tokens=16,
        )
        return ranking_from_reply(response.choices[0].message.content, self.taxonomy, self.codes)


class LocalLLMRanker:
    """Zero-shot sector assignment by an open instruction-tuned model, run locally.

    The same prompt and parsing as LLMRanker, without an API key or a bill: the
    weights are downloaded once from the Hugging Face Hub. Its model family is
    not the labeller's, which a fair comparison against these labels needs.
    Greedy decoding, so a given model on a given device answers the same way
    every time.
    """

    needs_corpus = False

    def __init__(self, model: str = LOCAL_LLM, device: str = None, dtype: str = None,
                 menu: str = "names"):
        """`device` and `dtype` override the defaults, which are half precision on
        an accelerator and float32 on the CPU. Not every architecture survives
        those defaults: Phi-3 returns empty strings in float16 on Metal and
        degenerate ones in bfloat16, so a model that needs float32 is given it
        explicitly rather than measured through a broken harness.
        """
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = model
        self.taxonomy = load_taxonomy()
        self.codes = sorted(self.taxonomy)
        # "names" lists the section names, which is what both published LLM
        # baselines were given. "definitions" adds the same class descriptions the
        # embedding system ranks, so the description effect can be asked of a
        # prompted model as well as of an encoder.
        self.menu_style = menu
        if menu == "definitions":
            self._menu = "\n".join(
                f"{c}: {self.taxonomy[c].get('name', c)}. "
                f"{self.taxonomy[c].get('description', '')}".strip()
                for c in self.codes
            )
        else:
            self._menu = "\n".join(
                f"{c}: {self.taxonomy[c].get('name', c)}" for c in self.codes
            )
        if device:
            self.device = device
        elif torch.backends.mps.is_available():
            self.device = "mps"
        elif torch.cuda.is_available():
            self.device = "cuda"
        else:
            self.device = "cpu"
        if dtype:
            self.dtype_name = dtype
        else:
            self.dtype_name = "float32" if self.device == "cpu" else "float16"
        dtype = getattr(torch, self.dtype_name)
        self.off_format = 0
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForCausalLM.from_pretrained(model, torch_dtype=dtype).to(self.device)
        self.model.eval()

    def fit(self, corpus: Sequence[str]) -> None:
        return None

    def rank(self, text: str) -> List[Tuple[str, float]]:
        import torch

        messages = [{"role": "user", "content": llm_prompt(self._menu, text)}]
        inputs = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt"
        ).to(self.device)
        with torch.no_grad():
            output = self.model.generate(
                inputs,
                attention_mask=torch.ones_like(inputs),
                max_new_tokens=16,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        reply = self.tokenizer.decode(output[0, inputs.shape[1]:], skip_special_tokens=True)
        if not parsed_letters(reply, self.taxonomy)[1]:
            self.off_format += 1
        return ranking_from_reply(reply, self.taxonomy, self.codes)


# ─────────────────────────────────────────────────────────────────────────────
# Keyword extractors
# ─────────────────────────────────────────────────────────────────────────────


class NoKeywords:
    """For classification-only baselines."""

    def keywords(self, text: str, sector: str, top_n: int) -> List[str]:
        return []


class KeyBERTStrategy:
    """KeyBERT, optionally guided by the predicted sector's seed keywords."""

    def __init__(
        self,
        guided: bool = True,
        use_filter: bool = True,
        model_name: str = EMBEDDING_MODEL,
        diversity: float = 0.7,
    ):
        self.guided = guided
        self.use_filter = use_filter
        self.model_name = model_name
        self.diversity = diversity

    def keywords(self, text: str, sector: str, top_n: int) -> List[str]:
        extractor = get_extractor(self.model_name)
        # Over-extract, because the filter stage drops candidates.
        raw_n = top_n * 2 if self.use_filter else top_n
        if self.guided:
            scored = extractor.extract_keywords_guided_by_sector(text, sector, top_n=raw_n)
        else:
            scored = extractor.extract_keywords(
                text, top_n=raw_n, seed_keywords=None, diversity=self.diversity
            )
        if self.use_filter:
            scored = get_filter().apply_all_filters(scored, sector_code=sector, top_n=top_n)
        return [kw for kw, _ in scored[:top_n]]


class TfidfKeywordStrategy:
    """Top TF-IDF terms of the document — the lexical keyword baseline."""

    def __init__(self, ranker: TfidfRanker):
        self.ranker = ranker

    def keywords(self, text: str, sector: str, top_n: int) -> List[str]:
        return self.ranker.top_terms(text, top_n=top_n)


# ─────────────────────────────────────────────────────────────────────────────
# A system = ranker + keyword strategy
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class System:
    key: str
    label: str
    description: str
    ranker: object
    keywords: object
    is_oracle: bool = False

    def fit(self, corpus: Sequence[str]) -> "System":
        self.ranker.fit(corpus)
        return self

    def run(self, text: str, top_n_keywords: int = 10) -> Dict:
        ranked = self.ranker.rank(text)
        codes = [c for c, _ in ranked]
        top = codes[0] if codes else ""
        return {
            "ranked_sectors": codes,
            "scores": [s for _, s in ranked[:3]],
            "top_sector": top,
            "keywords": self.keywords.keywords(text, top, top_n_keywords),
        }


def build_baselines(label_counts: Optional[Dict[str, int]] = None) -> List[System]:
    """The comparison table: floors, lexical, zero-shot, and the full system."""
    tfidf = TfidfRanker()
    systems = [
        System(
            key="random",
            label="Random",
            description="Uniform random sector ranking (seeded).",
            ranker=RandomRanker(),
            keywords=NoKeywords(),
        ),
        System(
            key="tfidf-nace",
            label="TF-IDF → nearest NACE section",
            description="TF-IDF cosine between the text and a per-sector pseudo-document.",
            ranker=tfidf,
            keywords=TfidfKeywordStrategy(tfidf),
        ),
        System(
            key="embed-zeroshot",
            label="Zero-shot embeddings (no taxonomy guidance)",
            description=(
                "Multilingual sentence embeddings against the sector description only; "
                "no seed keywords anywhere in the pipeline."
            ),
            ranker=EmbeddingRanker(use_description=True, use_seeds=False),
            keywords=KeyBERTStrategy(guided=False, use_filter=False),
        ),
        System(
            key="keybert-unguided",
            label="Unguided KeyBERT",
            description=(
                "Our pipeline with the taxonomy removed from keyword extraction: "
                "description-only sector vectors, plain KeyBERT keywords."
            ),
            ranker=EmbeddingRanker(use_description=True, use_seeds=False),
            keywords=KeyBERTStrategy(guided=False, use_filter=True),
        ),
        System(
            key="full",
            label="Ours: taxonomy-guided",
            description=(
                "Sector vector = mean(description, seed list); KeyBERT guided by the "
                "predicted sector's seeds; six-stage filter."
            ),
            ranker=EmbeddingRanker(use_description=True, use_seeds=True),
            keywords=KeyBERTStrategy(guided=True, use_filter=True),
        ),
    ]
    if label_counts:
        systems.insert(
            1,
            System(
                key="majority",
                label="Majority class (oracle floor)",
                description="Always predicts the most frequent gold sector.",
                ranker=PriorRanker(label_counts),
                keywords=NoKeywords(),
                is_oracle=True,
            ),
        )
    return systems


def build_ablations(
    model_name: str = EMBEDDING_MODEL, extra: bool = False
) -> List[System]:
    """One row per removed component, all against the same ``full`` system.

    ``extra`` adds the two variants that need extra model downloads: the
    larger mpnet encoder and a German→English translation pivot.
    """
    systems = [
        System(
            key="full",
            label="Full system",
            description="Taxonomy-guided classification + guided extraction + filter.",
            ranker=EmbeddingRanker(model_name=model_name),
            keywords=KeyBERTStrategy(guided=True, use_filter=True, model_name=model_name),
        ),
        System(
            key="no-seed-vector",
            label="− seeds in sector vector",
            description="Sector vector from the description alone.",
            ranker=EmbeddingRanker(use_seeds=False, model_name=model_name),
            keywords=KeyBERTStrategy(guided=True, use_filter=True, model_name=model_name),
        ),
        System(
            key="no-desc-vector",
            label="− description in sector vector",
            description="Sector vector from the seed list alone.",
            ranker=EmbeddingRanker(use_description=False, model_name=model_name),
            keywords=KeyBERTStrategy(guided=True, use_filter=True, model_name=model_name),
        ),
        System(
            key="no-guided-extraction",
            label="− seed-guided extraction",
            description="Same classifier, plain KeyBERT instead of guided KeyBERT.",
            ranker=EmbeddingRanker(model_name=model_name),
            keywords=KeyBERTStrategy(guided=False, use_filter=True, model_name=model_name),
        ),
        System(
            key="no-filter",
            label="− six-stage keyword filter",
            description="Guided extraction, filter stage skipped.",
            ranker=EmbeddingRanker(model_name=model_name),
            keywords=KeyBERTStrategy(guided=True, use_filter=False, model_name=model_name),
        ),
        System(
            key="taxonomy-v1",
            label="↩ previous taxonomy (Turkish descriptions)",
            description=(
                "The section descriptions before they were rewritten in the "
                "language of the corpus, with the seed collisions and leaks "
                "the error analysis found still in place."
            ),
            ranker=EmbeddingRanker(
                model_name=model_name,
                taxonomy_path=ROOT / "data" / "taxonomy" / "sectors_v1.json",
            ),
            keywords=KeyBERTStrategy(guided=True, use_filter=True, model_name=model_name),
        ),
        System(
            key="preprocessed-input",
            label="+ cleaned text into the classifier",
            description="Classify the preprocessed text instead of the raw purpose field.",
            ranker=EmbeddingRanker(preprocess_input=True, model_name=model_name),
            keywords=KeyBERTStrategy(guided=True, use_filter=True, model_name=model_name),
        ),
    ]
    if extra:
        systems += [
            System(
                key="mpnet",
                label="↔ mpnet-base-v2 encoder (768-dim)",
                description=(
                    "Same pipeline on paraphrase-multilingual-mpnet-base-v2 instead of "
                    "MiniLM-L12-v2. Tests the README's standing hypothesis that the "
                    "larger encoder fixes the Q/M boundary."
                ),
                ranker=EmbeddingRanker(model_name=MPNET_MODEL),
                keywords=KeyBERTStrategy(guided=True, use_filter=True, model_name=MPNET_MODEL),
            ),
            System(
                key="translated-en",
                label="↔ German translated to English first",
                description=(
                    "Marian de→en pivot, then the unchanged German-seeded pipeline. "
                    "Keyword P@K is not comparable here: the gold keywords are German."
                ),
                ranker=TranslatingRanker(EmbeddingRanker(model_name=model_name)),
                keywords=TranslatingKeywords(
                    KeyBERTStrategy(guided=True, use_filter=True, model_name=model_name)
                ),
            ),
        ]
    return systems
