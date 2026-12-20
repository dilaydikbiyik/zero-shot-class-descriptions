"""
Unit and regression tests for src/ runtime optimizations.

Verifies zero numerical drift, batched embedding, model-scoped caching,
vectorized sector scoring, shared encoder reuse, deduplicated preprocessing,
deep-copied config defaults, and empty-taxonomy stats handling.
"""

import json
import os
import sys
import types
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


def _ensure_stub_modules(monkeypatch):
    """Install minimal stubs for optional heavy packages if absent in the env."""
    if "sentence_transformers" not in sys.modules:
        st_mod = types.ModuleType("sentence_transformers")
        st_mod.SentenceTransformer = MagicMock()
        monkeypatch.setitem(sys.modules, "sentence_transformers", st_mod)
    if "keybert" not in sys.modules:
        kb_mod = types.ModuleType("keybert")
        kb_mod.KeyBERT = MagicMock()
        monkeypatch.setitem(sys.modules, "keybert", kb_mod)


class _DeterministicModel:
    """Fake SentenceTransformer returning reproducible unit-ish vectors."""

    def __init__(self, dim: int = 16):
        self.dim = dim
        self.encode_calls = []

    def get_sentence_embedding_dimension(self):
        return self.dim

    def _vec(self, text: str) -> np.ndarray:
        rng = np.random.default_rng(abs(hash(text)) % (2**32))
        return rng.standard_normal(self.dim).astype(np.float32)

    def encode(self, texts, batch_size=32, convert_to_numpy=True, show_progress_bar=False):
        self.encode_calls.append((texts, batch_size))
        if isinstance(texts, str):
            return self._vec(texts)
        return np.vstack([self._vec(t) for t in texts])


def _make_embedder(monkeypatch, tmp_path, model_name="model-a", dim=16):
    _ensure_stub_modules(monkeypatch)
    sys.modules.pop("services.embedder", None)
    import services.embedder as embedder_mod

    fake_model = _DeterministicModel(dim=dim)
    monkeypatch.setattr(embedder_mod, "SentenceTransformer", lambda name, device="cpu": fake_model)
    svc = embedder_mod.EmbeddingService(
        model_name=model_name, cache_dir=str(tmp_path / "cache"), device="cpu"
    )
    return svc, fake_model


class TestEmbeddingServiceOptimizations:
    def test_embed_texts_batches_and_deduplicates_uncached(self, monkeypatch, tmp_path):
        svc, model = _make_embedder(monkeypatch, tmp_path)
        texts = ["alpha", "beta", "alpha", "gamma", "beta"]

        embs = svc.embed_texts(texts, batch_size=16, use_cache=True)

        assert len(embs) == 5
        assert len(model.encode_calls) == 1
        encoded_batch, used_batch_size = model.encode_calls[0]
        assert encoded_batch == ["alpha", "beta", "gamma"]
        assert used_batch_size == 16
        assert np.array_equal(embs[0], embs[2])
        assert np.array_equal(embs[1], embs[4])

        # Second call hits cache completely: zero additional encode calls.
        embs_again = svc.embed_texts(texts, batch_size=16, use_cache=True)
        assert len(model.encode_calls) == 1
        for a, b in zip(embs, embs_again):
            assert np.array_equal(a, b)

    def test_embed_texts_empty_and_uncached_mode(self, monkeypatch, tmp_path):
        svc, model = _make_embedder(monkeypatch, tmp_path)
        assert svc.embed_texts([]) == []
        assert len(model.encode_calls) == 0

        embs = svc.embed_texts(["one", "two"], batch_size=8, use_cache=False)
        assert len(embs) == 2
        assert len(model.encode_calls) == 1
        assert model.encode_calls[0] == (["one", "two"], 8)

    def test_cache_keys_are_scoped_by_model_name_and_persist(self, monkeypatch, tmp_path):
        svc_a, _ = _make_embedder(monkeypatch, tmp_path, model_name="model-a")
        svc_b, _ = _make_embedder(monkeypatch, tmp_path, model_name="model-b")

        assert svc_a._get_cache_key("same text") != svc_b._get_cache_key("same text")

        vec_a = svc_a.embed_text("same text")
        svc_a.save_cache()

        svc_a_reloaded, model_reloaded = _make_embedder(monkeypatch, tmp_path, model_name="model-a")
        loaded = svc_a_reloaded.embed_text("same text")
        assert len(model_reloaded.encode_calls) == 0
        assert np.array_equal(loaded, vec_a)

    def test_numpy_similarity_and_vectorized_cosine_match_reference(self, monkeypatch, tmp_path):
        svc, _ = _make_embedder(monkeypatch, tmp_path)
        rng = np.random.default_rng(42)
        queries = rng.standard_normal((5, 32)).astype(np.float32)
        candidates = rng.standard_normal((21, 32)).astype(np.float32)
        # Include a zero vector to confirm zero-norm safety.
        candidates[0] = 0.0

        # Check 1D query against pairwise similarity.
        vec_scores = svc.cosine_similarities(queries[0], candidates, candidates_normalized=False)
        pairwise = np.array([svc.similarity(queries[0], row, metric="cosine") for row in candidates])
        assert np.allclose(vec_scores, pairwise, atol=1e-12)
        assert vec_scores[0] == 0.0

        # Check 2D batch query with pre-normalized candidates.
        norms = np.linalg.norm(candidates, axis=1, keepdims=True)
        cand_norm = np.divide(candidates, norms, out=np.zeros_like(candidates), where=norms > 0)
        mat_scores = svc.cosine_similarities(queries, cand_norm, candidates_normalized=True)
        for i, q in enumerate(queries):
            expected = np.array([svc.similarity(q, row, metric="cosine") for row in candidates])
            assert np.allclose(mat_scores[i], expected, atol=1e-12)

        # Check Euclidean similarity formula.
        a = np.array([0.0, 3.0])
        b = np.array([4.0, 0.0])
        assert svc.similarity(a, b, metric="euclidean") == pytest.approx(1.0 / 6.0)
        with pytest.raises(ValueError, match="Unknown metric"):
            svc.similarity(a, b, metric="manhattan")


class TestSectorClassifierOptimizations:
    def _write_sectors(self, tmp_path):
        sectors = {
            "sectors": {
                "A": {"name": "Agriculture", "description": "Farming and crops", "seed_keywords": ["farm", "crop"]},
                "J": {"name": "IT", "description": "Software and cloud", "seed_keywords": ["software", "api"]},
                "K": {"name": "Finance", "description": "Banking and insurance", "seed_keywords": []},
            }
        }
        path = tmp_path / "sectors.json"
        path.write_text(json.dumps(sectors), encoding="utf-8")
        return str(path)

    def test_batched_build_and_vectorized_classify_match_pairwise(self, monkeypatch, tmp_path):
        svc, model = _make_embedder(monkeypatch, tmp_path, dim=24)
        sys.modules.pop("services.classifier", None)
        from services.classifier import SectorClassifier

        path = self._write_sectors(tmp_path)
        clf = SectorClassifier(svc, sectors_file=path, confidence_threshold=-1.0)

        # All 3 descriptions + 2 seed strings embedded in ONE batched call.
        assert len(model.encode_calls) == 1
        assert len(model.encode_calls[0][0]) == 5

        texts = ["Cloud software engineering", "Agricultural harvest", "Bank loans"]
        single_results = [clf.classify_with_details(t, top_k=3) for t in texts]
        batch_results = clf.classify_batch(texts, top_k=3)

        assert len(batch_results) == len(single_results)
        for single, batched in zip(single_results, batch_results):
            assert single["top_sector"] == batched["top_sector"]
            assert len(single["classifications"]) == len(batched["classifications"])
            for s_item, b_item in zip(single["classifications"], batched["classifications"]):
                assert s_item["sector_code"] == b_item["sector_code"]
                assert s_item["confidence"] == pytest.approx(b_item["confidence"], abs=1e-12)

        # Also check exact parity against naive pairwise similarity loop.
        for text, res in zip(texts, single_results):
            q = svc.embed_text(text)
            expected = sorted(
                ((code, svc.similarity(q, vec, metric="cosine")) for code, vec in clf.sector_embeddings.items()),
                key=lambda x: x[1],
                reverse=True,
            )
            assert res["top_sector"] == expected[0][0]
            assert res["classifications"][0]["confidence"] == pytest.approx(expected[0][1], abs=1e-12)


class TestKeywordExtractorSharedModel:
    def test_shared_embedding_model_avoids_duplicate_load(self, monkeypatch):
        _ensure_stub_modules(monkeypatch)
        sys.modules.pop("services.extractor", None)
        import services.extractor as ext_mod

        sentinel_model = object()
        mock_kb = MagicMock()
        monkeypatch.setattr(ext_mod, "KeyBERT", mock_kb)
        with patch.object(ext_mod.KeywordExtractor, "_load_sector_keywords", return_value={}):
            ext_mod.KeywordExtractor(
                model_name="some-model", device="mps", embedding_model=sentinel_model
            )

        mock_kb.assert_called_once_with(model=sentinel_model)

    def test_non_cpu_device_passed_when_not_sharing_model(self, monkeypatch):
        _ensure_stub_modules(monkeypatch)
        sys.modules.pop("services.extractor", None)
        import services.extractor as ext_mod

        created = {}

        def fake_st(name, device="cpu"):
            created["args"] = (name, device)
            return "st-instance"

        monkeypatch.setattr(sys.modules["sentence_transformers"], "SentenceTransformer", fake_st)
        mock_kb = MagicMock()
        monkeypatch.setattr(ext_mod, "KeyBERT", mock_kb)
        with patch.object(ext_mod.KeywordExtractor, "_load_sector_keywords", return_value={}):
            ext_mod.KeywordExtractor(model_name="some-model", device="cuda")

        assert created["args"] == ("some-model", "cuda")
        mock_kb.assert_called_once_with(model="st-instance")


class TestKeywordFilterOptimization:
    def test_apply_all_filters_matches_staged_sorting(self, tmp_path):
        sectors = {"sectors": {"J": {"name": "IT", "negative_keywords": ["generic"]}}}
        path = tmp_path / "sectors.json"
        path.write_text(json.dumps(sectors), encoding="utf-8")

        from services.filter import KeywordFilter

        kf = KeywordFilter(sectors_file=str(path))
        raw = [
            ("generic term", 0.9),
            ("cloud architecture", 0.8),
            ("cloud architecture", 0.85),
            ("api", 0.7),
            ("12345", 0.99),
            ("low", 0.05),
        ]
        result = kf.apply_all_filters(raw, sector_code="J", top_n=10, min_score=0.1)

        # Direct methods still sort by default.
        rel = kf.filter_by_sector_relevance([("generic", 0.5), ("cloud", 0.4)], "J")
        assert rel[0][0] == "cloud"
        assert len(result) == 3
        scores = [s for _, s in result]
        assert scores == sorted(scores, reverse=True)
        assert result[0][0] == "cloud architecture"


class TestTaxonomyAndConfigSafety:
    def test_taxonomy_stats_handles_empty_sectors(self, tmp_path):
        path = tmp_path / "empty.json"
        path.write_text(json.dumps({"sectors": {}}), encoding="utf-8")

        from models.taxonomy import TaxonomyManager

        tm = TaxonomyManager(taxonomy_path=str(path))
        stats = tm.stats()
        assert stats["total_sectors"] == 0
        assert stats["min_seeds"] == 0
        assert stats["max_seeds"] == 0

    def test_load_config_missing_file_returns_deep_copy(self, tmp_path):
        if "yaml" not in sys.modules:
            yaml_mod = types.ModuleType("yaml")
            yaml_mod.safe_load = lambda fh: {}
            sys.modules["yaml"] = yaml_mod
        from utils.config import DEFAULTS, load_config

        cfg = load_config(str(tmp_path / "missing.yaml"))
        cfg["embedding"]["device"] = "mutated"
        assert DEFAULTS["embedding"]["device"] == "cpu"


class TestControllerBatchPrewarm:
    def test_extract_batch_prewarms_embeddings_once(self):
        from controllers.controller import ExtractionController

        embedder = MagicMock()
        classifier = MagicMock()
        classifier.classify_with_details.return_value = {
            "top_sector": "J",
            "classifications": [{"rank": 1, "sector_code": "J", "sector_name": "IT", "confidence": 0.9}],
        }
        extractor = MagicMock()
        extractor.extract_keywords_guided_by_sector.return_value = [("cloud", 0.8)]
        kw_filter = MagicMock()
        kw_filter.apply_all_filters.return_value = [("cloud", 0.8)]
        preprocessor = MagicMock()
        preprocessor.preprocess_pipeline.return_value = {
            "detected_language": "de",
            "cleaned_text": "cloud",
        }

        ctrl = ExtractionController(
            embedding_service=embedder,
            classifier=classifier,
            extractor=extractor,
            keyword_filter=kw_filter,
            preprocessor=preprocessor,
            config={"classify_preprocessed_text": False},
        )
        texts = ["doc one", "doc two", "doc three"]
        results = ctrl.extract_batch(texts, show_progress=False)

        assert len(results) == 3
        embedder.embed_texts.assert_called_once_with(texts)
        assert all(r["processing_time_ms"] >= 0 for r in results)


class TestPreprocessorOptimizations:
    def _import_preprocessing(self, monkeypatch):
        if "langdetect" not in sys.modules:
            ld_mod = types.ModuleType("langdetect")
            ld_mod.detect = lambda text: "de"
            ld_mod.LangDetectException = Exception
            monkeypatch.setitem(sys.modules, "langdetect", ld_mod)
        if "nltk" not in sys.modules:
            nltk_mod = types.ModuleType("nltk")
            nltk_mod.data = types.SimpleNamespace(path=[], find=lambda x: True)
            nltk_mod.download = lambda x: True
            corpus_mod = types.ModuleType("nltk.corpus")
            corpus_mod.stopwords = types.SimpleNamespace(words=lambda lang: ["und", "the", "ve"])
            nltk_mod.corpus = corpus_mod
            monkeypatch.setitem(sys.modules, "nltk", nltk_mod)
            monkeypatch.setitem(sys.modules, "nltk.corpus", corpus_mod)
        sys.modules.pop("utils.preprocessing", None)
        import utils.preprocessing as prep_mod
        return prep_mod

    def test_preprocess_pipeline_runs_detect_and_clean_only_once(self, monkeypatch):
        prep_mod = self._import_preprocessing(monkeypatch)
        prep = prep_mod.TextPreprocessor()

        detect_calls = 0
        clean_calls = 0
        orig_detect = prep.detect_language
        orig_clean = prep.clean_text

        def counted_detect(text):
            nonlocal detect_calls
            detect_calls += 1
            return orig_detect(text)

        def counted_clean(text, lang="auto"):
            nonlocal clean_calls
            clean_calls += 1
            return orig_clean(text, lang)

        monkeypatch.setattr(prep, "detect_language", counted_detect)
        monkeypatch.setattr(prep, "clean_text", counted_clean)

        text = "Softwareentwicklung und Cloud-Lösungen für mittelständische Betriebe 2026."
        out = prep.preprocess_pipeline(text)

        assert detect_calls == 1
        assert clean_calls == 1
        assert out["detected_language"] == "de"
        assert "softwareentwicklung" in out["cleaned_text"]
        assert out["candidate_count"] == len(out["ngram_candidates"])
        assert out["candidate_count"] > 0

    def test_tokenize_text_skips_detect_language(self, monkeypatch):
        prep_mod = self._import_preprocessing(monkeypatch)
        prep = prep_mod.TextPreprocessor()

        def fail_detect(_):
            raise AssertionError("tokenize_text must not call detect_language")

        monkeypatch.setattr(prep, "detect_language", fail_detect)
        assert prep.tokenize_text("cloud api software") == ["cloud", "api", "software"]

    def test_module_helpers_reuse_default_preprocessor(self, monkeypatch):
        prep_mod = self._import_preprocessing(monkeypatch)
        prep_mod._DEFAULT_PREPROCESSOR = None
        p1 = prep_mod._get_default_preprocessor()
        p2 = prep_mod._get_default_preprocessor()
        assert p1 is p2


class TestSecurityHardening:
    def test_embedder_cache_uses_sha256_and_rejects_pickled_npz(self, monkeypatch, tmp_path):
        svc, _ = _make_embedder(monkeypatch, tmp_path, model_name="model-a")
        key = svc._get_cache_key("hello")
        assert len(key) == 64  # SHA-256 hex digest

        # Write a legacy pickled object array to embeddings.npz; _load_cache must
        # refuse to deserialize it (allow_pickle=False) rather than executing pickle.
        cache_file = tmp_path / "cache" / "embeddings.npz"
        np.savez(cache_file, embeddings=np.array({"k": np.zeros(4)}, dtype=object))

        svc2, _ = _make_embedder(monkeypatch, tmp_path, model_name="model-a")
        assert svc2._embedding_cache == {}

    def test_fetch_arxiv_rejects_non_https_urls(self):
        from experiments.fetch_arxiv import fetch

        with pytest.raises(ValueError, match="non-HTTPS"):
            fetch("file:///etc/passwd")
        with pytest.raises(ValueError, match="non-HTTPS"):
            fetch("http://export.arxiv.org/api/query")


class TestA1ThresholdAndA2MarginBound:
    def test_threshold_metrics_and_loco(self):
        from experiments.run_labelfree_threshold import (
            RESULT,
            confusion_at,
            leave_one_corpus_out,
            roc_auc,
            select_threshold_for_fpr,
            wilson_interval,
        )

        assert roc_auc([0.9, 0.8, 0.2, 0.1], [True, True, False, False]) == pytest.approx(1.0)
        lo, hi = wilson_interval(0, 20)
        assert 0.0 <= lo <= hi <= 1.0

        toy = [
            {"corpus": "C1", "estimated_change": 0.10, "captured_headroom": 0.3, "recall_gain_pp": 10.0},
            {"corpus": "C1", "estimated_change": -0.05, "captured_headroom": -0.1, "recall_gain_pp": -5.0},
            {"corpus": "C2", "estimated_change": 0.08, "captured_headroom": 0.2, "recall_gain_pp": 8.0},
            {"corpus": "C2", "estimated_change": -0.02, "captured_headroom": 0.0, "recall_gain_pp": 0.0},
        ]
        stats = confusion_at(toy, 0.0)
        assert stats["fpr"] == pytest.approx(0.0)
        assert stats["tpr"] == pytest.approx(1.0)
        tau = select_threshold_for_fpr(toy, max_fpr=0.10)
        assert tau > -0.02
        loco = leave_one_corpus_out(toy, max_fpr=0.10)
        assert loco["out_of_corpus_fpr"] == pytest.approx(0.0)

        assert RESULT.exists()
        saved = json.loads(RESULT.read_text(encoding="utf-8"))
        assert saved["classes_pooled"] == 102
        assert 0.5 < saved["roc_auc"]["estimate"] < 1.0

    def test_margin_bound_theorems_hold_with_zero_violations(self):
        from experiments.run_margin_bound import RESULT, verify_world

        rng = np.random.default_rng(123)
        n_classes, dim, per_class = 8, 24, 30
        centers = rng.normal(size=(n_classes, dim))
        docs = np.vstack([centers[k] + 0.6 * rng.normal(size=(per_class, dim))
                          for k in range(n_classes)])
        gold = [str(k) for k in np.repeat(np.arange(n_classes), per_class)]
        names = [str(k) for k in range(n_classes)]
        before = centers + 0.8 * rng.normal(size=(n_classes, dim))
        after = centers + 0.2 * rng.normal(size=(n_classes, dim))

        res = verify_world(docs, gold, names, before, after)
        assert res["theorem1_max_abs_error"] < 1e-12
        assert res["theorem2_sandwich_violations"] == 0
        assert res["tight_geom_violations"] == 0
        assert res["theorem3_geom_violations"] == 0

        assert RESULT.exists()
        saved = json.loads(RESULT.read_text(encoding="utf-8"))
        assert saved["summary"]["theorem1_max_abs_error_real"] < 1e-12
        assert saved["summary"]["theorem2_total_violations_real"] == 0
        assert saved["summary"]["theorem3_total_violations_real"] == 0


class TestHarnessOptimizations:
    def test_corpus_statistics_transform_matches_dense_and_caches_analyzer(self):
        from experiments.corpus_stats import CorpusStatistics

        stats = CorpusStatistics(
            vocabulary={"software": 0, "cloud": 1, "handel": 2, "software cloud": 3},
            idf=np.array([1.5, 2.0, 1.2, 2.5], dtype=np.float64),
            n_documents=10,
            ngram_range=[1, 2],
            lowercase=True,
            sublinear_tf=True,
        )
        # Analyzer and feature_names are cached across calls.
        assert stats._analyzer() is stats._analyzer()
        assert stats.feature_names is stats.feature_names
        assert stats.feature_names == ["software", "cloud", "handel", "software cloud"]

        vec = stats.transform("Software software cloud unknownword")
        # Manual reference: software tf=2 -> 1+ln(2), cloud tf=1 -> 1, "software cloud" tf=1 -> 1
        ref = np.array([
            (1.0 + np.log(2.0)) * 1.5,
            1.0 * 2.0,
            0.0,
            1.0 * 2.5,
        ], dtype=np.float64)
        ref /= np.linalg.norm(ref)
        assert np.allclose(vec, ref, atol=1e-15)
        assert np.allclose(stats.transform("completely unknown"), np.zeros(4))

    def test_embedding_ranker_handles_seedless_sectors_and_batches(self, monkeypatch, tmp_path):
        from experiments import systems

        svc, model = _make_embedder(monkeypatch, tmp_path, dim=12)
        tax_path = tmp_path / "sectors.json"
        tax_path.write_text(json.dumps({
            "sectors": {
                "A": {"name": "Agri", "description": "Farming", "seed_keywords": ["farm"]},
                "B": {"name": "EmptySeeds", "description": "Other", "seed_keywords": []},
            }
        }), encoding="utf-8")

        monkeypatch.setattr(systems, "get_embedder", lambda name=None: svc)
        ranker = systems.EmbeddingRanker(
            use_description=False, use_seeds=True, taxonomy_path=tax_path
        )
        assert len(model.encode_calls) == 1
        assert np.allclose(ranker.sector_vectors[1], np.zeros(12))
        ranked = ranker.rank("farming crops")
        assert len(ranked) == 2
        assert all(np.isfinite(score) for _, score in ranked)

    def test_diagnose_pseudo_alignment_skips_zero_norm_centroid(self):
        from experiments.diagnose import pseudo_alignment

        vectors = np.array([[1.0, 0.0], [0.0, 1.0]])
        # Antipodal docs assigned to class 0 produce a zero-norm centroid.
        docs = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]])
        chosen = np.array([0, 0, 1])
        out = pseudo_alignment(vectors, docs, chosen, n_classes=2)
        assert 0 not in out
        assert out[1] == pytest.approx(1.0)

    def test_benchmark_classify_batch_bypasses_embedding_cache(self, monkeypatch):
        from experiments import benchmark, systems

        seen_kwargs = []

        class _SpyEmbedder:
            def embed_texts(self, texts, batch_size=32, use_cache=True):
                seen_kwargs.append(use_cache)
                return [np.ones(4, dtype=np.float32) for _ in texts]

            def embed_text(self, text, use_cache=True):
                return np.ones(4, dtype=np.float32)

        monkeypatch.setattr(systems, "get_embedder", lambda m, d="cpu": _SpyEmbedder())
        monkeypatch.setattr(
            benchmark,
            "load_taxonomy",
            lambda: {"A": {"name": "A", "description": "desc A"}, "B": {"name": "B", "description": "desc B"}},
        )
        _, classify_batch = benchmark.embedding_system("dummy-model")
        preds = classify_batch(["doc 1", "doc 2"])
        assert len(preds) == 2
        # First call embeds sectors (cached ok); batch timing call must pass use_cache=False.
        assert seen_kwargs == [True, False]
