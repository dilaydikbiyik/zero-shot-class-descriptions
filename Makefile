# Prefer this project's virtualenv, so `make` works without activating it.
# Falls back to python3, then python. Override with: make PYTHON=/path/to/python
PYTHON ?= $(shell \
	if [ -x .venv/bin/python ]; then echo .venv/bin/python; \
	elif command -v python3 >/dev/null 2>&1; then command -v python3; \
	else echo python; fi)

.PHONY: help install reproduce test lint annotate merge verify verify-new verify-apply second-annotator second-annotator-score llm-baseline llm-baseline-local llm-baseline-second llm-baseline-definitions study rocchio-preregister rocchio rocchio-definitions-preregister rocchio-definitions paper-tables paper submission demo clean rocchio-mpnet-preregister rocchio-mpnet rocchio-labse-preregister rocchio-labse references preprint independent-descriptions description-source-preregister description-source rocchio-sensitivity abstention dose-response description-noise hierarchy synthetic margin-bound brown-preregister brown arxiv-fetch arxiv-preregister arxiv official-nace-fetch official-nace-preregister official-nace encoder-mechanism-preregister encoder-mechanism turkish-fetch turkish-native-export turkish-native-merge turkish-preregister turkish labelfree-preregister labelfree labelfree-threshold extended-set extended-model-labels extended-merge extended-preregister extended-eval author-coding author-coding-score model-coding translate-queue benchmark benchmark-second-device overlap-estimate rewrite-priority diagnose submission-record

help:
	@echo "Using PYTHON = $(PYTHON)"
	@echo
	@echo "  install       Install dependencies into .venv (creating it if needed)"
	@echo "  reproduce     Re-run baselines, ablation and error analysis into results/"
	@echo "  test          Run the test suite"
	@echo "  lint          Run flake8 over the source and experiment packages"
	@echo "  annotate      Build the stratified annotation queue, then open the tool"
	@echo "  merge         Merge the annotated queue back into the evaluation set"
	@echo "                (use: make merge ARGS=--replace)"
	@echo "  verify        Score the human check of the model-assisted labels"
	@echo "  verify-new    Draw a fresh check sample, excluding the pilot documents"
	@echo "  verify-apply  Promote the verified answers to final labels"
	@echo "  second-annotator        Blind German-only sample for a second annotator"
	@echo "  second-annotator-score  Human-versus-human agreement once it is filled in"
	@echo "  llm-baseline  Run the paid LLM zero-shot baseline (needs OPENAI_API_KEY)"
	@echo "  llm-baseline-local  Same prompt, open model run locally (downloads 15.2 GB once)"
	@echo "  llm-baseline-second A second open model, another family (downloads 7.6 GB once)"
	@echo "  llm-baseline-definitions  The same model given the definitions, not the names"
	@echo "  study         Class-description studies: language, content, replication"
	@echo "  rocchio-preregister  Label-free causal test, step 1: write the prediction"
	@echo "  rocchio       Step 2: accuracy, checked against the committed prediction"
	@echo "  rocchio-definitions-preregister / rocchio-definitions  The same, from written definitions"
	@echo "  description-source-preregister / description-source  Definitions written by a model"
	@echo "                from a different family than the labeller, tested the same way"
	@echo "  rocchio-sensitivity  The same update over a grid of K and beta, as a check"
	@echo "  abstention / dose-response / description-noise / hierarchy / synthetic"
	@echo "  overlap-estimate  price of the regime check when it has no labels"
	@echo "  rewrite-priority  what ranking classes by the estimate actually buys"
	@echo "  diagnose          run the advice on your own taxonomy and unlabelled pool"
	@echo "  submission-record pin the commit and digests of what was submitted"
	@echo "                How much writing pays, what a wrong description costs, when to"
	@echo "                decline, whether depth matters, and why alignment is the quantity"
	@echo "  brown-preregister / brown  A fourth corpus, predicted before it was tested"
	@echo "  extended-set / extended-preregister / extended-eval  A second German set, four"
	@echo "                times the size, with two labellers and its own registered predictions"
	@echo "  labelfree-preregister / labelfree  The same quantity estimated with no labels,"
	@echo "                over all five corpora, predicted before it was tested"
	@echo "  arxiv-fetch / arxiv-preregister / arxiv  Thousands of abstracts, author-assigned"
	@echo "                labels and arXiv's own category descriptions"
	@echo "  official-nace-fetch / official-nace-preregister / official-nace  The statistical"
	@echo "                office's own German class texts, written before this project"
	@echo "  encoder-mechanism-preregister / encoder-mechanism  The per-class quantity, not"
	@echo "                only the effect, measured on all four encoders"
	@echo "  paper-tables  Regenerate paper/tables/*.tex from results/"
	@echo "  paper         Build paper/main.pdf (needs tectonic: brew install tectonic)"
	@echo "  submission    Anonymous review PDF and code archive in dist/, checked"
	@echo "                (needs private/identity.txt: the strings to remove, untracked)"
	@echo "  demo          Re-render the README demo GIF from results/"
	@echo "  benchmark-second-device  The same cost protocol with the encoders on the GPU"
	@echo "  clean         Remove generated results and caches"

install:
	@test -d .venv || python3 -m venv .venv
	.venv/bin/python -m pip install --upgrade pip
	.venv/bin/python -m pip install -r requirements.txt
	@echo
	@echo 'Done. make targets use .venv automatically.'
	@echo 'For bare python commands, activate it first: source .venv/bin/activate'

# --extra-ablations: the mpnet and English-pivot rows are in the paper, so a
# reproduction that skips them does not reproduce the paper.
reproduce:
	$(PYTHON) run.py --config config/config.yaml --extra-ablations

test:
	$(PYTHON) -m pytest tests/ -q

lint:
	$(PYTHON) -m flake8 src/ experiments/ tools/ tests/ main.py run.py quickstart.py conftest.py

annotate:
	$(PYTHON) -m experiments.build_annotation_queue --target 300
	@echo
	@echo "Opening the annotation tool. Load results/annotation_queue.csv in it."
	@echo "(make translate-queue first adds an English translation beside each text.)"
	@command -v open >/dev/null 2>&1 && open tools/annotate.html || \
		echo "Open tools/annotate.html in your browser."

translate-queue:
	$(PYTHON) -m experiments.translate_queue

merge:
	$(PYTHON) -m experiments.merge_annotations $(ARGS)

verify:
	$(PYTHON) -m experiments.verify_labels

verify-new:
	$(PYTHON) -m experiments.verify_labels --fresh

verify-apply:
	$(PYTHON) -m experiments.verify_labels --apply

second-annotator:
	$(PYTHON) -m experiments.verify_labels --second-build

second-annotator-score:
	$(PYTHON) -m experiments.verify_labels --second-score

# Billed to the account behind OPENAI_API_KEY. gpt-4o-mini is a different model
# family from the labeller, which a fair comparison against these labels needs.
llm-baseline:
	@test -n "$$OPENAI_API_KEY" || { echo "Set OPENAI_API_KEY first; this run is billed to that account."; exit 1; }
	$(PYTHON) -m experiments.run_experiments --with-llm

# An open instruction-tuned model run locally: no key, no bill. Downloads
# Qwen2.5-7B-Instruct (15.2 GB, Apache-2.0) on first use. Kept out of
# `reproduce` so that reproducing the paper never needs the download.
llm-baseline-local:
	$(PYTHON) -m experiments.run_llm_baseline

# A second open model, from a family that is neither the first's nor the
# labeller's. It answers only in float32: in half precision on Metal it returns
# empty strings, which the first run of it measured instead of the model.
# The same 7B model, given the class definitions the encoder ranks instead of
# the section names. Exploratory, and it does not help: the effect does not
# transfer to a prompted model through this prompt.
llm-baseline-definitions:
	$(PYTHON) -m experiments.run_llm_baseline --menu definitions

llm-baseline-second:
	$(PYTHON) -m experiments.run_llm_baseline --model microsoft/Phi-3-mini-4k-instruct \
		--device cpu --dtype float32

study:
	$(PYTHON) -m experiments.run_description_study
	$(PYTHON) -m experiments.run_description_study --encoder paraphrase-multilingual-mpnet-base-v2
	$(PYTHON) -m experiments.run_description_study --encoder sentence-transformers/LaBSE
	$(PYTHON) -m experiments.run_description_study --encoder BAAI/bge-m3
	$(PYTHON) -m experiments.run_language_match --no-seeds
	$(PYTHON) -m experiments.run_replication
	$(PYTHON) -m experiments.run_reuters
	$(PYTHON) -m experiments.lexical_gap
	$(PYTHON) -m experiments.run_gap_analysis
	$(PYTHON) -m experiments.run_predictor_search
	$(PYTHON) -m experiments.robustness
	$(PYTHON) -m experiments.retired_set
	$(PYTHON) -m experiments.run_rocchio
	$(PYTHON) -m experiments.run_rocchio --study definitions
	$(PYTHON) -m experiments.run_rocchio --study mpnet
	$(PYTHON) -m experiments.run_rocchio --study labse
	$(PYTHON) -m experiments.run_references
	$(PYTHON) -m experiments.run_description_source
	$(PYTHON) -m experiments.run_brown
	$(PYTHON) -m experiments.run_arxiv
	$(PYTHON) -m experiments.rocchio_sensitivity
	$(PYTHON) -m experiments.run_dose_response
	$(PYTHON) -m experiments.run_description_noise
	$(PYTHON) -m experiments.run_hierarchy
	$(PYTHON) -m experiments.run_synthetic
	$(PYTHON) -m experiments.run_abstention
	$(PYTHON) -m experiments.run_overlap_estimate
	$(PYTHON) -m experiments.run_rewrite_priority
	$(PYTHON) -m experiments.effect_sizes

rocchio-preregister:
	$(PYTHON) -m experiments.run_rocchio --preregister

rocchio:
	$(PYTHON) -m experiments.run_rocchio

rocchio-definitions-preregister:
	$(PYTHON) -m experiments.run_rocchio --study definitions --preregister

rocchio-definitions:
	$(PYTHON) -m experiments.run_rocchio --study definitions

paper-tables:
	$(PYTHON) -m experiments.export_latex

# The ACL style files are fetched at a pinned commit rather than vendored:
# the upstream repository carries no licence file.
ACL_STYLE_REV = d5adc823ff0f80f98c80405ca0ab66c68e684409
ACL_STYLE_URL = https://raw.githubusercontent.com/acl-org/acl-style-files/$(ACL_STYLE_REV)

paper/acl.sty paper/acl_natbib.bst:
	curl -sfL -o $@ $(ACL_STYLE_URL)/$(notdir $@)

paper: paper-tables paper/acl.sty paper/acl_natbib.bst
	cd paper && tectonic -X compile main.tex
	@echo "Wrote paper/main.pdf"

preprint: paper
	mkdir -p dist
	sed 's/\\usepackage\[review\]{acl}/\\usepackage[preprint]{acl}/' paper/main.tex > paper/preprint.tex
	cd paper && tectonic -X compile preprint.tex --outdir ../dist; status=$$?; rm -f preprint.tex; exit $$status
	@echo "Wrote dist/preprint.pdf: named, page-numbered, for arXiv"

submission: paper
	$(PYTHON) -m experiments.submission

demo:
	$(PYTHON) tools/make_demo_gif.py

clean:
	rm -rf results/*.json results/*.csv results/tables/*.md
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +

rocchio-mpnet-preregister:
	$(PYTHON) -m experiments.run_rocchio --study mpnet --preregister

rocchio-mpnet:
	$(PYTHON) -m experiments.run_rocchio --study mpnet

rocchio-labse-preregister:
	$(PYTHON) -m experiments.run_rocchio --study labse --preregister
	@echo "Commit results/rocchio_labse_preregistration.json before the next step."

rocchio-labse:
	$(PYTHON) -m experiments.run_rocchio --study labse

extended-set:
	$(PYTHON) -m experiments.build_extended_set --draw
	@echo "Now label data/evaluation/extended_queue.json, then:"
	@echo "  make extended-model-labels && make extended-merge"

extended-model-labels:
	$(PYTHON) -m experiments.build_extended_set --model-labels

extended-merge:
	$(PYTHON) -m experiments.build_extended_set --merge

extended-preregister:
	$(PYTHON) -m experiments.run_extended_eval --preregister
	@echo "Commit results/extended_eval_preregistration.json before the next step."

extended-eval:
	$(PYTHON) -m experiments.run_extended_eval

labelfree-preregister:
	$(PYTHON) -m experiments.run_labelfree_predictor --preregister
	@echo "Commit results/labelfree_predictor_preregistration.json before the next step."

labelfree:
	$(PYTHON) -m experiments.run_labelfree_predictor

labelfree-threshold:
	$(PYTHON) -m experiments.run_labelfree_threshold

official-nace-fetch:
	$(PYTHON) -m experiments.fetch_official_nace

official-nace-preregister:
	$(PYTHON) -m experiments.run_official_nace --preregister
	@echo "Commit results/official_nace_preregistration.json before the next step."

official-nace:
	$(PYTHON) -m experiments.run_official_nace

encoder-mechanism-preregister:
	$(PYTHON) -m experiments.run_encoder_mechanism --preregister
	@echo "Commit results/encoder_mechanism_preregistration.json before the next step."

encoder-mechanism:
	$(PYTHON) -m experiments.run_encoder_mechanism

turkish-fetch:
	$(PYTHON) -m experiments.fetch_turkish

turkish-native-export:
	$(PYTHON) -m experiments.native_descriptions --export

turkish-native-merge:
	$(PYTHON) -m experiments.native_descriptions --merge

turkish-preregister:
	$(PYTHON) -m experiments.run_turkish --preregister
	@echo "Commit results/turkish_preregistration.json before the next step."

turkish:
	$(PYTHON) -m experiments.run_turkish

arxiv-fetch:
	$(PYTHON) -m experiments.fetch_arxiv --taxonomy
	$(PYTHON) -m experiments.fetch_arxiv

arxiv-preregister:
	$(PYTHON) -m experiments.run_arxiv --preregister
	@echo "Commit results/arxiv_preregistration.json before the next step."

arxiv:
	$(PYTHON) -m experiments.run_arxiv

brown-preregister:
	$(PYTHON) -m experiments.run_brown --preregister
	@echo "Commit results/brown_preregistration.json before the next step."

brown:
	$(PYTHON) -m experiments.run_brown

abstention:
	$(PYTHON) -m experiments.run_abstention

dose-response:
	$(PYTHON) -m experiments.run_dose_response

description-noise:
	$(PYTHON) -m experiments.run_description_noise

hierarchy:
	$(PYTHON) -m experiments.run_hierarchy

synthetic:
	$(PYTHON) -m experiments.run_synthetic

margin-bound:
	$(PYTHON) -m experiments.run_margin_bound

overlap-estimate:
	$(PYTHON) -m experiments.run_overlap_estimate

rewrite-priority:
	$(PYTHON) -m experiments.run_rewrite_priority

# Run this after `make submission`, on the day, with the venue named.
submission-record:
	$(PYTHON) tools/submission_record.py --venue "$(VENUE)" \
		$(if $(TAG),--tag $(TAG),) > docs/submission_v1.md
	@echo "Wrote docs/submission_v1.md. Verify after tagging:"
	@echo "  $(PYTHON) tools/submission_record.py --verify docs/submission_v1.md"


# The advice, on somebody else's taxonomy. TAXONOMY and POOL are theirs;
# REWRITTEN is optional and turns the run into a check of a rewrite.
diagnose:
	$(PYTHON) -m experiments.diagnose --taxonomy $(TAXONOMY) --documents $(POOL) \
		$(if $(REWRITTEN),--rewritten $(REWRITTEN),) $(if $(OUT),--out $(OUT),)

rocchio-sensitivity:
	$(PYTHON) -m experiments.rocchio_sensitivity

independent-descriptions:
	$(PYTHON) -m experiments.write_descriptions

description-source-preregister:
	$(PYTHON) -m experiments.run_description_source --preregister
	@echo "Commit results/description_source_preregistration.json before the next step."

description-source:
	$(PYTHON) -m experiments.run_description_source

references:
	$(PYTHON) -m experiments.run_references

author-coding:
	$(PYTHON) -m experiments.code_errors --build

author-coding-score:
	$(PYTHON) -m experiments.code_errors
	$(PYTHON) -m experiments.export_latex

model-coding:
	$(PYTHON) -m experiments.code_errors --model
	$(PYTHON) -m experiments.export_latex

benchmark-second-device:
	$(PYTHON) -m experiments.benchmark --device mps --skip-llm

benchmark:
	$(PYTHON) -m experiments.benchmark
	$(PYTHON) -m experiments.export_latex
