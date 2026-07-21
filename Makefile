# Makefile — raccourcis pour le pipeline RAG (géré avec Poetry).
# Usage : `make <cible>`. `make` seul affiche l'aide.

POETRY ?= poetry
RUN    := $(POETRY) run

.DEFAULT_GOAL := help

# --------------------------------------------------------------------------- #
# Aide
# --------------------------------------------------------------------------- #
.PHONY: help
help: ## Affiche cette aide
	@echo "Pipeline RAG NBA — cibles disponibles :"
	@grep -E '^[a-zA-Z0-9_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| sort \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

# --------------------------------------------------------------------------- #
# Environnement
# --------------------------------------------------------------------------- #
.PHONY: setup
setup: install prepare ## Installation + préparation complète : système opérationnel en un run
	@echo ""
	@echo "Système opérationnel. Lancez l'interface avec : make run"

.PHONY: install
install: ## Installe les dépendances runtime (Poetry)
	$(POETRY) install

.PHONY: install-ocr
install-ocr: ## Installe aussi les dépendances OCR (lourdes — PyTorch)
	$(POETRY) install --with ocr

.PHONY: lock
lock: ## Reverrouille poetry.lock depuis pyproject.toml
	$(POETRY) lock

.PHONY: check
check: ## Valide la configuration Poetry
	$(POETRY) check

# --------------------------------------------------------------------------- #
# Préparation des données
# --------------------------------------------------------------------------- #
.PHONY: index
index: ## Construit l'index FAISS (PDF/XLSX -> chunks -> embeddings)
	$(RUN) python scripts/indexer.py

.PHONY: db
db: ## Charge l'Excel dans SQLite (validation Pydantic)
	$(RUN) python scripts/load_excel_to_db.py

.PHONY: prepare
prepare: index db ## Prépare toutes les données (index FAISS + base SQLite)

# --------------------------------------------------------------------------- #
# Application
# --------------------------------------------------------------------------- #
.PHONY: run
run: ## Lance l'interface Streamlit (http://localhost:8501)
	$(RUN) streamlit run scripts/MistralChat.py

# --------------------------------------------------------------------------- #
# Évaluation
# --------------------------------------------------------------------------- #
.PHONY: eval-v1
eval-v1: ## Évalue le système v1 (RAG seul)
	$(RUN) python scripts/evaluate_ragas.py --tag v1 --no-sql-tool

.PHONY: eval-v2
eval-v2: ## Évalue le système v2 (RAG + Tool SQL)
	$(RUN) python scripts/evaluate_ragas.py --tag v2

.PHONY: eval
eval: eval-v1 eval-v2 ## Lance les deux évaluations (v1 puis v2)

.PHONY: compare
compare: ## Compare les résultats v1/v2 (tableaux + graphiques PNG)
	$(RUN) python evaluation/compare_results.py

# --------------------------------------------------------------------------- #
# Nettoyage
# --------------------------------------------------------------------------- #
.PHONY: clean
clean: ## Supprime les artefacts générés (index, base, caches)
	rm -rf vector_db/ database/ *.db
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
