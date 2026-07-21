# SportSee — Assistant RAG NBA (audit, extension SQL et évaluation)

Assistant intelligent d'analyse de performance pour les coachs et analystes
basketball : RAG (FAISS + Mistral) sur les commentaires de matchs, enrichi d'un
**Tool SQL** pour les questions chiffrées, **évalué avec RAGAS** et **tracé avec
Pydantic Logfire**.

> 📄 Le rapport complet (audit, méthodologie, résultats, analyse critique) est
> dans [rapport/rapport.md](rapport/rapport.md).

## Principe de fonctionnement

Le système répond en français à des questions métier sur deux sources de nature
différente, et route chaque question vers la source appropriée :

| Type de question | Source interrogée | Exemple |
|---|---|---|
| Qualitative (opinions, faits de match) | recherche sémantique dans les commentaires de matchs | « Que disent les fans de Julius Randle ? » |
| Chiffrée (classement, agrégation, comparaison) | requête SQL générée sur la base de statistiques | « Quel joueur a marqué le plus de points ? » |
| Sans réponse dans les données | aucune — refus explicite | « Et sur les 5 derniers matchs ? » |

Ce routage est décidé par le modèle lui-même : il dispose d'un outil
d'interrogation SQL et l'appelle lorsque la question exige un chiffre exact.
Chaque réponse est renvoyée dans un format structuré et validé
(`réponse`, `sources`, `grounded`), ce dernier indicateur signalant si la
réponse est effectivement fondée sur les données récupérées.

La qualité du système est mesurée automatiquement : 28 questions métier dont la
réponse attendue est connue sont rejouées et notées sur 4 métriques, chacune
confrontée à un seuil minimal documenté
([evaluation/thresholds.json](evaluation/thresholds.json)).

### Terminologie

| Terme | Définition |
|---|---|
| **RAG** (*Retrieval-Augmented Generation*) | Architecture où le modèle récupère d'abord les documents pertinents, puis rédige sa réponse à partir de ceux-ci, au lieu de s'appuyer sur sa mémoire d'entraînement |
| **Embedding** | Représentation vectorielle d'un texte permettant de mesurer une proximité sémantique entre deux passages, indépendamment du vocabulaire employé |
| **Vector store** (FAISS) | Index stockant ces vecteurs et permettant une recherche par similarité à faible latence |
| **Tool SQL** | Fonction exposée au modèle, qui traduit une question en langage naturel en requête SQL, l'exécute et lui retourne les lignes |
| **RAGAS** | Bibliothèque d'évaluation automatisée de systèmes RAG, utilisant un LLM comme juge |
| **Faithfulness** | Part des affirmations de la réponse effectivement soutenues par le contexte fourni (indicateur d'hallucination) |
| **Answer relevancy** | Adéquation entre la réponse produite et la question posée |
| **Context precision / recall** | Qualité de la récupération : pertinence des passages retournés (précision) et couverture de l'information nécessaire (rappel) |
| **Logfire** | Plateforme d'observabilité (Pydantic) traçant les étapes, erreurs et durées d'exécution de la chaîne |

## Architecture

```mermaid
flowchart LR
    subgraph Préparation
        A[inputs/ PDF + XLSX] -->|scripts/indexer.py| B[(vector_db/ FAISS)]
        A -->|scripts/load_excel_to_db.py| C[(database/sportsee.db)]
    end
    subgraph Chaîne RAG
        Q[Question] --> R[RAGChain]
        R -->|recherche sémantique| B
        R -->|question chiffrée| T[utils/sql_tool.py]
        T --> C
        R --> P[Agent Pydantic AI\noutput_type=RAGAnswer]
    end
    P --> UI[scripts/MistralChat.py Streamlit]
    P --> E[scripts/evaluate_ragas.py RAGAS]
    R -.traces.-> L[Pydantic Logfire]
```

- **Retrieval** : embeddings `mistral-embed`, index FAISS IndexFlatIP (cosinus),
  chunks de 1500 caractères (150 de chevauchement).
- **Génération** : agent Pydantic AI (`mistral-small-latest`) à sortie structurée
  `RAGAnswer{answer, sources, grounded}` — la réponse cite ses sources et déclare
  si elle est fondée sur le contexte.
- **Routage** : pour les questions chiffrées, l'agent appelle le tool
  `query_stats_database` (text-to-SQL LangChain avec few-shot et garde-fous)
  au lieu du contexte documentaire.
- **Validation** : chaque frontière du pipeline est validée par Pydantic
  (`utils/models.py`) — documents, chunks, résultats de recherche, lignes Excel,
  jeu de test.
- **Observabilité** : spans Logfire sur retrieval, génération, tool SQL,
  ingestion et évaluation (`utils/observability.py`).

## Installation

Dépendances gérées avec [Poetry](https://python-poetry.org/) (Python 3.13) —
versions exactes verrouillées dans `poetry.lock` pour un environnement reproductible.

```bash
cp .env.example .env                              # puis renseigner MISTRAL_API_KEY
make setup                                        # installe les dépendances ET prépare les données
```

`make setup` enchaîne l'installation, la construction de l'index vectoriel et le
chargement de la base SQLite : le système est opérationnel à l'issue de cette
seule commande (`make run` lance ensuite l'interface). Pour dissocier les
étapes : `poetry install`, puis `make prepare`.

Préfixez les commandes par `poetry run` (ex. `poetry run streamlit run scripts/MistralChat.py`)
ou ouvrez un shell dans le venv avec `poetry env activate`.

- Clé API Mistral (tier gratuit « Experiment ») : [console.mistral.ai](https://console.mistral.ai/)
- Optionnel — export des traces : compte gratuit [Logfire](https://logfire.pydantic.dev/)
  et `LOGFIRE_TOKEN` dans `.env` (sans token, les traces s'affichent en console).
- Les PDF fournis sont **scannés** (aucune couche texte) : la reconstruction de
  l'index nécessite les dépendances OCR (groupe optionnel `ocr`, lourdes —
  PyTorch), installées avec `poetry install --with ocr`. Inutile si `vector_db/`
  existe déjà.

## Utilisation

Un `Makefile` fournit un raccourci pour chaque étape (`make help` liste toutes
les cibles) : `make prepare` (données), `make run` (application), `make eval`
puis `make compare` (évaluation). Les commandes détaillées ci-dessous restent
équivalentes.

```bash
# 1. Préparation des données
poetry run python scripts/indexer.py            # PDF/XLSX -> chunks validés -> embeddings -> FAISS
poetry run python scripts/load_excel_to_db.py   # XLSX -> validation Pydantic -> SQLite

# 2. Application
poetry run streamlit run scripts/MistralChat.py # http://localhost:8501

# 3. Évaluation (étapes 1 et 3 de la mission)
poetry run python scripts/evaluate_ragas.py --tag v1 --no-sql-tool   # système v1 : RAG seul
poetry run python scripts/evaluate_ragas.py --tag v2                 # système v2 : RAG + Tool SQL
poetry run python evaluation/compare_results.py              # tableaux + graphiques v1 vs v2
```

`scripts/evaluate_ragas.py` met en cache chaque réponse (`evaluation/answers_<tag>.json`) :
un run interrompu par le rate limit reprend là où il s'était arrêté. Deux options
évitent de repayer des appels API :

```bash
# Recalculer une seule métrique et la fusionner dans les résultats existants
poetry run python scripts/evaluate_ragas.py --tag v2 --metrics faithfulness

# Reconstruire le tableau PASS/FAIL après avoir modifié les seuils (aucun appel API)
poetry run python scripts/evaluate_ragas.py --tag v2 --summarize-only
```

## Structure du projet

```
.
├── Makefile                  # Raccourcis `make` pour chaque étape du pipeline
├── scripts/                  # Points d'entrée exécutables (lancés depuis la racine)
│   ├── MistralChat.py        # UI Streamlit (couche fine sur la chaîne RAG)
│   ├── indexer.py            # Préparation : documents -> index FAISS
│   ├── load_excel_to_db.py   # Préparation : Excel -> SQLite (validation Pydantic)
│   └── evaluate_ragas.py     # Évaluation RAGAS (juge mistral-large)
├── evaluation/
│   ├── testset.json          # 28 questions métier catégorisées + ground truths
│   ├── thresholds.json       # Seuils de performance attendus (justifiés)
│   ├── compare_results.py    # Comparatif v1/v2 (tableaux + PNG)
│   └── archive/              # Résultats v2 non corrigés (cf. rapport §5.1)
├── rapport/rapport.md        # Rapport de mise en place et d'évaluation
├── utils/
│   ├── config.py             # Configuration centralisée
│   ├── models.py             # Schémas Pydantic (tous les flux)
│   ├── data_loader.py        # Extraction PDF (OCR) / DOCX / TXT / CSV / XLSX
│   ├── vector_store.py       # Index FAISS + embeddings Mistral
│   ├── rag_chain.py          # Chaîne RAG headless (agent Pydantic AI + tool)
│   ├── sql_tool.py           # Tool LangChain text-to-SQL (few-shot + garde-fous)
│   ├── db_models.py          # Schéma SQLAlchemy (teams, players, stats, matches, reports)
│   └── observability.py      # Configuration Logfire
├── inputs/                   # Données de la mission (4 PDF + regular NBA.xlsx)
├── vector_db/                # Index FAISS + chunks (généré)
└── database/                 # sportsee.db (généré)
```

## Base de données

Schéma relationnel SQLite (`utils/db_models.py`) :

| Table | Contenu | Clés |
|---|---|---|
| `teams` | 30 équipes (code, nom) | PK `code` |
| `players` | 568 joueurs validés | PK `id`, FK `team_code` |
| `stats` | totaux saison 2024-25 par joueur (35 colonnes) | PK `id`, FK `player_id`, unique `(player_id, season)` |
| `reports` | référentiel des commentaires de matchs (texte complet dans FAISS) | PK `id`, FK `match_id` |
| `matches` | prêt pour des données match par match — **vide** (non fournies) | PK `id`, FK équipes |

Exemples de requêtes générées par le tool :

```sql
-- Meilleur marqueur
SELECT p.name, t.name AS team, s.pts FROM stats s
JOIN players p ON p.id = s.player_id
JOIN teams t ON t.code = p.team_code
ORDER BY s.pts DESC LIMIT 5;

-- Meilleur % à 3 points avec un minimum de matchs (anti-bruit)
SELECT p.name, s.fg3_pct, s.gp FROM stats s
JOIN players p ON p.id = s.player_id
WHERE s.gp >= 40 ORDER BY s.fg3_pct DESC LIMIT 5;

-- Agrégation multicritère
SELECT p.name, p.age, s.usg_pct, s.ts_pct FROM stats s
JOIN players p ON p.id = s.player_id
WHERE p.age > 30 AND s.usg_pct > 25 AND s.ts_pct > 60
ORDER BY s.ts_pct DESC LIMIT 10;
```

## Méthodologie d'évaluation

- **Jeu de test** : 28 questions métier en 6 catégories — `simple`, `complex`,
  `noisy` (fautes/langage SMS), `numeric` (chiffrées), `mixed` (texte + chiffres,
  ajoutées à l'étape 3), `out_of_scope` (robustesse/refus attendu) — validées par
  un schéma Pydantic, ground truths vérifiées contre le corpus et la base SQL.
- **Métriques RAGAS** : `faithfulness` (ancrage / anti-hallucination),
  `answer_relevancy` (adéquation à la question), `context_precision` et
  `context_recall` (qualité du retrieval) ; juge `mistral-large-latest` +
  embeddings `mistral-embed`. Justification détaillée dans le rapport §3.3.
- **Seuils** : chaque métrique est confrontée à un minimum attendu, défini et
  justifié dans `evaluation/thresholds.json` ; les scripts marquent chaque score
  PASS ou FAIL. v1 échoue sur 2 des 4 seuils, v2 les satisfait tous.
- **Protocole** : v1 = RAG seul (`--no-sql-tool`), v2 = RAG + Tool SQL, même jeu
  de test, exécution séquentielle (rate limit du tier gratuit ~1 req/s).

## Workflow Git

`main` = étapes validées ; `dev` = intégration ; une branche `feature/*` par
fonctionnalité (migration SDK, validation Pydantic, évaluation RAGAS, Logfire,
base SQL, tool SQL, évaluation v2, rapport), mergée dans `dev` en `--no-ff`.
