# Rapport de mise en place et d'évaluation du système RAG

**Projet** : assistant intelligent d'analyse de performance — SportSee
**Auteur** : Thomas-Oshagan Haladjian · **Données** : 4 PDF de commentaires de matchs + `regular NBA.xlsx` (saison régulière 2024-25)

---

## 1. Contexte et objectifs

SportSee dispose d'un prototype d'assistant RAG donnant des résultats
encourageants sur ses archives textuelles, mais décevant sur les questions
chiffrées du type *« Quel joueur a le meilleur pourcentage de réussite à
3 points sur les 5 derniers matchs ? »*. La mission consiste à :

1. **Évaluer objectivement** le prototype (RAGAS, jeu de test métier,
   validation Pydantic, traçage Logfire) — étape 1 ;
2. **L'enrichir** avec les données Excel via une base SQL et un Tool
   LangChain — étape 2 ;
3. **Mesurer l'impact** de cet enrichissement (seconde évaluation,
   comparatif, analyse critique) — étape 3.

## 2. Audit du prototype existant

### 2.1 Architecture reçue

Chaîne RAG classique : extraction (PDF/OCR, XLSX) → chunking
(1500 caractères, 150 de chevauchement) → embeddings `mistral-embed` → index
FAISS (similarité cosinus) → recherche top-k → prompt augmenté →
`mistral-small-latest` → UI Streamlit.

### 2.2 Constats de l'audit

| Constat | Impact | Correction |
|---|---|---|
| SDK `mistralai 0.4.2` obsolète (pré-1.0) | incompatible avec RAGAS, LangChain récents, Pydantic AI | migration SDK 2.x (`feature/sdk-migration`) |
| Échec d'embedding ⇒ **vecteurs nuls insérés silencieusement** | chunks irrécupérables en recherche, biais invisible | retry + échec explicite (fail fast) |
| Deux blocs `except` dupliqués (code mort) dans `vector_store.py` | maintenance trompeuse | supprimés |
| README décrivant des modules inexistants (`database.py`, `query_classifier.py`) | audit faussé | README réaligné |
| PDF **scannés sans couche texte** (0 caractère extractible sans OCR) | OCR obligatoire, texte bruité | documenté ; dépendances OCR isolées |
| `regular NBA.xlsx` indexé comme **texte brut** (`df.to_string()` découpé en chunks) | cause racine des mauvaises réponses chiffrées : les lignes d'un même joueur sont éclatées entre chunks, les agrégations sont impossibles | base SQL + Tool (étape 2) |
| Aucun commit Git | aucune traçabilité | repo structuré en branches feature |

### 2.3 Pourquoi le RAG échoue sur les questions chiffrées

La recherche sémantique récupère des fragments de tableau (« *Player Team Age
GP ...* ») sans garantie de contenir la ligne pertinente, et le LLM doit
comparer 569 lignes qu'il ne voit jamais en entier. Classements, records et
agrégations exigent un moteur de calcul exact — d'où le Tool SQL.

## 3. Étape 1 — Évaluation structurée du prototype

### 3.1 Sécurisation des flux (Pydantic & Pydantic AI)

Chaque frontière du pipeline est validée (`utils/models.py`) :
`SourceDocument` (extraction) → `Chunk` (avant embedding) → `SearchResult`
(retrieval) → `RAGAnswer` (sortie LLM). La sortie du modèle est **forcée** dans
le schéma `RAGAnswer{answer, sources, grounded}` par un agent **Pydantic AI**
(retries automatiques si la sortie ne valide pas) : l'assistant cite ses
sources et déclare lui-même si sa réponse est fondée sur le contexte.

### 3.2 Jeu de test métier

28 questions catégorisées (schéma Pydantic `TestSet`), ground truths vérifiées
contre le corpus et recalculées depuis l'Excel :

| Catégorie | n | Exemple |
|---|---|---|
| `simple` | 5 | « Quel joueur est décrit comme la première option la plus efficace de l'histoire des playoffs ? » |
| `complex` | 5 | « Quels arguments les fans opposent-ils à… ? » (synthèse multi-chunks) |
| `noisy` | 4 | « cki le joueur le + efficace… ?? » (fautes, langage SMS) |
| `numeric` | 6 | « Quel joueur a marqué le plus de points ? » (réponse exacte attendue) |
| `mixed` | 4 | texte + chiffres (ajoutées à l'étape 3) |
| `out_of_scope` | 4 | refus attendu (données absentes, hors sujet, temps réel) |

### 3.3 Protocole RAGAS

- Métriques : `faithfulness`, `answer_relevancy`, `context_precision`,
  `context_recall` ;
- Juge : `mistral-large-latest` (LangChain wrapper), embeddings `mistral-embed` ;
- Exécution séquentielle (`max_workers=1`), cache de réponses re-prenable —
  contraintes du tier gratuit Mistral (~1 requête/s).

### 3.4 Observabilité (Logfire)

`utils/observability.py` instrumente Pydantic AI (appels LLM, retries,
validation de sortie) et les validations Pydantic ; spans manuels
`rag.retrieve` (sources, meilleur score), `rag.answer` (grounded, sources
citées), `sql_tool.attempt` (SQL généré, erreur éventuelle), `ingest.excel_to_db`
(compteurs de validation), `eval.case` / `eval.ragas`. Sans compte, les traces
s'affichent en console ; avec un token gratuit, elles sont explorables dans
l'UI web Logfire.

### 3.5 Résultats v1

> ⚠️ **À compléter après exécution** (`python scripts/evaluate_ragas.py --tag v1
> --no-sql-tool`) : insérer `evaluation/summary_v1.csv` et commenter les scores
> par catégorie (attendu : bons scores `simple`, faibles scores `numeric`).

## 4. Étape 2 — Intégration des données Excel et Tool SQL

### 4.1 Modélisation

SQLite (`database/sportsee.db`, SQLAlchemy 2.0) : `teams` (30), `players`
(568), `stats` (une ligne par joueur/saison, 35 colonnes, unicité
`(player_id, season)`), `reports` (référentiel des commentaires, texte complet
dans le vector store), `matches` (prêt, **vide** : aucune donnée match par
match fournie). Schéma détaillé et exemples de requêtes dans le README.

### 4.2 Ingestion validée (`scripts/load_excel_to_db.py`)

Anomalies **réellement détectées** par la validation Pydantic sur les données
livrées :

| Anomalie | Traitement |
|---|---|
| En-tête `3PM` converti par Excel en heure `15:00:00` | réparé au chargement |
| `Alondes Williams` : EFG% > 100 | ligne **rejetée** (règle dure) — 568/569 lignes insérées |
| `OREB + DREB ≠ REB` sur **206/569 lignes** (ex. Jokić : 203+693=896≠889) | conservées, anomalie **journalisée** (règle souple) |
| Noms altérés (« A,J, Lawson ») | conservés ; le tool utilise `LIKE` pour les noms |

### 4.3 Tool SQL (`utils/sql_tool.py`)

Text-to-SQL LangChain : schéma + 5 exemples few-shot dans le prompt
(classement, filtre anti-bruit `GP >= 40`, comparaison de joueurs, agrégation
par équipe, multicritère) ; garde-fous (SELECT unique, mots-clés interdits,
`LIMIT` forcé) ; une boucle d'auto-correction en cas d'erreur SQL. L'agent
Pydantic AI expose le tool et décide lui-même de l'appeler pour toute question
chiffrée, puis synthétise les lignes en français en citant « base SQL ».

## 5. Étape 3 — Seconde évaluation et comparatif

Protocole identique, même jeu de test étendu (`mixed`) : v1 = `--no-sql-tool`,
v2 = tool actif. `evaluation/compare_results.py` produit les tableaux
(`comparison*.csv`, `comparison.md`) et les graphiques
(`figures/global_comparison.png`, `figures/category_comparison.png`).

> ⚠️ **À compléter après exécution** : insérer les deux figures, le tableau
> comparatif et commenter (attendu : forte hausse sur `numeric` et `mixed`,
> stabilité sur `simple`/`complex`, vigilance sur les régressions éventuelles
> de `context_precision` quand le tool remplace le contexte documentaire).

## 6. Analyse critique — biais et limites

1. **Données incomplètes par construction** : aucune statistique match par
   match n'a été livrée. La question phare de la mission (« sur les 5 derniers
   matchs ») reste **sans réponse possible** ; le système est conçu pour le
   dire explicitement (`grounded=false`) plutôt qu'halluciner. Cas de test
   `oos-01`.
2. **Mapping NL→SQL** : sensible aux noms altérés (« A,J, Lawson »), aux
   ambiguïtés totaux/moyennes (la base stocke des totaux ; « meilleur
   marqueur » ≠ « meilleure moyenne ») et aux filtres implicites (un
   pourcentage n'a de sens qu'avec un minimum de matchs — few-shot dédié).
3. **Biais du juge LLM** : mêmes famille de modèles pour générer (small) et
   juger (large) → risque de complaisance intra-famille ; `answer_relevancy`
   pénalise mal les refus légitimes (`out_of_scope`), à lire avec le flag
   `grounded`.
4. **Corpus bruité** : OCR de threads Reddit (fautes, mise en page perdue,
   langues mêlées) — plafond naturel de `context_precision`.
5. **Contraintes du tier gratuit** : ~1 req/s ⇒ évaluation lente (~10-15 min
   par run) et séquentielle ; le cache de réponses rend les runs reprenables.
6. **Échantillon réduit** : 28 questions ; les moyennes par catégorie (4-6
   questions) sont indicatives, pas statistiquement robustes.

## 7. Conclusion et perspectives

Le prototype a été audité, migré, sécurisé (Pydantic/Pydantic AI), rendu
observable (Logfire) et enrichi d'un accès SQL exact aux statistiques. Le
dispositif d'évaluation (jeu de test versionné, métriques RAGAS, comparatif
outillé) rend toute évolution future **mesurable**. Pistes : données match par
match (débloquerait les questions « 5 derniers matchs »), re-ranking du
retrieval, few-shot dynamiques par similarité, juge d'une autre famille de
modèles pour le contrôle croisé, CI d'évaluation sur le jeu de test.
