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

**Couverture des trois formes de robustesse.** Le jeu de test et le corpus
couvrent les trois situations dégradées attendues d'un système RAG :

| Forme de robustesse | Où elle est éprouvée |
|---|---|
| **Questions hors domaine** | catégorie `out_of_scope` : sujet étranger au basket (`oos-02`, Coupe du Monde de football), donnée jamais collectée (`oos-03`, salaires), temps réel inaccessible (`oos-04`) |
| **Bruit dans les documents** | **intrinsèque au corpus** : les 4 PDF sont des captures de threads Reddit **scannées**, sans couche texte, reconstruites par OCR — fautes, mise en page perdue, français et anglais mêlés, fragments d'interface (« Répondre », « Comm. du top 1% »). C'est ce bruit qui plafonne mécaniquement le `context_precision` (§6) |
| **Bruit dans les questions** | catégorie `noisy` : fautes d'orthographe, langage SMS, absence de ponctuation (« cki le joueur le + efficace… ?? ») |
| **Absence de contexte pertinent** | `oos-01` : la question emblématique de la mission (« sur les 5 derniers matchs ») porte sur une granularité **absente de toutes les sources** ; la réponse attendue est un refus explicite, pas une approximation |

### 3.3 Protocole RAGAS

**Choix des métriques.** Les quatre métriques retenues couvrent les deux moitiés
de la chaîne — ce que le système *récupère*, et ce qu'il en *fait* :

| Métrique | Ce qu'elle mesure | Pourquoi elle est indispensable ici |
|---|---|---|
| `faithfulness` | la réponse est-elle soutenue par le contexte fourni ? | **La plus critique** : c'est le garde-fou anti-hallucination. Un coach qui prépare un match sur une statistique inventée prend une décision fausse. C'est aussi la métrique qui a révélé l'artefact de mesure du §5.1 |
| `answer_relevancy` | la réponse traite-t-elle réellement la question ? | Une réponse peut être parfaitement fidèle au contexte et pourtant hors sujet (par exemple récitée à partir du mauvais chunk). Mesure l'utilité métier de la réponse |
| `context_precision` | les passages récupérés sont-ils pertinents ? | Diagnostique le **retriever** : un contexte pollué augmente le coût en tokens et le risque de réponse à côté |
| `context_recall` | le contexte contient-il l'information nécessaire ? | **La métrique décisive pour la mission** : c'est elle qui prouve que le RAG seul ne peut pas répondre aux questions chiffrées (0.000 en v1) et que le Tool SQL corrige le problème (0.667 en v2) |

Les deux premières évaluent la **génération**, les deux dernières le
**retrieval** : un score global médiocre est ainsi immédiatement attribuable à
l'une ou l'autre moitié du système, ce qui oriente la correction.

**Choix du juge.** `mistral-large-latest` (via wrapper LangChain) et embeddings
`mistral-embed` : rester chez le même fournisseur permet de tenir la contrainte
du tier gratuit avec une seule clé API, au prix d'un biais de complaisance
intra-famille assumé et documenté (§6.3). Le modèle jugé étant
`mistral-small-latest`, le juge est au moins d'une classe supérieure au modèle
évalué.

**Exécution.** Séquentielle (`max_workers=1`), cache de réponses re-prenable —
contraintes du tier gratuit Mistral (~1 requête/s).

**Seuils de performance.** Les scores ne sont pas lus dans l'absolu : chaque
métrique est confrontée à un minimum attendu, défini et justifié dans
`evaluation/thresholds.json` (§3.5), et les scripts marquent chaque résultat
PASS ou FAIL.

### 3.4 Observabilité (Logfire)

`utils/observability.py` instrumente Pydantic AI (appels LLM, retries,
validation de sortie) et les validations Pydantic ; spans manuels
`rag.retrieve` (sources, meilleur score), `rag.answer` (grounded, sources
citées), `sql_tool.attempt` (SQL généré, erreur éventuelle), `ingest.excel_to_db`
(compteurs de validation), `eval.case` / `eval.ragas`. Sans compte, les traces
s'affichent en console ; avec un token gratuit, elles sont explorables dans
l'UI web Logfire.

### 3.5 Résultats v1

Exécution réelle du 21/07/2026 (`scripts/evaluate_ragas.py --tag v1 --no-sql-tool`),
28 questions, juge `mistral-large-latest` — durée ≈ 2 h 05 en séquentiel
(tier gratuit). Source : `evaluation/summary_v1.csv`.

| Catégorie | faithfulness | answer_relevancy | context_precision | context_recall |
|---|---|---|---|---|
| `complex` | 0.741 | 0.949 | 0.957 | 1.000 |
| `simple` | 0.851 | 0.551 | 0.267 | 0.267 |
| `noisy` | 0.917 | 0.416 | 0.729 | 0.750 |
| `mixed` | 0.909 | 0.228 | 0.250 | 0.375 |
| `numeric` | 0.664 | 0.158 | **0.242** | **0.000** |
| `out_of_scope`¹ | 1.000 | 0.000 | 0.375 | 0.500 |
| **Global (hors `out_of_scope`)** | **0.802** | **0.459** | **0.478** | **0.451** |
| *Seuil attendu* | *0.80* ✅ | *0.60* ❌ | *0.40* ✅ | *0.60* ❌ |

> ¹ La catégorie `out_of_scope` est **exclue de la moyenne globale** (mais
> conservée dans le détail ci-dessus). Elle regroupe des refus légitimes que
> RAGAS note `answer_relevancy` = 0 par construction : les inclure ferait
> chuter la moyenne pour un comportement pourtant correct (cf. §6.3). Sa
> conformité se lit sur `faithfulness` (1.000) et sur le drapeau `grounded`.

**Confrontation aux seuils attendus** (définis et justifiés dans
`evaluation/thresholds.json`, cf. §3.3) : le prototype v1 tient la fidélité
(0.802 ≥ 0.80) et la précision du contexte (0.478 ≥ 0.40), mais **échoue sur
deux des quatre seuils** — `answer_relevancy` (0.459 < 0.60) et
`context_recall` (0.451 < 0.60). Autrement dit, le système ne ment pas, mais il
ne trouve pas l'information et ne répond pas vraiment à la question posée. La
catégorie `numeric` est **en échec sur les quatre métriques**, conformément à
l'attente inscrite dans le fichier de seuils.

**Le diagnostic de l'audit est confirmé chiffres à l'appui.** Sur la catégorie
`numeric`, le `context_recall` vaut **exactement 0.000** : sur les 6 questions
chiffrées, la recherche vectorielle n'a **jamais** ramené la ligne nécessaire
pour répondre. C'est la démonstration quantitative de la cause racine
identifiée en §2.3 — un tableau de 569 lignes découpé en chunks de texte ne
permet ni classement, ni agrégation. Le `answer_relevancy` s'effondre en
conséquence (0.158) : faute de contexte exploitable, les réponses ne traitent
pas réellement la question posée.

À l'inverse, les catégories textuelles se comportent bien : `complex` atteint
un `context_recall` de 1.000 et un `context_precision` de 0.957 — le RAG
documentaire fait correctement son travail sur le corpus pour lequel il a été
conçu. La robustesse au bruit est bonne (`noisy` : faithfulness 0.917), ce qui
valide le prétraitement malgré un corpus OCRisé.

**Deux lectures demandent de la prudence** (voir §6) :

- `out_of_scope` obtient un `answer_relevancy` de **0.000**. Ce n'est **pas**
  un échec : RAGAS classe les refus comme *noncommittal* et leur attribue 0
  par construction. Or refuser est ici le comportement **attendu** — ce que
  confirme le `faithfulness` de 1.000 sur la même catégorie. Cette métrique
  doit donc être lue conjointement avec le drapeau `grounded`.
- Le `context_precision` de `simple` (0.267) est bas alors que les réponses
  sont correctes : les questions simples trouvent leur réponse dans 1 ou 2
  chunks, les 3 autres remontés étant hors sujet et pénalisant la précision.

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

### 5.1 Un artefact de mesure corrigé avant toute conclusion

La **première** exécution v2 semblait montrer que le Tool SQL détruisait la
fidélité : `faithfulness` global (hors `out_of_scope`) 0.802 → 0.546, et
**0.033** sur `numeric`. Conclure à une régression aurait été un contresens
complet.

Vérification faite, les réponses étaient **factuellement exactes** (Shai
Gilgeous-Alexander 2485 points, Drew Eubanks 50,0 % — conformes aux ground
truths). Le défaut venait du harness : `RAGChainResult.contexts` ne
contenait que les chunks du vector store, si bien qu'une réponse calculée par
la base SQL était jugée contre des preuves qu'elle n'avait jamais utilisées.
La corrélation était sans ambiguïté :

| Réponses | faithfulness | Tool SQL appelé |
|---|---|---|
| les 8 questions `numeric`/`mixed` routées vers le tool | 0.00 – 0.20 | ✅ |
| `mixed-04`, seule réponse issue des documents | 0.77 | ❌ |

Les sorties d'outil étant des preuves **réellement utilisées** par l'agent,
elles ont été intégrées aux contextes soumis au juge
(`fix/tool-outputs-in-contexts`), et l'évaluation v2 a été relancée. Les
résultats non corrigés sont conservés dans `evaluation/archive/` comme pièce
justificative. Cet épisode illustre un point de méthode : **évaluer un agent
à outils impose d'inclure les retours d'outils dans les contextes**, sans quoi
la métrique de fidélité mesure la mauvaise chose.

### 5.2 Résultats comparés (v2 corrigée)

![Scores RAGAS moyens v1 vs v2](../evaluation/figures/global_comparison.png)

Moyennes globales **hors `out_of_scope`** (refus légitimes, cf. §3.5 et §6.3) ;
la catégorie reste détaillée dans le tableau par catégorie plus bas.

| Métrique | Seuil attendu | v1 (RAG seul) | v2 (RAG + SQL) | Δ |
|---|---|---|---|---|
| faithfulness | 0.80 | 0.802 ✅ | **0.881** ✅ | +0.079 |
| answer_relevancy | 0.60 | 0.459 ❌ | **0.726** ✅ | **+0.267** |
| context_precision | 0.40 | 0.478 ✅ | 0.473 ✅ | −0.005 |
| context_recall | 0.60 | 0.451 ❌ | **0.646** ✅ | **+0.194** |

**Le système v2 satisfait les quatre seuils attendus, là où v1 en manquait
deux.** C'est le résultat le plus synthétique de la mission : l'enrichissement
SQL fait basculer l'assistant du côté conforme.

![Scores par catégorie v1 vs v2](../evaluation/figures/category_comparison.png)

Détail par catégorie (Δ = v2 − v1) :

| Catégorie | faithfulness | answer_relevancy | context_precision | context_recall |
|---|---|---|---|---|
| `numeric` | **+0.336** | **+0.604** | +0.045 | **+0.667** |
| `mixed` | −0.053 | **+0.469** | +0.065 | **+0.250** |
| `noisy` | −0.112 | +0.203 | 0.000 | 0.000 |
| `complex` | +0.055 | +0.010 | −0.134 | 0.000 |
| `simple` | +0.052 | +0.008 | 0.000 | −0.067 |
| `out_of_scope` | −0.225 | +0.202 | −0.263 | 0.000 |

**L'objectif de la mission est atteint sur sa cible.** Sur `numeric`, le
`faithfulness` passe de 0.664 à **1.000** (parfait : chaque affirmation
chiffrée est soutenue par les lignes SQL retournées) et le `context_recall` de
**0.000 à 0.667** — l'information nécessaire est enfin disponible. Le
`answer_relevancy` y gagne +0.604. En termes de seuils, la catégorie `numeric`
passe de **4 métriques en échec** à **3 métriques sur 4 conformes** (seule la
précision du contexte reste sous le seuil), exactement le basculement inscrit
comme attendu dans `evaluation/thresholds.json`. Les questions `mixed`, qui exigent de
combiner commentaires et chiffres, progressent également fortement
(+0.469 en pertinence, +0.250 en rappel).

Les catégories purement textuelles restent **stables** (`simple`, `complex` :
variations ≤ 0.06 en fidélité et pertinence) : l'ajout du tool n'a pas dégradé
le comportement documentaire existant, ce qui était le principal risque de
régression.

**Trois points de vigilance**, à ne pas masquer :

1. `out_of_scope` (catégorie exclue de la moyenne globale, mais analysée ici) :
   `context_precision` −0.263 et `faithfulness` −0.225. En cause, le
   comportement observé sur `oos-01` (« 5 derniers matchs ») : l'agent appelle le
   tool, celui-ci renvoie des lignes de saison qui ne répondent pas à la
   granularité demandée, et ce contexte non pertinent pénalise la précision.
   Le comportement reste correct sur le fond (l'agent signale l'absence de
   données), mais il interroge inutilement la base. C'est précisément parce que
   cette catégorie mêle refus légitimes et scores trompeurs qu'elle est sortie
   de la moyenne globale.
2. `noisy` : `faithfulness` −0.112. Sur des questions mal orthographiées, le
   routage vers SQL est plus hasardeux et le modèle s'appuie davantage sur des
   preuves partielles.
3. `context_precision` global quasi stable (−0.005 hors `out_of_scope`) :
   l'ajout d'un contexte supplémentaire (la sortie du tool), même parfois
   inutile, ne dégrade pas la précision une fois les refus exclus. Le rappel,
   lui, progresse nettement (+0.194).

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
3. **Biais du juge LLM — confirmé par les mesures** : même famille de modèles
   pour générer (small) et juger (large) → risque de complaisance
   intra-famille. Surtout, `answer_relevancy` attribue **0.000** aux refus
   légitimes de la catégorie `out_of_scope` (RAGAS les classe *noncommittal*),
   alors que refuser est le comportement attendu — le `faithfulness` de 1.000
   sur cette même catégorie en v1 le confirme. Une métrique ne peut donc pas
   être lue seule : elle doit l'être avec le drapeau `grounded` et les autres
   métriques. **Conséquence méthodologique adoptée dans ce rapport** : la
   catégorie `out_of_scope` est exclue des moyennes globales (§3.5, §5.2), pour
   ne pas pénaliser le système sur un comportement correct ; elle reste évaluée
   séparément, sur `faithfulness` et `grounded`.
4. **Le harness fait partie du système évalué** : la première v2 a mesuré une
   fausse régression parce que les sorties du Tool SQL n'étaient pas dans les
   contextes soumis au juge (§5.1). Évaluer un agent à outils exige d'inclure
   les retours d'outils dans les preuves ; sinon `faithfulness` et
   `context_recall` mesurent autre chose que ce qu'on croit. Un bug amont
   (`langchain-mistralai` 0.2.12, sommation des compteurs de tokens) avait par
   ailleurs rendu `answer_relevancy` entièrement NaN au premier run — une
   métrique manquante est plus visible qu'une métrique fausse, mais les deux
   imposent de contrôler ses résultats avant de les interpréter.
5. **Corpus bruité** : OCR de threads Reddit (fautes, mise en page perdue,
   langues mêlées, fragments d'interface) — plafond naturel de
   `context_precision`, visible sur les scores ≈ 0.27 de la catégorie `simple`.
   C'est la raison pour laquelle le seuil attendu de cette métrique est fixé au
   niveau le plus indulgent (0.40, cf. `evaluation/thresholds.json`) : le bruit
   documentaire est une caractéristique des sources livrées, pas un défaut
   corrigeable par le système.
6. **Contraintes du tier gratuit** : ~1 req/s et nombreux HTTP 429 ⇒ en
   pratique **2 h 05 pour la v1** et **1 h 26 pour la v2** (112 itérations de
   scoring chacune, ~50-67 s/itération), en séquentiel obligatoire
   (`max_workers=1`). Le cache de réponses et l'option `--metrics` rendent les
   runs reprenables et permettent de recalculer une seule métrique sans
   repayer les trois autres.
7. **Échantillon réduit** : 28 questions ; les moyennes par catégorie (4-6
   questions) sont indicatives, pas statistiquement robustes. Un écart de
   ±0.05 entre v1 et v2 sur une catégorie ne doit pas être sur-interprété —
   seuls les écarts massifs (`numeric` : +0.667 en rappel) sont concluants.

## 7. Conclusion et perspectives

Le prototype a été audité, migré, sécurisé (Pydantic/Pydantic AI), rendu
observable (Logfire) et enrichi d'un accès SQL exact aux statistiques.

L'évaluation chiffrée valide la démarche là où elle était attendue : sur les
questions chiffrées, le `context_recall` passe de **0.000 à 0.667** et le
`faithfulness` de 0.664 à **1.000**, sans dégrader les catégories textuelles
(variations ≤ 0.06). Globalement (hors `out_of_scope`), la pertinence des
réponses progresse de **+0.267** et le rappel de **+0.194**, amenant le système
à satisfaire les quatre seuils attendus. Le point qui reste hors de portée n'est
pas un défaut du système mais des données : sans statistiques match par match,
la question emblématique de la mission (« sur les 5 derniers matchs ») demeure
sans réponse — l'assistant est conçu pour le déclarer plutôt que d'inventer.

Le dispositif d'évaluation (jeu de test versionné, métriques RAGAS, comparatif
outillé, artefacts archivés) rend toute évolution future **mesurable**, et la
mésaventure du §5.1 rappelle qu'il doit lui-même être audité.

Pistes : ingérer des données match par match (débloquerait les questions de
granularité temporelle) ; empêcher l'appel SQL quand la granularité demandée
n'existe pas, pour récupérer la précision perdue sur `out_of_scope` ;
re-ranking du retrieval pour remonter la `context_precision` des questions
`simple` ; few-shot dynamiques sélectionnés par similarité ; juge d'une autre
famille de modèles en contrôle croisé du biais intra-famille ; CI d'évaluation
rejouant le jeu de test à chaque évolution.
