# Comparatif RAGAS v1 (RAG seul) vs v2 (RAG + Tool SQL)

## Scores moyens globaux

|                |   faithfulness |   answer_relevancy |   context_precision |   context_recall |
|:---------------|---------------:|-------------------:|--------------------:|-----------------:|
| v1 (RAG seul)  |          0.83  |              0.394 |               0.464 |            0.458 |
| v2 (RAG + SQL) |          0.865 |              0.651 |               0.421 |            0.625 |

Delta v2 - v1 : Faithfulness +0.035, Answer relevancy +0.257, Context precision -0.043, Context recall +0.167

## Comparaison aux seuils de performance attendus

Seuils definis et justifies dans `evaluation/thresholds.json`.

|                   |   seuil attendu |   v1 (RAG seul) | v1 seuil atteint   |   v2 (RAG + SQL) | v2 seuil atteint   |
|:------------------|----------------:|----------------:|:-------------------|-----------------:|:-------------------|
| Faithfulness      |             0.8 |           0.83  | PASS               |            0.865 | PASS               |
| Answer relevancy  |             0.6 |           0.394 | FAIL               |            0.651 | PASS               |
| Context precision |             0.4 |           0.464 | PASS               |            0.421 | PASS               |
| Context recall    |             0.6 |           0.458 | FAIL               |            0.625 | PASS               |

## Scores moyens par catégorie

|                                    |   faithfulness |   answer_relevancy |   context_precision |   context_recall |
|:-----------------------------------|---------------:|-------------------:|--------------------:|-----------------:|
| ('v1 (RAG seul)', 'complex')       |          0.741 |              0.949 |               0.957 |            1     |
| ('v1 (RAG seul)', 'mixed')         |          0.909 |              0.228 |               0.25  |            0.375 |
| ('v1 (RAG seul)', 'noisy')         |          0.917 |              0.416 |               0.729 |            0.75  |
| ('v1 (RAG seul)', 'numeric')       |          0.664 |              0.158 |               0.242 |            0     |
| ('v1 (RAG seul)', 'out_of_scope')  |          1     |              0     |               0.375 |            0.5   |
| ('v1 (RAG seul)', 'simple')        |          0.851 |              0.551 |               0.267 |            0.267 |
| ('v2 (RAG + SQL)', 'complex')      |          0.796 |              0.959 |               0.823 |            1     |
| ('v2 (RAG + SQL)', 'mixed')        |          0.856 |              0.697 |               0.315 |            0.625 |
| ('v2 (RAG + SQL)', 'noisy')        |          0.805 |              0.619 |               0.729 |            0.75  |
| ('v2 (RAG + SQL)', 'numeric')      |          1     |              0.762 |               0.287 |            0.667 |
| ('v2 (RAG + SQL)', 'out_of_scope') |          0.775 |              0.202 |               0.112 |            0.5   |
| ('v2 (RAG + SQL)', 'simple')       |          0.903 |              0.559 |               0.267 |            0.2   |
