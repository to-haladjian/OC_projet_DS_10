# utils/sql_tool.py
"""LangChain SQL tool: natural-language question -> SQL -> result rows.

Pipeline: the question is turned into a single SELECT statement by a Mistral
model prompted with the database schema and few-shot examples, the statement
passes safety guardrails (SELECT-only, single statement, forced LIMIT), is
executed on the SQLite database, and the rows are returned as text. On SQL
error, the error is fed back to the model for one self-correction attempt.

The RAG agent (utils/rag_chain.py) exposes query_stats_database() as a tool:
the LLM calls it whenever a question needs season statistics.
"""
import logging
import re
import time
from functools import lru_cache

import logfire
from langchain_community.utilities import SQLDatabase
from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import ChatMistralAI

from utils.config import DATABASE_URL, MODEL_NAME

logger = logging.getLogger(__name__)

# Free "Experiment" tier allows ~1 request/second
API_CALL_INTERVAL_S = 1.1
MAX_SQL_ATTEMPTS = 2
FORBIDDEN_SQL = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|pragma|vacuum)\b",
    re.IGNORECASE,
)

SCHEMA_DESCRIPTION = """Base SQLite des statistiques NBA saison régulière 2024-25.

Tables:
- teams(code TEXT PK, name TEXT) — référentiel des 30 équipes, ex. code='OKC'.
- players(id INTEGER PK, name TEXT, age INTEGER, team_code TEXT FK->teams.code)
- stats(id PK, player_id FK->players.id, season TEXT, gp, w, l, min_pg, pts,
  fgm, fga, fg_pct, fg3m, fg3a, fg3_pct, ftm, fta, ft_pct, oreb, dreb, reb,
  ast, tov, stl, blk, pf, dd2, td3, plus_minus, offrtg, defrtg, netrtg,
  efg_pct, ts_pct, usg_pct, pace, pie)
  Une ligne par joueur et par saison. Les valeurs sont des TOTAUX saison
  (pts, reb, ast...) sauf min_pg (minutes par match), les pourcentages
  (fg_pct, fg3_pct, ft_pct, efg_pct, ts_pct, usg_pct sur 100) et les ratings.
  gp = matchs joués, w/l = victoires/défaites de l'équipe sur ces matchs.
- reports(id PK, source_file, title, excerpt, n_chunks, match_id FK nullable)
  — référentiel des commentaires de matchs (texte complet dans le vector store).
- matches(id PK, season, played_on, home_team_code, away_team_code, label)
  — vide : aucune donnée match par match n'a été fournie.

Attention: il n'existe AUCUNE statistique match par match ni domicile/extérieur
par joueur ; seules les statistiques agrégées de saison sont disponibles."""

FEW_SHOT_EXAMPLES = [
    {
        "question": "Quel joueur a marqué le plus de points cette saison ?",
        "sql": "SELECT p.name, t.name AS team, s.pts FROM stats s "
               "JOIN players p ON p.id = s.player_id "
               "JOIN teams t ON t.code = p.team_code "
               "ORDER BY s.pts DESC LIMIT 5",
    },
    {
        "question": "Parmi les joueurs ayant joué au moins 40 matchs, qui a le meilleur pourcentage à 3 points ?",
        "sql": "SELECT p.name, s.fg3_pct, s.gp FROM stats s "
               "JOIN players p ON p.id = s.player_id "
               "WHERE s.gp >= 40 ORDER BY s.fg3_pct DESC LIMIT 5",
    },
    {
        "question": "Compare les statistiques de Shai Gilgeous-Alexander et d'Anthony Edwards.",
        "sql": "SELECT p.name, s.gp, s.w, s.l, s.pts, s.reb, s.ast, s.fg_pct, s.fg3_pct, s.ts_pct "
               "FROM stats s JOIN players p ON p.id = s.player_id "
               "WHERE p.name IN ('Shai Gilgeous-Alexander', 'Anthony Edwards') LIMIT 5",
    },
    {
        "question": "Quelle équipe a le meilleur total de points marqués par ses joueurs ?",
        "sql": "SELECT t.name, SUM(s.pts) AS total_pts FROM stats s "
               "JOIN players p ON p.id = s.player_id "
               "JOIN teams t ON t.code = p.team_code "
               "GROUP BY t.name ORDER BY total_pts DESC LIMIT 5",
    },
    {
        "question": "Quels joueurs de plus de 30 ans ont un usage supérieur à 25 % et un true shooting au-dessus de 60 % ?",
        "sql": "SELECT p.name, p.age, s.usg_pct, s.ts_pct FROM stats s "
               "JOIN players p ON p.id = s.player_id "
               "WHERE p.age > 30 AND s.usg_pct > 25 AND s.ts_pct > 60 "
               "ORDER BY s.ts_pct DESC LIMIT 10",
    },
]

SQL_GENERATION_TEMPLATE = """Tu es un expert SQLite. Génère UNE requête SELECT répondant à la question.

{schema}

Exemples:
{examples}

Règles:
- Une seule requête SELECT, sans point-virgule final, avec LIMIT.
- Les noms de joueurs peuvent différer légèrement (accents, initiales) :
  préfère LIKE '%...%' aux égalités strictes pour les noms.
- Réponds UNIQUEMENT avec la requête SQL, sans explication ni markdown.
{error_feedback}
Question: {question}
Requête SQL:"""


class SQLTool:
    """Text-to-SQL over the SportSee SQLite database, with guardrails."""

    def __init__(self, database_url: str = DATABASE_URL, model_name: str = MODEL_NAME):
        self.db = SQLDatabase.from_uri(database_url)
        self.llm = ChatMistralAI(model=model_name, temperature=0, max_retries=5)
        self.prompt = ChatPromptTemplate.from_template(SQL_GENERATION_TEMPLATE)

    @staticmethod
    def _sanitize(sql: str) -> str:
        """Enforce guardrails; raise ValueError when the statement is unsafe."""
        sql = re.sub(r"^```(?:sql)?|```$", "", sql.strip(), flags=re.MULTILINE).strip()
        sql = sql.rstrip(";").strip()
        if ";" in sql:
            raise ValueError("Multiple SQL statements are not allowed")
        if not sql.lower().startswith("select"):
            raise ValueError("Only SELECT statements are allowed")
        if FORBIDDEN_SQL.search(sql):
            raise ValueError("Statement contains a forbidden keyword")
        if not re.search(r"\blimit\s+\d+", sql, re.IGNORECASE):
            sql += " LIMIT 25"
        return sql

    def _generate_sql(self, question: str, error_feedback: str = "") -> str:
        examples = "\n".join(f"Q: {e['question']}\nSQL: {e['sql']}" for e in FEW_SHOT_EXAMPLES)
        messages = self.prompt.format_messages(
            schema=SCHEMA_DESCRIPTION,
            examples=examples,
            question=question,
            error_feedback=error_feedback,
        )
        time.sleep(API_CALL_INTERVAL_S)  # respect the free-tier rate limit
        response = self.llm.invoke(messages)
        return self._sanitize(response.content)

    def run(self, question: str) -> str:
        """Generate, execute and return SQL results for a business question."""
        error_feedback = ""
        last_error: Exception | None = None
        for attempt in range(1, MAX_SQL_ATTEMPTS + 1):
            with logfire.span("sql_tool.attempt", question=question, attempt=attempt) as span:
                try:
                    sql = self._generate_sql(question, error_feedback)
                    span.set_attribute("sql", sql)
                    rows = self.db.run(sql)
                    span.set_attribute("ok", True)
                    logger.info(f"SQL tool OK (attempt {attempt}): {sql}")
                    return f"Requête SQL exécutée:\n{sql}\n\nRésultats:\n{rows or '(aucune ligne)'}"
                except Exception as e:
                    last_error = e
                    span.set_attribute("ok", False)
                    span.set_attribute("error", str(e))
                    logger.warning(f"SQL tool attempt {attempt} failed: {e}")
                    # Feed the error back for one self-correction round
                    error_feedback = f"La tentative précédente a échoué avec l'erreur: {e}. Corrige la requête.\n"
        return f"Échec de la requête SQL après {MAX_SQL_ATTEMPTS} tentatives: {last_error}"


@lru_cache(maxsize=1)
def get_sql_tool() -> SQLTool:
    """Singleton accessor so the agent tool reuses one DB connection."""
    return SQLTool()


def query_stats_database(question: str) -> str:
    """Interroge la base SQL des statistiques NBA saison 2024-25 (569 joueurs, totaux
    saison, pourcentages, ratings par joueur et par équipe). À utiliser pour toute
    question chiffrée : classements, records, comparaisons de joueurs ou d'équipes,
    agrégations. La base ne contient PAS de données match par match."""
    return get_sql_tool().run(question)
