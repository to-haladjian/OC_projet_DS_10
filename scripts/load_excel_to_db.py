# scripts/load_excel_to_db.py
"""Ingestion pipeline: Excel workbook -> validated rows -> SQLite database.

Steps:
1. Read 'inputs/regular NBA.xlsx' (players sheet + team referential).
2. Clean known data-quality issues (the '3PM' header was silently converted
   to the time 15:00:00 by Excel; fully empty columns).
3. Validate every row with the PlayerRow Pydantic schema: rows breaking hard
   rules are rejected; soft anomalies are kept but reported.
4. Insert teams, players and stats with SQLAlchemy (database recreated at
   each run, the source of truth stays the Excel file).
5. Register the match-commentary documents in the reports table (their full
   text stays in the FAISS vector store).

Usage:
    python scripts/load_excel_to_db.py [--excel PATH] [--season 2024-25]
"""
import argparse
import datetime
import logging
import pickle
import sys
from pathlib import Path

import logfire
import pandas as pd
from pydantic import ValidationError
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session

# Allow running as `python scripts/load_excel_to_db.py`: add the project root to
# sys.path so the `utils` package resolves regardless of the working directory.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.config import DATABASE_DIR, DATABASE_URL, DOCUMENT_CHUNKS_FILE
from utils.db_models import Base, Match, Player, PlayerStat, Report, Team
from utils.models import PlayerRow
from utils.observability import setup_observability

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

DEFAULT_EXCEL = Path("inputs/regular NBA.xlsx")
PLAYERS_SHEET = "Données NBA"
TEAMS_SHEET = "Equipe"

# Excel header -> PlayerRow field. The 3PM column header was mangled into a
# time object by Excel ('3PM' parsed as 3 p.m.); it is renamed on load.
COLUMN_MAP = {
    "Player": "name", "Team": "team", "Age": "age", "GP": "gp", "W": "w", "L": "l",
    "Min": "min_pg", "PTS": "pts", "FGM": "fgm", "FGA": "fga", "FG%": "fg_pct",
    "3PM": "fg3m", "3PA": "fg3a", "3P%": "fg3_pct", "FTM": "ftm", "FTA": "fta",
    "FT%": "ft_pct", "OREB": "oreb", "DREB": "dreb", "REB": "reb", "AST": "ast",
    "TOV": "tov", "STL": "stl", "BLK": "blk", "PF": "pf", "DD2": "dd2", "TD3": "td3",
    "+/-": "plus_minus", "OFFRTG": "offrtg", "DEFRTG": "defrtg", "NETRTG": "netrtg",
    "EFG%": "efg_pct", "TS%": "ts_pct", "USG%": "usg_pct", "PACE": "pace", "PIE": "pie",
}


def read_players_sheet(excel_path: Path) -> pd.DataFrame:
    """Read and clean the players sheet."""
    df = pd.ExcelFile(excel_path).parse(PLAYERS_SHEET, header=1)
    df = df.dropna(axis=1, how="all")
    # Repair the mangled '3PM' header (parsed by Excel as the time 15:00)
    df = df.rename(columns={c: "3PM" for c in df.columns if isinstance(c, datetime.time)})
    missing = [c for c in COLUMN_MAP if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected columns in '{PLAYERS_SHEET}': {missing}")
    df = df[list(COLUMN_MAP)].rename(columns=COLUMN_MAP)
    return df


def validate_rows(df: pd.DataFrame) -> tuple[list[PlayerRow], list[dict], list[str]]:
    """Validate every row; return (valid rows, rejected rows, soft warnings)."""
    valid: list[PlayerRow] = []
    rejected: list[dict] = []
    warnings: list[str] = []
    for _, raw in df.iterrows():
        record = raw.to_dict()
        try:
            row = PlayerRow.model_validate(record)
        except ValidationError as e:
            first = e.errors()[0]
            rejected.append({"player": record.get("name"), "errors": e.error_count(),
                            "first_error": f"{first['loc']}: {first['msg']}"})
            continue
        for w in row.consistency_warnings():
            warnings.append(f"{row.name}: {w}")
        valid.append(row)
    return valid, rejected, warnings


def load_database(rows: list[PlayerRow], teams: dict[str, str], season: str) -> None:
    """Recreate the SQLite database and insert teams, players, stats, reports."""
    Path(DATABASE_DIR).mkdir(exist_ok=True)
    engine = create_engine(DATABASE_URL)
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)

    with Session(engine) as session:
        session.add_all([Team(code=code, name=name) for code, name in teams.items()])

        for row in rows:
            player = Player(name=row.name, age=row.age, team_code=row.team)
            stat = PlayerStat(season=season, **row.model_dump(exclude={"name", "team", "age"}))
            player.stats.append(stat)
            session.add(player)

        # Reports referential: one row per commentary document known to the
        # vector store; full text stays in FAISS (SQL = structured facts).
        chunks_file = Path(DOCUMENT_CHUNKS_FILE)
        if chunks_file.exists():
            with open(chunks_file, "rb") as f:
                chunks = pickle.load(f)
            pdf_chunks: dict[str, list] = {}
            for c in chunks:
                fname = c["metadata"].get("filename", "")
                if fname.lower().endswith(".pdf"):
                    pdf_chunks.setdefault(fname, []).append(c)
            for fname, doc_chunks in sorted(pdf_chunks.items()):
                doc_chunks.sort(key=lambda c: c["metadata"].get("chunk_id_in_doc", 0))
                excerpt = doc_chunks[0]["text"][:500]
                session.add(Report(source_file=fname, title=excerpt[:120],
                                   excerpt=excerpt, n_chunks=len(doc_chunks)))
        else:
            logger.warning("No vector store chunks found: reports table left empty.")

        session.commit()

        n_players = session.scalar(select(func.count(Player.id)))
        n_stats = session.scalar(select(func.count(PlayerStat.id)))
        n_teams = session.scalar(select(func.count(Team.code)))
        n_reports = session.scalar(select(func.count(Report.id)))
        n_matches = session.scalar(select(func.count(Match.id)))
    logger.info(f"Database ready: {n_teams} teams, {n_players} players, {n_stats} stats, "
                f"{n_reports} reports, {n_matches} matches ({DATABASE_URL})")


def main() -> int:
    parser = argparse.ArgumentParser(description="Load the Excel stats into the SQLite database")
    parser.add_argument("--excel", type=Path, default=DEFAULT_EXCEL)
    parser.add_argument("--season", default="2024-25")
    args = parser.parse_args()

    if not args.excel.exists():
        logger.error(f"Excel file not found: {args.excel}")
        return 1

    setup_observability()
    with logfire.span("ingest.excel_to_db", excel=str(args.excel), season=args.season) as span:
        df = read_players_sheet(args.excel)
        logger.info(f"{len(df)} rows read from '{PLAYERS_SHEET}'")

        teams_df = pd.ExcelFile(args.excel).parse(TEAMS_SHEET)
        teams = dict(zip(teams_df.iloc[:, 0], teams_df.iloc[:, 1]))
        logger.info(f"{len(teams)} teams read from '{TEAMS_SHEET}'")

        rows, rejected, warnings = validate_rows(df)
        span.set_attribute("rows_valid", len(rows))
        span.set_attribute("rows_rejected", len(rejected))
        span.set_attribute("soft_warnings", len(warnings))

        logger.info(f"Validation: {len(rows)} valid rows, {len(rejected)} rejected, "
                    f"{len(warnings)} soft anomalies")
        for r in rejected:
            logger.warning(f"REJECTED {r['player']}: {r['first_error']}")
        if warnings:
            logger.warning(f"Soft anomalies (kept): e.g. {warnings[0]} "
                           f"(+{len(warnings) - 1} more)")

        load_database(rows, teams, season=args.season)
    return 0


if __name__ == "__main__":
    sys.exit(main())
