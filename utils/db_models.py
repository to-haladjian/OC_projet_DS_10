# utils/db_models.py
"""SQLAlchemy relational schema for the SportSee structured data.

Tables required by the mission: players, matches, stats, reports.
A teams table is added because the Excel workbook ships a team referential
(sheet 'Equipe'). Design notes:

- stats holds one row per (player, season): the Excel file only provides
  regular-season aggregates, not per-game lines.
- matches is ready to receive per-match data but stays empty for now: no
  match-level dataset was delivered (a key limitation documented in the
  evaluation report — questions like "over the last 5 games" cannot be
  answered from the current data).
- reports stores the metadata of the match-commentary documents; their full
  text remains in the FAISS vector store (SQL for structured facts, vectors
  for free text).
"""
from datetime import date
from typing import List, Optional

from sqlalchemy import Date, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class Team(Base):
    __tablename__ = "teams"

    code: Mapped[str] = mapped_column(String(3), primary_key=True)  # e.g. 'OKC'
    name: Mapped[str] = mapped_column(String(50), unique=True)      # e.g. 'Oklahoma City Thunder'

    players: Mapped[List["Player"]] = relationship(back_populates="team")


class Player(Base):
    __tablename__ = "players"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(80), unique=True, index=True)
    age: Mapped[int] = mapped_column(Integer)
    team_code: Mapped[str] = mapped_column(ForeignKey("teams.code"), index=True)

    team: Mapped[Team] = relationship(back_populates="players")
    stats: Mapped[List["PlayerStat"]] = relationship(back_populates="player")


class PlayerStat(Base):
    __tablename__ = "stats"
    __table_args__ = (UniqueConstraint("player_id", "season", name="uq_stats_player_season"),)

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    player_id: Mapped[int] = mapped_column(ForeignKey("players.id"), index=True)
    season: Mapped[str] = mapped_column(String(20), default="2024-25")

    gp: Mapped[int] = mapped_column(Integer)      # games played
    w: Mapped[int] = mapped_column(Integer)       # team wins in those games
    l: Mapped[int] = mapped_column(Integer)       # team losses
    min_pg: Mapped[float] = mapped_column(Float)  # minutes per game

    pts: Mapped[int] = mapped_column(Integer)
    fgm: Mapped[int] = mapped_column(Integer)
    fga: Mapped[int] = mapped_column(Integer)
    fg_pct: Mapped[float] = mapped_column(Float)
    fg3m: Mapped[int] = mapped_column(Integer)
    fg3a: Mapped[int] = mapped_column(Integer)
    fg3_pct: Mapped[float] = mapped_column(Float)
    ftm: Mapped[int] = mapped_column(Integer)
    fta: Mapped[int] = mapped_column(Integer)
    ft_pct: Mapped[float] = mapped_column(Float)

    oreb: Mapped[int] = mapped_column(Integer)
    dreb: Mapped[int] = mapped_column(Integer)
    reb: Mapped[int] = mapped_column(Integer)
    ast: Mapped[int] = mapped_column(Integer)
    tov: Mapped[int] = mapped_column(Integer)
    stl: Mapped[int] = mapped_column(Integer)
    blk: Mapped[int] = mapped_column(Integer)
    pf: Mapped[int] = mapped_column(Integer)
    dd2: Mapped[int] = mapped_column(Integer)     # double-doubles
    td3: Mapped[int] = mapped_column(Integer)     # triple-doubles
    plus_minus: Mapped[float] = mapped_column(Float)

    offrtg: Mapped[float] = mapped_column(Float)
    defrtg: Mapped[float] = mapped_column(Float)
    netrtg: Mapped[float] = mapped_column(Float)
    efg_pct: Mapped[float] = mapped_column(Float)
    ts_pct: Mapped[float] = mapped_column(Float)
    usg_pct: Mapped[float] = mapped_column(Float)
    pace: Mapped[float] = mapped_column(Float)
    pie: Mapped[float] = mapped_column(Float)

    player: Mapped[Player] = relationship(back_populates="stats")


class Match(Base):
    __tablename__ = "matches"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    season: Mapped[str] = mapped_column(String(20), default="2024-25")
    played_on: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    home_team_code: Mapped[Optional[str]] = mapped_column(ForeignKey("teams.code"), nullable=True)
    away_team_code: Mapped[Optional[str]] = mapped_column(ForeignKey("teams.code"), nullable=True)
    label: Mapped[str] = mapped_column(String(120), default="")

    reports: Mapped[List["Report"]] = relationship(back_populates="match")


class Report(Base):
    __tablename__ = "reports"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    source_file: Mapped[str] = mapped_column(String(120), unique=True)
    title: Mapped[str] = mapped_column(String(300), default="")
    excerpt: Mapped[str] = mapped_column(Text, default="")
    n_chunks: Mapped[int] = mapped_column(Integer, default=0)  # indexed chunks in the vector store
    match_id: Mapped[Optional[int]] = mapped_column(ForeignKey("matches.id"), nullable=True)

    match: Mapped[Optional[Match]] = relationship(back_populates="reports")
