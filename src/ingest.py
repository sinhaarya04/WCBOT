"""
Data ingestion module for WC26Engine hackathon.

Loads and normalises every dataset into LangChain Document objects that are
ready to embed into a FAISS vector store.

Usage (from the notebook or any other module):

    from src.ingest import load_all_data, create_documents

    raw   = load_all_data()       # dict[str, DataFrame | list[dict]]
    docs  = create_documents()    # list[Document]
"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd
from langchain_core.documents import Document

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_SRC_DIR = Path(__file__).resolve().parent          # src/
_PROJECT_ROOT = _SRC_DIR.parent                     # SCOREPREDICTION/
_DATA_DIR = _PROJECT_ROOT / "data"                  # data/

_WC_MATCHES_CSV = _DATA_DIR / "matches_1930_2022.csv"
_WC_SUMMARY_CSV = _DATA_DIR / "world_cup.csv"
_EURO_SUMMARY_CSV = _DATA_DIR / "euro_summary.csv"
_EURO_DIR = _DATA_DIR / "euro"
_NATIONS_DIR = _DATA_DIR / "nations"

_TEAMS_JSON = _PROJECT_ROOT / "teams.json"
_MATCHES_JSON = _PROJECT_ROOT / "matches.json"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _safe(val: Any) -> str | None:
    """Return *None* for NaN / empty values, else a stripped string."""
    if val is None:
        return None
    if isinstance(val, float) and math.isnan(val):
        return None
    s = str(val).strip()
    return s if s else None


def _parse_goals_json(raw: Any) -> list[dict]:
    """Parse the ``goals`` column which may be a JSON string or Python repr."""
    if raw is None:
        return []
    if isinstance(raw, float) and math.isnan(raw):
        return []
    s = str(raw).strip()
    if not s or s.lower() == "nan":
        return []
    try:
        return json.loads(s)
    except (json.JSONDecodeError, TypeError):
        try:
            return ast.literal_eval(s)
        except Exception:
            return []


def _format_number(n: Any) -> str:
    """Format a number with commas, tolerating NaN."""
    if n is None:
        return "N/A"
    try:
        v = int(float(n))
        return f"{v:,}"
    except (ValueError, TypeError):
        return str(n)


# ---------------------------------------------------------------------------
# Raw loaders
# ---------------------------------------------------------------------------


def _load_wc_matches() -> pd.DataFrame:
    return pd.read_csv(_WC_MATCHES_CSV)


def _load_wc_summary() -> pd.DataFrame:
    return pd.read_csv(_WC_SUMMARY_CSV)


def _load_euro_summary() -> pd.DataFrame:
    return pd.read_csv(_EURO_SUMMARY_CSV)


def _load_euro_matches() -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for csv_path in sorted(_EURO_DIR.glob("*.csv")):
        df = pd.read_csv(csv_path)
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _load_nations_matches() -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for csv_path in sorted(_NATIONS_DIR.glob("*.csv")):
        df = pd.read_csv(csv_path)
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _load_teams() -> list[dict]:
    with open(_TEAMS_JSON, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _load_fixtures() -> list[dict]:
    with open(_MATCHES_JSON, "r", encoding="utf-8") as fh:
        return json.load(fh)


def load_all_data() -> dict[str, pd.DataFrame | list[dict]]:
    """Load every dataset and return them keyed by name.

    Returns
    -------
    dict with keys:
        wc_matches      – DataFrame of 1930-2022 World Cup matches
        wc_summary       – DataFrame of tournament-level World Cup summaries
        euro_summary     – DataFrame of Euro tournament summaries
        euro_matches     – DataFrame of Euro 2016/2020/2024 match data
        nations_matches  – DataFrame of Nations League 2023/2025 match data
        wc2026_teams     – list[dict] of 48 WC 2026 teams
        wc2026_fixtures  – list[dict] of 104 WC 2026 fixtures
    """
    return {
        "wc_matches": _load_wc_matches(),
        "wc_summary": _load_wc_summary(),
        "euro_summary": _load_euro_summary(),
        "euro_matches": _load_euro_matches(),
        "nations_matches": _load_nations_matches(),
        "wc2026_teams": _load_teams(),
        "wc2026_fixtures": _load_fixtures(),
    }


# ---------------------------------------------------------------------------
# Document builders
# ---------------------------------------------------------------------------


def _docs_wc_matches(df: pd.DataFrame) -> list[Document]:
    """One Document per World Cup match (1930-2022)."""
    docs: list[Document] = []
    for _, row in df.iterrows():
        year = int(row["Year"])
        home = str(row["home_team"])
        away = str(row["away_team"])
        h_score = int(row["home_score"])
        a_score = int(row["away_score"])
        rnd = _safe(row.get("Round", ""))
        venue = _safe(row.get("Venue", ""))
        host = _safe(row.get("Host", ""))
        date = _safe(row.get("Date", ""))
        notes = _safe(row.get("Notes"))
        h_xg = _safe(row.get("home_xg"))
        a_xg = _safe(row.get("away_xg"))
        h_pen = _safe(row.get("home_penalty"))
        a_pen = _safe(row.get("away_penalty"))
        h_goals = _safe(row.get("home_goal"))
        a_goals = _safe(row.get("away_goal"))

        # Base line: "2022 World Cup Final: Argentina 3-3 France."
        scoreline = f"{home} {h_score}-{a_score} {away}"
        parts = [f"{year} World Cup, {rnd}: {scoreline}."]

        # Penalty shootout annotation
        if notes and "penalty" in notes.lower() and h_pen and a_pen:
            try:
                h_pen_i = int(float(h_pen))
                a_pen_i = int(float(a_pen))
                parts[0] = (
                    f"{year} World Cup, {rnd}: {scoreline} "
                    f"({notes}, {h_pen_i}-{a_pen_i})."
                )
            except (ValueError, TypeError):
                parts[0] = f"{year} World Cup, {rnd}: {scoreline} ({notes})."
        elif notes:
            parts[0] = f"{year} World Cup, {rnd}: {scoreline} ({notes})."

        # Venue & date
        if venue:
            parts.append(f"Venue: {venue}.")
        if date:
            parts.append(f"Date: {date}.")

        # xG (available for 2018/2022)
        if h_xg and a_xg:
            parts.append(f"xG: {home} {h_xg} - {away} {a_xg}.")

        # Goal scorers
        scorer_parts: list[str] = []
        if h_goals:
            scorer_parts.append(f"{home}: {h_goals}")
        if a_goals:
            scorer_parts.append(f"{away}: {a_goals}")
        if scorer_parts:
            parts.append(f"Scorers: {'; '.join(scorer_parts)}.")

        # Host
        if host:
            parts.append(f"Host: {host}.")

        content = " ".join(parts)
        metadata = {
            "source": "wc_match",
            "year": year,
            "teams": [home, away],
            "round": rnd or "",
            "date": date or "",
        }
        docs.append(Document(page_content=content, metadata=metadata))
    return docs


def _docs_wc_summary(df: pd.DataFrame) -> list[Document]:
    """One Document per World Cup tournament summary."""
    docs: list[Document] = []
    for _, row in df.iterrows():
        year = int(row["Year"])
        host = str(row["Host"])
        teams = int(row["Teams"])
        champion = str(row["Champion"])
        runner_up = str(row["Runner-Up"])
        scorer = str(row["TopScorrer"])
        attendance = _format_number(row.get("Attendance"))
        matches = _safe(row.get("Matches"))

        content = (
            f"The {year} FIFA World Cup was hosted by {host} with {teams} teams. "
            f"Champion: {champion}. Runner-Up: {runner_up}. "
            f"Top Scorer: {scorer}. "
            f"Total attendance: {attendance}"
        )
        if matches:
            content += f" across {matches} matches."
        else:
            content += "."

        metadata = {
            "source": "wc_summary",
            "year": year,
            "teams": [champion, runner_up],
            "round": "tournament",
        }
        docs.append(Document(page_content=content, metadata=metadata))
    return docs


def _docs_euro_summary(df: pd.DataFrame) -> list[Document]:
    """One Document per Euro tournament summary."""
    docs: list[Document] = []
    for _, row in df.iterrows():
        year = int(row["year"])
        winner = str(row["winner"])
        final = _safe(row.get("final", ""))
        result = _safe(row.get("result", ""))
        matches = _safe(row.get("matches"))
        goals = _safe(row.get("goals"))
        attendance = _format_number(row.get("attendance"))
        goals_avg = _safe(row.get("goals_avg"))

        parts = [f"The {year} UEFA European Championship was won by {winner}."]
        if final and result:
            parts.append(f"Final: {final}, Result: {result}.")
        if matches:
            parts.append(f"Matches played: {matches}.")
        if goals:
            parts.append(f"Total goals: {goals}.")
        if goals_avg:
            parts.append(f"Goals per match: {goals_avg}.")
        parts.append(f"Total attendance: {attendance}.")

        content = " ".join(parts)
        metadata = {
            "source": "euro_summary",
            "year": year,
            "teams": [winner],
            "round": "tournament",
        }
        docs.append(Document(page_content=content, metadata=metadata))
    return docs


def _build_euro_nations_doc(
    row: pd.Series,
    competition: str,
    source_tag: str,
) -> Document:
    """Shared builder for Euro and Nations League match rows (same schema)."""
    year = int(row["year"])
    home = str(row["home_team"])
    away = str(row["away_team"])
    # Some rows may have NaN scores (e.g. cancelled/upcoming matches)
    raw_h = row["home_score"]
    raw_a = row["away_score"]
    if (isinstance(raw_h, float) and math.isnan(raw_h)) or (
        isinstance(raw_a, float) and math.isnan(raw_a)
    ):
        # Skip rows with missing scores — no useful document to create
        h_score = 0
        a_score = 0
        score_available = False
    else:
        h_score = int(raw_h)
        a_score = int(raw_a)
        score_available = True
    winner = _safe(row.get("winner"))
    rnd = _safe(row.get("round")) or _safe(row.get("round_mode")) or ""
    group = _safe(row.get("group_name")) or ""
    date = _safe(row.get("date")) or ""
    city = _safe(row.get("stadium_city")) or ""
    stadium = _safe(row.get("stadium_name")) or ""
    h_pen = _safe(row.get("home_penalty"))
    a_pen = _safe(row.get("away_penalty"))
    winner_reason = _safe(row.get("winner_reason")) or ""

    # Scoreline
    if score_available:
        scoreline = f"{home} {h_score}-{a_score} {away}"
    else:
        scoreline = f"{home} vs {away}"
    stage = f"{group}, {rnd}".strip(", ") if group else rnd

    parts = [f"{year} {competition}, {stage}: {scoreline}."]

    # Penalty shootout
    if h_pen and a_pen:
        try:
            parts[0] = (
                f"{year} {competition}, {stage}: {scoreline} "
                f"(penalties {int(float(h_pen))}-{int(float(a_pen))})."
            )
        except (ValueError, TypeError):
            pass
    elif "PENALTY" in winner_reason.upper():
        parts[0] = f"{year} {competition}, {stage}: {scoreline} (decided on penalties)."

    # Venue
    if stadium and city:
        parts.append(f"Venue: {stadium}, {city}.")
    elif city:
        parts.append(f"City: {city}.")

    if date:
        parts.append(f"Date: {date}.")

    # Goal scorers from JSON 'goals' column
    goals_data = _parse_goals_json(row.get("goals"))
    if goals_data:
        scorer_strs: list[str] = []
        for g in goals_data:
            name = g.get("international_name") or g.get("club_shirt_name") or "?"
            minute = g.get("time", {}).get("minute", "")
            gtype = g.get("goal_type", "")
            label = name
            if minute:
                label += f" {minute}'"
            if gtype and gtype.upper() in ("PENALTY", "OWN_GOAL"):
                label += f" ({gtype.lower().replace('_', ' ')})"
            scorer_strs.append(label)
        parts.append(f"Goals: {', '.join(scorer_strs)}.")

    if winner:
        parts.append(f"Winner: {winner}.")

    content = " ".join(parts)
    metadata = {
        "source": source_tag,
        "year": year,
        "teams": [home, away],
        "round": rnd,
        "date": date,
    }
    return Document(page_content=content, metadata=metadata)


def _docs_euro_matches(df: pd.DataFrame) -> list[Document]:
    """One Document per Euro match."""
    docs: list[Document] = []
    for _, row in df.iterrows():
        docs.append(_build_euro_nations_doc(row, "UEFA Euro", "euro_match"))
    return docs


def _docs_nations_matches(df: pd.DataFrame) -> list[Document]:
    """One Document per Nations League match."""
    docs: list[Document] = []
    for _, row in df.iterrows():
        docs.append(_build_euro_nations_doc(row, "UEFA Nations League", "nations_match"))
    return docs


def _docs_wc2026_teams(teams: list[dict]) -> list[Document]:
    """One Document per WC 2026 participating team."""
    docs: list[Document] = []
    for t in teams:
        name = t["name"]
        code = t.get("fifa_code", "")
        group = t.get("group", "")
        pos = t.get("group_position", "")
        pot = t.get("pot", "")
        rank = t.get("fifa_rank_seed", "")

        content = (
            f"{name} ({code}) is in Group {group} "
            f"(Position {pos}, Pot {pot}). "
            f"FIFA Rank Seed: {rank}."
        )
        metadata = {
            "source": "wc2026_team",
            "year": 2026,
            "teams": [name],
            "round": f"Group {group}",
        }
        docs.append(Document(page_content=content, metadata=metadata))
    return docs


def _docs_wc2026_fixtures(fixtures: list[dict]) -> list[Document]:
    """One Document per WC 2026 fixture."""
    docs: list[Document] = []
    for m in fixtures:
        mtype = m.get("type", "")
        group = m.get("group", "")
        matchday = m.get("matchday", "")
        kickoff = m.get("kickoff_utc", "")

        # For group matches, team names are populated; for knockouts, use labels
        home = m.get("home_team") or m.get("home_team_label") or "TBD"
        away = m.get("away_team") or m.get("away_team_label") or "TBD"

        if mtype == "group":
            stage = f"Group {group}, Matchday {matchday}"
        else:
            # Knockout rounds: type is 'round_of_32', 'round_of_16', etc.
            stage = mtype.replace("_", " ").title()

        content = f"2026 World Cup {stage}: {home} vs {away}."
        if kickoff:
            content += f" Kickoff: {kickoff}."

        # Include scores if match is finished
        if m.get("finished"):
            h_score = m.get("home_score")
            a_score = m.get("away_score")
            if h_score is not None and a_score is not None:
                content += f" Result: {home} {h_score}-{a_score} {away}."

        metadata = {
            "source": "wc2026_fixture",
            "year": 2026,
            "teams": [home, away],
            "round": stage,
        }
        docs.append(Document(page_content=content, metadata=metadata))
    return docs


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def create_documents(data: dict[str, Any] | None = None) -> list[Document]:
    """Build LangChain Documents from every dataset.

    Parameters
    ----------
    data : dict, optional
        Pre-loaded data dict (from ``load_all_data()``).  If *None*, data is
        loaded fresh.

    Returns
    -------
    list[Document]
        All documents with rich text content and structured metadata.
    """
    if data is None:
        data = load_all_data()

    docs: list[Document] = []
    docs.extend(_docs_wc_matches(data["wc_matches"]))
    docs.extend(_docs_wc_summary(data["wc_summary"]))
    docs.extend(_docs_euro_summary(data["euro_summary"]))
    docs.extend(_docs_euro_matches(data["euro_matches"]))
    docs.extend(_docs_nations_matches(data["nations_matches"]))
    docs.extend(_docs_wc2026_teams(data["wc2026_teams"]))
    docs.extend(_docs_wc2026_fixtures(data["wc2026_fixtures"]))
    return docs


# ---------------------------------------------------------------------------
# CLI quick-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Loading all data...")
    raw = load_all_data()
    for key, val in raw.items():
        if isinstance(val, pd.DataFrame):
            print(f"  {key}: {len(val)} rows")
        elif isinstance(val, list):
            print(f"  {key}: {len(val)} items")

    print("\nCreating documents...")
    all_docs = create_documents(raw)
    print(f"  Total documents: {len(all_docs)}")

    # Print breakdown by source
    from collections import Counter

    counts = Counter(d.metadata["source"] for d in all_docs)
    for src, cnt in sorted(counts.items()):
        print(f"    {src}: {cnt}")

    # Sample a few documents
    print("\n--- Sample Documents ---")
    samples = {
        "wc_match": None,
        "wc_summary": None,
        "euro_match": None,
        "euro_summary": None,
        "nations_match": None,
        "wc2026_team": None,
        "wc2026_fixture": None,
    }
    for d in all_docs:
        src = d.metadata["source"]
        if src in samples and samples[src] is None:
            samples[src] = d
    for src, doc in samples.items():
        if doc:
            print(f"\n[{src}]")
            print(f"  {doc.page_content[:200]}")
            print(f"  metadata: {doc.metadata}")
