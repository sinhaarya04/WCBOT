"""
feature_engine.py
-----------------
Compute structured per-team statistical profiles from all available
historical data (WC 1930-2022, Euro 2016-2024, Nations League 2023-2025).

Outputs a JSON-serialisable dict per team with form, scoring, xG, pedigree,
and group context. Used by enhanced_predict.py to build rich LLM prompts.
"""

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

# ---------------------------------------------------------------------------
# Team name resolution
# ---------------------------------------------------------------------------

# Maps teams.json canonical name → list of aliases found in historical CSVs
_ALIASES: Dict[str, List[str]] = {
    "South Korea": ["Korea Republic"],
    "USA": ["United States"],
    "Iran": ["IR Iran"],
    "Czechia": ["Czech Republic", "Czechoslovakia"],
    "Ivory Coast": ["Côte d'Ivoire"],
    "Türkiye": ["Turkey", "Türki\u0307ye"],
    "DR Congo": ["Zaire", "Congo DR"],
}

# Build reverse lookup: historical name → canonical name
_REVERSE: Dict[str, str] = {}
for canonical, aliases in _ALIASES.items():
    for alias in aliases:
        _REVERSE[alias] = canonical


def to_canonical(name: str) -> str:
    """Map any known alias to the teams.json canonical name."""
    return _REVERSE.get(name, name)


def get_aliases(canonical: str) -> List[str]:
    """Return all names a team might appear under in historical data."""
    return [canonical] + _ALIASES.get(canonical, [])


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _load_wc_matches() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "matches_1930_2022.csv")
    df["date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["competition"] = "World Cup"
    return df


def _load_euro_matches() -> pd.DataFrame:
    frames = []
    for year_file in sorted((DATA_DIR / "euro").glob("*.csv")):
        chunk = pd.read_csv(year_file)
        chunk["competition"] = "Euro"
        frames.append(chunk)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    # Normalise column names to match WC schema
    df.rename(columns={"home_score": "home_score", "away_score": "away_score"}, inplace=True)
    return df


def _load_nations_matches() -> pd.DataFrame:
    frames = []
    for year_file in sorted((DATA_DIR / "nations").glob("*.csv")):
        chunk = pd.read_csv(year_file)
        chunk["competition"] = "Nations League"
        frames.append(chunk)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df


def _load_wc_summaries() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "world_cup.csv")


def _load_teams() -> List[Dict[str, Any]]:
    with open(DATA_DIR.parent / "teams.json") as f:
        return json.load(f)


def _load_matches() -> List[Dict[str, Any]]:
    with open(DATA_DIR.parent / "matches.json") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Unified match history
# ---------------------------------------------------------------------------

def _team_matches(team: str, wc: pd.DataFrame, euro: pd.DataFrame,
                  nations: pd.DataFrame) -> pd.DataFrame:
    """Return all matches involving *team* (any alias), chronologically."""
    aliases = get_aliases(team)
    rows = []
    for df in [wc, euro, nations]:
        if df.empty:
            continue
        mask = df["home_team"].isin(aliases) | df["away_team"].isin(aliases)
        sub = df.loc[mask].copy()
        if sub.empty:
            continue
        # Normalise perspective: scored / conceded from this team's POV
        is_home = sub["home_team"].isin(aliases)
        sub["scored"] = sub["home_score"].where(is_home, sub["away_score"])
        sub["conceded"] = sub["away_score"].where(is_home, sub["home_score"])
        sub["opponent"] = sub["away_team"].where(is_home, sub["home_team"])
        sub["is_home"] = is_home
        sub["result"] = sub.apply(
            lambda r: "W" if r["scored"] > r["conceded"]
            else ("D" if r["scored"] == r["conceded"] else "L"),
            axis=1,
        )
        rows.append(sub)
    if not rows:
        return pd.DataFrame()
    combined = pd.concat(rows, ignore_index=True)
    combined = combined.dropna(subset=["date"]).sort_values("date")
    return combined


# ---------------------------------------------------------------------------
# Feature computation
# ---------------------------------------------------------------------------

def compute_recent_form(matches: pd.DataFrame, n: int = 15) -> Dict[str, Any]:
    """Win/draw/loss record and scoring averages over the last *n* matches."""
    if matches.empty:
        return {"available": False}
    recent = matches.tail(n)
    total = len(recent)
    wins = int((recent["result"] == "W").sum())
    draws = int((recent["result"] == "D").sum())
    losses = int((recent["result"] == "L").sum())
    form_str = "".join(recent["result"].tolist()[-5:])  # last 5
    return {
        "available": True,
        "matches": total,
        "record": f"{wins}W {draws}D {losses}L",
        "win_rate": round(wins / total, 3) if total else 0,
        "unbeaten_rate": round((wins + draws) / total, 3) if total else 0,
        "goals_scored_avg": round(recent["scored"].mean(), 2),
        "goals_conceded_avg": round(recent["conceded"].mean(), 2),
        "clean_sheet_rate": round((recent["conceded"] == 0).mean(), 2),
        "form_string": form_str,
        "last_match_date": str(recent["date"].iloc[-1].date()) if total else None,
    }


def compute_scoring_profile(matches: pd.DataFrame) -> Dict[str, Any]:
    """All-time scoring averages."""
    if matches.empty:
        return {"available": False}
    return {
        "available": True,
        "total_matches": len(matches),
        "avg_goals_scored": round(matches["scored"].mean(), 2),
        "avg_goals_conceded": round(matches["conceded"].mean(), 2),
        "avg_goal_diff": round((matches["scored"] - matches["conceded"]).mean(), 2),
        "max_scored": int(matches["scored"].max()),
        "max_conceded": int(matches["conceded"].max()),
    }


def compute_xg_efficiency(team: str, wc: pd.DataFrame) -> Dict[str, Any]:
    """xG efficiency from WC 2018/2022 (only tournaments with xG data)."""
    aliases = get_aliases(team)
    recent = wc[wc["Year"].isin([2018, 2022])].copy()
    if recent.empty:
        return {"available": False}

    is_home = recent["home_team"].isin(aliases)
    is_away = recent["away_team"].isin(aliases)
    mask = is_home | is_away
    sub = recent[mask].copy()
    if sub.empty:
        return {"available": False}

    # Extract xG values
    xg_for = []
    goals_for = []
    xg_against = []
    for _, row in sub.iterrows():
        if row["home_team"] in aliases:
            hxg = pd.to_numeric(row.get("home_xg"), errors="coerce")
            axg = pd.to_numeric(row.get("away_xg"), errors="coerce")
            if pd.notna(hxg):
                xg_for.append(hxg)
                goals_for.append(row["home_score"])
            if pd.notna(axg):
                xg_against.append(axg)
        else:
            hxg = pd.to_numeric(row.get("home_xg"), errors="coerce")
            axg = pd.to_numeric(row.get("away_xg"), errors="coerce")
            if pd.notna(axg):
                xg_for.append(axg)
                goals_for.append(row["away_score"])
            if pd.notna(hxg):
                xg_against.append(hxg)

    if not xg_for:
        return {"available": False}

    avg_xg = sum(xg_for) / len(xg_for)
    avg_goals = sum(goals_for) / len(goals_for)
    clinical = round(avg_goals / avg_xg, 2) if avg_xg > 0 else None

    return {
        "available": True,
        "matches_with_xg": len(xg_for),
        "avg_xg_for": round(avg_xg, 2),
        "avg_xg_against": round(sum(xg_against) / len(xg_against), 2) if xg_against else None,
        "xg_overperformance": round(avg_goals - avg_xg, 2),
        "clinical_rating": clinical,
    }


def compute_tournament_pedigree(team: str, wc: pd.DataFrame,
                                 wc_summary: pd.DataFrame) -> Dict[str, Any]:
    """World Cup history: appearances, titles, best finish."""
    aliases = get_aliases(team)
    mask = wc["home_team"].isin(aliases) | wc["away_team"].isin(aliases)
    appearances = sorted(wc.loc[mask, "Year"].dropna().unique().tolist())

    titles = 0
    finals = 0
    best_round = None
    round_priority = {
        "Final": 1, "Semi-finals": 2, "Quarter-finals": 3,
        "Round of 16": 4, "Round of 32": 5, "Group stage": 6,
    }
    for _, row in wc_summary.iterrows():
        champ = str(row.get("Champion", ""))
        runner = str(row.get("Runner-Up", ""))
        if champ in aliases:
            titles += 1
            finals += 1
        elif runner in aliases:
            finals += 1

    # Scan match rounds for best finish
    team_matches = wc.loc[mask]
    for _, row in team_matches.iterrows():
        r = str(row.get("Round", ""))
        for label in round_priority:
            if label.lower() in r.lower():
                if best_round is None or round_priority[label] < round_priority.get(best_round, 99):
                    best_round = label
                break

    # Recent WC performance (2018, 2022)
    recent_perf = []
    for yr in [2018, 2022]:
        yr_matches = team_matches[team_matches["Year"] == yr]
        if yr_matches.empty:
            continue
        last_round = yr_matches.iloc[-1].get("Round", "?")
        recent_perf.append(f"{yr}: {last_round}")

    return {
        "wc_appearances": len(appearances),
        "wc_titles": titles,
        "wc_finals": finals,
        "wc_best_round": best_round or "Never qualified",
        "recent_wc": ", ".join(recent_perf) if recent_perf else "Did not participate in 2018/2022",
        "years": appearances[-5:] if appearances else [],
    }


def compute_head_to_head(team_a: str, team_b: str,
                          wc: pd.DataFrame, euro: pd.DataFrame,
                          nations: pd.DataFrame) -> Dict[str, Any]:
    """Head-to-head record between two teams across all competitions."""
    aliases_a = get_aliases(team_a)
    aliases_b = get_aliases(team_b)
    rows = []
    for df in [wc, euro, nations]:
        if df.empty:
            continue
        mask = (
            (df["home_team"].isin(aliases_a) & df["away_team"].isin(aliases_b)) |
            (df["home_team"].isin(aliases_b) & df["away_team"].isin(aliases_a))
        )
        sub = df[mask].copy()
        if sub.empty:
            continue
        rows.append(sub)

    if not rows:
        return {"total_meetings": 0, "summary": "No previous meetings in available data."}

    h2h = pd.concat(rows, ignore_index=True).dropna(subset=["date"]).sort_values("date")
    a_wins = 0
    b_wins = 0
    draws = 0
    a_goals = 0
    b_goals = 0
    meetings = []

    for _, row in h2h.iterrows():
        home = row["home_team"]
        hs = int(row["home_score"]) if pd.notna(row["home_score"]) else 0
        aws = int(row["away_score"]) if pd.notna(row["away_score"]) else 0
        comp = row.get("competition", "")
        dt = str(row["date"].date()) if pd.notna(row["date"]) else "?"

        if home in aliases_a:
            a_sc, b_sc = hs, aws
        else:
            a_sc, b_sc = aws, hs

        a_goals += a_sc
        b_goals += b_sc
        if a_sc > b_sc:
            a_wins += 1
        elif b_sc > a_sc:
            b_wins += 1
        else:
            draws += 1
        meetings.append(f"{dt}: {team_a} {a_sc}-{b_sc} {team_b} ({comp})")

    last_3 = meetings[-3:] if len(meetings) > 3 else meetings
    return {
        "total_meetings": len(meetings),
        f"{team_a}_wins": a_wins,
        f"{team_b}_wins": b_wins,
        "draws": draws,
        f"{team_a}_goals": a_goals,
        f"{team_b}_goals": b_goals,
        "summary": f"{len(meetings)} meetings: {team_a} {a_wins}W, {team_b} {b_wins}W, {draws}D",
        "recent": last_3,
    }


def compute_group_context(team_name: str, teams_data: List[Dict],
                           matches_data: List[Dict]) -> Dict[str, Any]:
    """Seed, pot, group, opponents, host flag."""
    team = next((t for t in teams_data if t["name"] == team_name), None)
    if not team:
        return {"available": False}

    group = team["group"]
    group_mates = [t for t in teams_data if t["group"] == group and t["name"] != team_name]
    opponents = [t["name"] for t in group_mates]
    group_seeds = [t["seed"] for t in teams_data if t["group"] == group]

    # Count group matches for this team
    group_matches = [
        m for m in matches_data
        if m.get("type") == "group" and (
            m.get("home_team") == team_name or m.get("away_team") == team_name
        )
    ]

    hosts = {"USA", "Mexico", "Canada"}
    return {
        "seed": team["seed"],
        "pot": team["pot"],
        "group": group,
        "group_position": team.get("group_position", None),
        "opponents": opponents,
        "group_avg_seed": round(sum(group_seeds) / len(group_seeds), 1),
        "is_host": team_name in hosts,
        "group_matches": len(group_matches),
    }


# ---------------------------------------------------------------------------
# Profile builder
# ---------------------------------------------------------------------------

def build_team_profile(team_name: str, wc: pd.DataFrame, euro: pd.DataFrame,
                        nations: pd.DataFrame, wc_summary: pd.DataFrame,
                        teams_data: List[Dict], matches_data: List[Dict]) -> Dict[str, Any]:
    """Build a complete statistical profile for one team."""
    all_matches = _team_matches(team_name, wc, euro, nations)
    return {
        "name": team_name,
        "recent_form": compute_recent_form(all_matches, n=15),
        "scoring": compute_scoring_profile(all_matches),
        "xg": compute_xg_efficiency(team_name, wc),
        "pedigree": compute_tournament_pedigree(team_name, wc, wc_summary),
        "group_context": compute_group_context(team_name, teams_data, matches_data),
        "data_quality": {
            "total_matches": len(all_matches),
            "has_recent_form": len(all_matches) >= 5,
            "has_xg": not all_matches.empty and team_name in
                [to_canonical(n) for n in wc[wc["Year"].isin([2018, 2022])]["home_team"].unique()] +
                [to_canonical(n) for n in wc[wc["Year"].isin([2018, 2022])]["away_team"].unique()],
        },
    }


def build_all_profiles(cache_path: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """Build profiles for all 48 WC2026 teams. Caches to JSON if *cache_path* given."""
    if cache_path and os.path.exists(cache_path):
        with open(cache_path) as f:
            return json.load(f)

    print("Loading data...")
    wc = _load_wc_matches()
    euro = _load_euro_matches()
    nations = _load_nations_matches()
    wc_summary = _load_wc_summaries()
    teams_data = _load_teams()
    matches_data = _load_matches()

    profiles = {}
    for i, team in enumerate(teams_data, 1):
        name = team["name"]
        print(f"  [{i:2d}/48] {name}...")
        profiles[name] = build_team_profile(
            name, wc, euro, nations, wc_summary, teams_data, matches_data,
        )

    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        with open(cache_path, "w") as f:
            json.dump(profiles, f, indent=2, default=str)
        print(f"Saved profiles to {cache_path}")

    return profiles


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    cache = str(DATA_DIR / "team_profiles.json")
    # Force rebuild
    if os.path.exists(cache):
        os.remove(cache)
    profiles = build_all_profiles(cache_path=cache)

    # Print a sample
    for name in ["France", "Brazil", "Morocco", "USA", "Curaçao"]:
        p = profiles.get(name)
        if p:
            print(f"\n{'='*60}")
            print(f"  {name}")
            print(f"{'='*60}")
            print(json.dumps(p, indent=2, default=str))
