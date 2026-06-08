"""
bracket_generator.py -- Auto-generate a complete WC2026 bracket (104 matches).

This is the key innovation feature for the GenAI hackathon: given an AI
prediction function, it simulates the entire tournament from group stage
through the Final and produces a bracket in a structured submission format.

The bracket structure (R32 feeders, KO feeders, third-place eligibility)
is ported from the verified TypeScript codebase in api-usa/src/core/.

Usage:
    from bracket_generator import BracketGenerator, heuristic_predict
    import json, pathlib

    ROOT = pathlib.Path(__file__).resolve().parents[2] / ".."
    teams = json.loads((ROOT / "teams.json").read_text())
    matches = json.loads((ROOT / "matches.json").read_text())

    gen = BracketGenerator(
        predict_fn=lambda a, b: heuristic_predict(a, b, teams),
        teams_data=teams,
        matches_data=matches,
    )
    bracket = gen.generate_full_bracket()
    payload = gen.to_submission_format(bracket)
"""

from __future__ import annotations

import json
import math
import pathlib
import random
from typing import Any, Callable, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Bracket topology -- ported from api-usa/src/core/bracketMap.ts
# ---------------------------------------------------------------------------

# R32 feeders: match_id -> [(kind, group_or_nothing), (kind, group_or_nothing)]
# kind is one of "winner", "runnerUp", "third"
R32_FEEDERS: Dict[int, List[Tuple[str, ...]]] = {
    73: [("runnerUp", "A"), ("runnerUp", "B")],
    74: [("winner", "E"), ("third",)],
    75: [("winner", "F"), ("runnerUp", "C")],
    76: [("winner", "C"), ("runnerUp", "F")],
    77: [("winner", "I"), ("third",)],
    78: [("runnerUp", "E"), ("runnerUp", "I")],
    79: [("winner", "A"), ("third",)],
    80: [("winner", "L"), ("third",)],
    81: [("winner", "D"), ("third",)],
    82: [("winner", "G"), ("third",)],
    83: [("runnerUp", "K"), ("runnerUp", "L")],
    84: [("winner", "H"), ("runnerUp", "J")],
    85: [("winner", "B"), ("third",)],
    86: [("winner", "J"), ("runnerUp", "H")],
    87: [("winner", "K"), ("third",)],
    88: [("runnerUp", "D"), ("runnerUp", "G")],
}

# KO feeders: match_id -> [(kind, upstream_match_id), ...]
KO_FEEDERS: Dict[int, List[Tuple[str, int]]] = {
    # R16
    89: [("winnerOf", 74), ("winnerOf", 77)],
    90: [("winnerOf", 73), ("winnerOf", 75)],
    91: [("winnerOf", 76), ("winnerOf", 78)],
    92: [("winnerOf", 79), ("winnerOf", 80)],
    93: [("winnerOf", 83), ("winnerOf", 84)],
    94: [("winnerOf", 81), ("winnerOf", 82)],
    95: [("winnerOf", 86), ("winnerOf", 88)],
    96: [("winnerOf", 85), ("winnerOf", 87)],
    # QF
    97: [("winnerOf", 89), ("winnerOf", 90)],
    98: [("winnerOf", 93), ("winnerOf", 94)],
    99: [("winnerOf", 91), ("winnerOf", 92)],
    100: [("winnerOf", 95), ("winnerOf", 96)],
    # SF
    101: [("winnerOf", 97), ("winnerOf", 98)],
    102: [("winnerOf", 99), ("winnerOf", 100)],
    # Third-place playoff
    103: [("loserOf", 101), ("loserOf", 102)],
    # Final
    104: [("winnerOf", 101), ("winnerOf", 102)],
}

# Third-place slot eligibility -- from api-usa/src/core/thirdPlaceTable.ts
SLOT_ELIGIBILITY: Dict[int, List[str]] = {
    74: ["A", "B", "C", "D", "F"],
    77: ["C", "D", "F", "G", "H"],
    79: ["C", "E", "F", "H", "I"],
    80: ["E", "H", "I", "J", "K"],
    81: ["B", "E", "F", "I", "J"],
    82: ["A", "E", "H", "I", "J"],
    85: ["E", "F", "G", "I", "J"],
    87: ["D", "E", "I", "J", "L"],
}

THIRD_PLACE_SLOTS: List[int] = [74, 77, 79, 80, 81, 82, 85, 87]

ALL_GROUP_LETTERS: List[str] = list("ABCDEFGHIJKL")


# ---------------------------------------------------------------------------
# Data types (mirrors the TS types in api-usa/src/core/types.ts)
# ---------------------------------------------------------------------------

class TeamRef:
    """Reference to a team with enough info for standings and bracket."""

    __slots__ = ("id", "name", "fifa_code", "group", "seed")

    def __init__(self, id: str, name: str, fifa_code: str, group: str, seed: int):
        self.id = id
        self.name = name
        self.fifa_code = fifa_code
        self.group = group
        self.seed = seed

    def __repr__(self) -> str:
        return f"TeamRef({self.name}, grp={self.group}, seed={self.seed})"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "fifa_code": self.fifa_code,
            "group": self.group,
            "seed": self.seed,
        }


class StandingsRow:
    """A single team's group-stage record."""

    __slots__ = (
        "team", "played", "won", "drawn", "lost",
        "goals_for", "goals_against", "goal_diff", "points",
    )

    def __init__(self, team: TeamRef):
        self.team = team
        self.played = 0
        self.won = 0
        self.drawn = 0
        self.lost = 0
        self.goals_for = 0
        self.goals_against = 0
        self.goal_diff = 0
        self.points = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "team": self.team.to_dict(),
            "played": self.played,
            "won": self.won,
            "drawn": self.drawn,
            "lost": self.lost,
            "goals_for": self.goals_for,
            "goals_against": self.goals_against,
            "goal_diff": self.goal_diff,
            "points": self.points,
        }


class RankedTeam(StandingsRow):
    """StandingsRow with a rank within its group (1 = winner, 4 = last)."""

    def __init__(self, row: StandingsRow, rank: int):
        super().__init__(row.team)
        self.played = row.played
        self.won = row.won
        self.drawn = row.drawn
        self.lost = row.lost
        self.goals_for = row.goals_for
        self.goals_against = row.goals_against
        self.goal_diff = row.goal_diff
        self.points = row.points
        self.rank = rank

    def to_dict(self) -> Dict[str, Any]:
        d = super().to_dict()
        d["rank"] = self.rank
        return d


# ---------------------------------------------------------------------------
# Group standings computation (port of api-usa/src/core/standings.ts)
# ---------------------------------------------------------------------------

def _stats_for_team(
    team: TeamRef,
    results: List[Dict[str, Any]],
) -> StandingsRow:
    """Compute group-stage stats for one team from match results."""
    row = StandingsRow(team)
    for r in results:
        if r["home_id"] == team.id:
            mine, theirs = r["home_score"], r["away_score"]
        elif r["away_id"] == team.id:
            mine, theirs = r["away_score"], r["home_score"]
        else:
            continue
        row.played += 1
        row.goals_for += mine
        row.goals_against += theirs
        if mine > theirs:
            row.won += 1
            row.points += 3
        elif mine < theirs:
            row.lost += 1
        else:
            row.drawn += 1
            row.points += 1
    row.goal_diff = row.goals_for - row.goals_against
    return row


def _sort_key(row: StandingsRow) -> Tuple:
    """Primary sort: points desc, GD desc, GF desc, seed asc."""
    return (-row.points, -row.goal_diff, -row.goals_for, row.team.seed)


def compute_group_standing(
    group_id: str,
    teams: List[TeamRef],
    results: List[Dict[str, Any]],
) -> List[RankedTeam]:
    """
    Compute standings for one group.

    FIFA tiebreaker cascade:
      1. Points
      2. Goal difference
      3. Goals scored
      4-6. Head-to-head (stubbed -- falls through to seed)
      7. Fair play (stubbed)
      8. Seed (lower = better; deterministic final fallback)
    """
    group_results = [r for r in results if r["group"] == group_id]
    rows = [_stats_for_team(t, group_results) for t in teams]
    rows.sort(key=_sort_key)
    return [RankedTeam(row, rank=i + 1) for i, row in enumerate(rows)]


# ---------------------------------------------------------------------------
# Third-place ranking + slot assignment (port of thirdPlace.ts + thirdPlaceTable.ts)
# ---------------------------------------------------------------------------

def rank_third_places(
    all_standings: List[List[RankedTeam]],
) -> List[RankedTeam]:
    """
    Rank the 12 third-placed teams across all groups and return the best 8.

    Tiebreaker: points, GD, GF, seed, group letter (deterministic final key).
    """
    if len(all_standings) != 12:
        raise ValueError(
            f"rank_third_places: expected 12 groups, got {len(all_standings)}"
        )
    thirds: List[RankedTeam] = []
    for group_standings in all_standings:
        third = next((r for r in group_standings if r.rank == 3), None)
        if third is None:
            raise ValueError(
                "rank_third_places: every group must have a 3rd-place team"
            )
        thirds.append(third)

    def sort_key(r: RankedTeam) -> Tuple:
        return (-r.points, -r.goal_diff, -r.goals_for, r.team.seed, r.team.group)

    thirds.sort(key=sort_key)
    return thirds[:8]


def resolve_third_place_assignment(
    groups: List[str],
) -> Dict[int, str]:
    """
    Backtracking solver: assign each of the 8 qualifying third-place groups
    to one of the 8 R32 slots, respecting eligibility constraints.

    Returns {match_id: group_letter} for each third-place slot.

    Port of api-usa/src/core/thirdPlaceTable.ts resolveThirdPlaceAssignment().
    """
    if len(groups) != 8:
        raise ValueError(f"Expected 8 qualifying groups, got {len(groups)}")

    sorted_groups = sorted(groups)
    assignment: Dict[int, str] = {}
    used: set = set()

    def fill_from(slot_idx: int) -> bool:
        if slot_idx == len(THIRD_PLACE_SLOTS):
            return True
        slot = THIRD_PLACE_SLOTS[slot_idx]
        eligible = SLOT_ELIGIBILITY[slot]
        for g in sorted_groups:
            if g in used:
                continue
            if g not in eligible:
                continue
            assignment[slot] = g
            used.add(g)
            if fill_from(slot_idx + 1):
                return True
            del assignment[slot]
            used.discard(g)
        return False

    if not fill_from(0):
        raise ValueError(
            f"No valid third-place slotting for {sorted_groups}. "
            "This indicates a bug in eligibility sets or impossible input."
        )
    return assignment


# ---------------------------------------------------------------------------
# Heuristic prediction (no API calls, uses seed rankings)
# ---------------------------------------------------------------------------

def heuristic_predict(
    team_a: str,
    team_b: str,
    teams_data: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Predict a match result using FIFA seed rankings.

    Lower seed = stronger team. The predicted winner is the better-seeded
    team, with score margins proportional to the seed gap.

    Returns {"home_score": int, "away_score": int, "winner": str}.
    """
    teams_by_name = {t["name"]: t for t in teams_data}

    a_info = teams_by_name.get(team_a)
    b_info = teams_by_name.get(team_b)

    if not a_info or not b_info:
        # Fallback: 1-0 to home team
        return {"home_score": 1, "away_score": 0, "winner": team_a}

    seed_a = a_info.get("seed", 25)
    seed_b = b_info.get("seed", 25)

    # Strength: lower seed = stronger. Normalize to 0..1 range (seed 1 -> 1.0, seed 48 -> 0.0)
    str_a = (49 - seed_a) / 48.0
    str_b = (49 - seed_b) / 48.0

    # Expected goals proportional to strength (range ~0.5 to 2.5)
    base_a = 0.5 + 2.0 * str_a
    base_b = 0.5 + 2.0 * str_b

    # Deterministic "random" based on team names for reproducibility
    hash_val = hash((team_a, team_b)) % 1000
    noise_a = (hash_val % 10) / 20.0 - 0.25
    noise_b = ((hash_val // 10) % 10) / 20.0 - 0.25

    score_a = max(0, round(base_a + noise_a))
    score_b = max(0, round(base_b + noise_b))

    # Determine winner
    if score_a > score_b:
        winner = team_a
    elif score_b > score_a:
        winner = team_b
    else:
        # Draw: better seed wins (for KO tiebreak)
        winner = team_a if seed_a < seed_b else team_b

    return {"home_score": score_a, "away_score": score_b, "winner": winner}


# ---------------------------------------------------------------------------
# BracketGenerator
# ---------------------------------------------------------------------------

class BracketGenerator:
    """
    Auto-generates a complete WC2026 bracket (104 matches) using a prediction
    function. This is the key innovation feature for the hackathon.

    Parameters
    ----------
    predict_fn : callable
        ``predict_fn(team_a: str, team_b: str) -> dict`` returning
        ``{"home_score": int, "away_score": int, "winner": str}``.
        Decoupled from LangChain -- can be an AI chain or a simple heuristic.
    teams_data : list[dict]
        Raw teams from teams.json (id, name, fifa_code, group, seed, ...).
    matches_data : list[dict]
        Raw matches from matches.json (id, type, group, home_team_id, ...).
    """

    def __init__(
        self,
        predict_fn: Callable[[str, str], Dict[str, Any]],
        teams_data: List[Dict[str, Any]],
        matches_data: List[Dict[str, Any]],
    ):
        self.predict_fn = predict_fn
        self.teams_data = teams_data
        self.matches_data = matches_data

        # Build lookup structures
        self._teams_by_id: Dict[str, TeamRef] = {}
        self._teams_by_group: Dict[str, List[TeamRef]] = {}
        self._group_matches: List[Dict[str, Any]] = []
        self._ko_matches: List[Dict[str, Any]] = []

        for t in teams_data:
            tid = str(t["id"])
            ref = TeamRef(
                id=tid,
                name=t["name"],
                fifa_code=t["fifa_code"],
                group=t["group"],
                seed=t["seed"],
            )
            self._teams_by_id[tid] = ref
            self._teams_by_group.setdefault(t["group"], []).append(ref)

        for m in matches_data:
            if m["type"] == "group":
                self._group_matches.append(m)
            else:
                self._ko_matches.append(m)

    def generate_full_bracket(self) -> Dict[str, Any]:
        """
        Generate the complete 104-match bracket.

        Returns
        -------
        dict with:
            "groups"    : list of group result dicts (72 matches)
            "standings" : dict of group -> list of ranked team dicts
            "knockouts" : list of KO result dicts (32 matches, ids 73-104)
            "champion"  : team name
        """
        # ---- Step 1: Predict all 72 group matches ----
        group_results = self._predict_group_stage()

        # ---- Step 2: Compute group standings ----
        all_standings: Dict[str, List[RankedTeam]] = {}
        for letter in ALL_GROUP_LETTERS:
            teams_in_group = self._teams_by_group.get(letter, [])
            standing = compute_group_standing(letter, teams_in_group, group_results)
            all_standings[letter] = standing

        # ---- Step 3: Rank third-place teams, pick best 8 ----
        standings_list = [all_standings[g] for g in ALL_GROUP_LETTERS]
        top_8_thirds = rank_third_places(standings_list)
        qualifying_groups = [r.team.group for r in top_8_thirds]

        # ---- Step 4: Resolve third-place slot assignments (backtracking) ----
        third_assignment = resolve_third_place_assignment(qualifying_groups)

        # ---- Step 5: Fill R32 slots from group results ----
        # Build group index: group_letter -> list of RankedTeam
        by_group = all_standings

        # Bracket state: match_id -> {home: TeamRef, away: TeamRef, winner: TeamRef, ...}
        bracket: Dict[int, Dict[str, Any]] = {}

        # Third-place teams indexed by their group letter
        third_by_group: Dict[str, TeamRef] = {}
        for group_standings in standings_list:
            third = next((r for r in group_standings if r.rank == 3), None)
            if third:
                third_by_group[third.team.group] = third.team

        # Fill R32 (matches 73-88)
        for match_id in range(73, 89):
            feeders = R32_FEEDERS[match_id]
            home = self._resolve_r32_feeder(feeders[0], by_group, third_assignment, third_by_group, match_id)
            away = self._resolve_r32_feeder(feeders[1], by_group, third_assignment, third_by_group, match_id)
            bracket[match_id] = {"home": home, "away": away, "winner": None}

        # ---- Step 6: Cascade through R16 -> QF -> SF -> 3rd -> Final ----
        ko_results = self._predict_knockout_stage(bracket)

        # ---- Step 7: Build return structure ----
        champion_entry = bracket.get(104)
        champion = champion_entry["winner"].name if champion_entry and champion_entry.get("winner") else "Unknown"

        return {
            "groups": group_results,
            "standings": {
                g: [r.to_dict() for r in rows]
                for g, rows in all_standings.items()
            },
            "third_place_qualifying": qualifying_groups,
            "third_place_assignment": third_assignment,
            "knockouts": ko_results,
            "champion": champion,
        }

    def _predict_group_stage(self) -> List[Dict[str, Any]]:
        """Predict all 72 group-stage matches."""
        results: List[Dict[str, Any]] = []

        for m in self._group_matches:
            home_id = str(m["home_team_id"])
            away_id = str(m["away_team_id"])
            home_team = self._teams_by_id.get(home_id)
            away_team = self._teams_by_id.get(away_id)

            if not home_team or not away_team:
                continue

            prediction = self.predict_fn(home_team.name, away_team.name)

            result = {
                "match_id": m["id"],
                "group": m["group"],
                "home_id": home_id,
                "away_id": away_id,
                "home_team": home_team.name,
                "away_team": away_team.name,
                "home_score": prediction["home_score"],
                "away_score": prediction["away_score"],
            }
            results.append(result)

        return results

    def _resolve_r32_feeder(
        self,
        feeder: Tuple[str, ...],
        by_group: Dict[str, List[RankedTeam]],
        third_assignment: Dict[int, str],
        third_by_group: Dict[str, TeamRef],
        match_id: int,
    ) -> Optional[TeamRef]:
        """Resolve a single R32 feeder to a TeamRef."""
        kind = feeder[0]

        if kind == "winner":
            group = feeder[1]
            standings = by_group.get(group, [])
            winner = next((r for r in standings if r.rank == 1), None)
            return winner.team if winner else None

        elif kind == "runnerUp":
            group = feeder[1]
            standings = by_group.get(group, [])
            runner = next((r for r in standings if r.rank == 2), None)
            return runner.team if runner else None

        elif kind == "third":
            group_letter = third_assignment.get(match_id)
            if group_letter:
                return third_by_group.get(group_letter)
            return None

        return None

    def _predict_knockout_stage(
        self,
        bracket: Dict[int, Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Predict R32 matches first, then cascade through R16 -> QF -> SF -> 3rd -> Final.
        Modifies ``bracket`` in-place and returns a list of KO result dicts.
        """
        ko_results: List[Dict[str, Any]] = []

        # Process all KO matches in order: 73-104
        for match_id in range(73, 105):
            slot = bracket.get(match_id)

            if match_id >= 89:
                # Resolve feeders from upstream matches
                feeders = KO_FEEDERS[match_id]
                home = self._resolve_ko_feeder(feeders[0], bracket)
                away = self._resolve_ko_feeder(feeders[1], bracket)
                if slot is None:
                    slot = {"home": home, "away": away, "winner": None}
                    bracket[match_id] = slot
                else:
                    slot["home"] = home
                    slot["away"] = away

            home_team = slot["home"] if slot else None
            away_team = slot["away"] if slot else None

            if not home_team or not away_team:
                ko_results.append({
                    "match_id": match_id,
                    "round": self._round_name(match_id),
                    "home_team": None,
                    "away_team": None,
                    "home_score": None,
                    "away_score": None,
                    "winner": None,
                })
                continue

            prediction = self.predict_fn(home_team.name, away_team.name)
            home_score = prediction["home_score"]
            away_score = prediction["away_score"]

            # Determine winner (KO matches cannot draw)
            if home_score > away_score:
                winner = home_team
                loser = away_team
            elif away_score > home_score:
                winner = away_team
                loser = home_team
            else:
                # Draw: use the prediction's winner pick (for penalties/ET)
                winner_name = prediction.get("winner", home_team.name)
                if winner_name == home_team.name:
                    winner = home_team
                    loser = away_team
                else:
                    winner = away_team
                    loser = home_team

            slot["winner"] = winner
            slot["loser"] = loser

            ko_results.append({
                "match_id": match_id,
                "round": self._round_name(match_id),
                "home_team": home_team.name,
                "away_team": away_team.name,
                "home_team_id": home_team.id,
                "away_team_id": away_team.id,
                "home_score": home_score,
                "away_score": away_score,
                "winner": winner.name,
                "winner_team_id": winner.id,
            })

        return ko_results

    def _resolve_ko_feeder(
        self,
        feeder: Tuple[str, int],
        bracket: Dict[int, Dict[str, Any]],
    ) -> Optional[TeamRef]:
        """Resolve a KO feeder (winnerOf/loserOf upstream match)."""
        kind, upstream_id = feeder
        upstream = bracket.get(upstream_id)
        if not upstream:
            return None

        if kind == "winnerOf":
            return upstream.get("winner")
        elif kind == "loserOf":
            return upstream.get("loser")
        return None

    @staticmethod
    def _round_name(match_id: int) -> str:
        """Map a match id to its round name."""
        if match_id <= 72:
            return "group"
        if match_id <= 88:
            return "r32"
        if match_id <= 96:
            return "r16"
        if match_id <= 100:
            return "qf"
        if match_id <= 102:
            return "sf"
        if match_id == 103:
            return "third"
        return "final"

    def to_submission_format(
        self,
        bracket: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Convert the bracket to the API submission format.

        Returns
        -------
        dict with:
            "groups"    : list of {matchId, homeScorePred, awayScorePred}
            "knockouts" : list of {matchId, homeScorePred, awayScorePred, winnerPickTeamId}
        """
        groups_payload: List[Dict[str, Any]] = []
        for g in bracket["groups"]:
            groups_payload.append({
                "matchId": g["match_id"],
                "homeScorePred": g["home_score"],
                "awayScorePred": g["away_score"],
            })

        ko_payload: List[Dict[str, Any]] = []
        for ko in bracket["knockouts"]:
            entry: Dict[str, Any] = {
                "matchId": ko["match_id"],
                "homeScorePred": ko["home_score"],
                "awayScorePred": ko["away_score"],
            }
            if ko.get("winner_team_id"):
                entry["winnerPickTeamId"] = ko["winner_team_id"]
            ko_payload.append(entry)

        return {
            "groups": groups_payload,
            "knockouts": ko_payload,
        }


# ---------------------------------------------------------------------------
# Convenience: load data from the project root and run
# ---------------------------------------------------------------------------

def load_project_data() -> Tuple[List[Dict], List[Dict]]:
    """Load teams.json and matches.json from the project root."""
    # __file__ = .../WC26Engine/hackathon/src/bracket_generator.py
    # parents: [0]=src, [1]=hackathon, [2]=WC26Engine
    src_dir = pathlib.Path(__file__).resolve().parent
    for base in [src_dir.parents[1], src_dir.parents[2], src_dir.parents[0]]:
        teams_path = base / "teams.json"
        matches_path = base / "matches.json"
        if teams_path.exists() and matches_path.exists():
            teams = json.loads(teams_path.read_text())
            matches = json.loads(matches_path.read_text())
            return teams, matches

    raise FileNotFoundError(
        "Could not find teams.json and matches.json. "
        "Expected them in the WC26Engine project root."
    )


def llm_predict(
    team_a: str,
    team_b: str,
    teams_data: List[Dict[str, Any]],
    llm=None,
    _cache: Dict[str, Dict[str, Any]] = {},
) -> Dict[str, Any]:
    """
    Predict a match result using an LLM (gpt-4o-mini by default).

    Returns {"home_score": int, "away_score": int, "winner": str,
             "confidence": float, "reasoning": str}.
    """
    cache_key = f"{team_a}_vs_{team_b}"
    if cache_key in _cache:
        return _cache[cache_key]

    if llm is None:
        from langchain_openai import ChatOpenAI
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)

    teams_by_name = {t["name"]: t for t in teams_data}
    a_info = teams_by_name.get(team_a, {})
    b_info = teams_by_name.get(team_b, {})

    prompt = f"""Predict the score for this 2026 FIFA World Cup match:
{team_a} (FIFA Seed: {a_info.get('seed', 'N/A')}, Group: {a_info.get('group', 'N/A')})
vs
{team_b} (FIFA Seed: {b_info.get('seed', 'N/A')}, Group: {b_info.get('group', 'N/A')})

Respond ONLY with valid JSON (no markdown, no extra text):
{{"home_score": <int>, "away_score": <int>, "winner": "<team name>", "confidence": <0.0-1.0>, "reasoning": "<1-2 sentences>"}}
"""
    from langchain_core.messages import HumanMessage
    response = llm.invoke([HumanMessage(content=prompt)])
    text = response.content.strip()

    # Strip markdown fences if present
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()

    try:
        result = json.loads(text)
        result["home_score"] = int(result.get("home_score", 1))
        result["away_score"] = int(result.get("away_score", 0))
        result["winner"] = str(result.get("winner", team_a))
        result["confidence"] = float(result.get("confidence", 0.5))
        result["reasoning"] = str(result.get("reasoning", ""))
    except (json.JSONDecodeError, KeyError, ValueError):
        # Fallback to heuristic if LLM output is malformed
        result = heuristic_predict(team_a, team_b, teams_data)
        result["confidence"] = 0.5
        result["reasoning"] = "LLM output could not be parsed; fell back to heuristic."

    _cache[cache_key] = result
    return result


def run_heuristic_bracket() -> Dict[str, Any]:
    """
    Convenience function: generate a full bracket using the heuristic predictor.
    Useful for quick testing without any API calls.
    """
    teams, matches = load_project_data()

    def predict(a: str, b: str) -> Dict[str, Any]:
        return heuristic_predict(a, b, teams)

    gen = BracketGenerator(
        predict_fn=predict,
        teams_data=teams,
        matches_data=matches,
    )
    return gen.generate_full_bracket()


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Generating WC2026 bracket with heuristic predictor...")
    bracket = run_heuristic_bracket()

    print(f"\nChampion: {bracket['champion']}")
    print(f"\nGroup matches predicted: {len(bracket['groups'])}")
    print(f"Knockout matches predicted: {len(bracket['knockouts'])}")
    print(f"Third-place qualifying groups: {bracket['third_place_qualifying']}")
    print(f"Third-place slot assignment: {bracket['third_place_assignment']}")

    print("\n--- Group Standings ---")
    for group_letter in ALL_GROUP_LETTERS:
        standings = bracket["standings"][group_letter]
        print(f"\nGroup {group_letter}:")
        for row in standings:
            t = row["team"]
            print(
                f"  {row['rank']}. {t['name']:20s}  "
                f"Pts={row['points']}  GD={row['goal_diff']:+d}  "
                f"GF={row['goals_for']}  GA={row['goals_against']}"
            )

    print("\n--- Knockout Stage ---")
    for ko in bracket["knockouts"]:
        if ko["home_team"] and ko["away_team"]:
            draw_marker = " (pens)" if ko["home_score"] == ko["away_score"] else ""
            print(
                f"  M{ko['match_id']:3d} [{ko['round']:5s}]  "
                f"{ko['home_team']:20s} {ko['home_score']}-{ko['away_score']} "
                f"{ko['away_team']:20s}  -> {ko['winner']}{draw_marker}"
            )
