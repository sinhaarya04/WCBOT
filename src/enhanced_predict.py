"""
enhanced_predict.py
-------------------
Orchestrator that combines feature-engineered team profiles + o3 scouting
research to predict all 72 World Cup 2026 group stage matches.

Usage:
    python -m src.enhanced_predict          # run all 72 predictions
    python -m src.enhanced_predict --test 3 # run 3 matches only (for testing)
"""

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from openai import OpenAI

from src.feature_engine import (
    build_all_profiles,
    compute_head_to_head,
    _load_wc_matches,
    _load_euro_matches,
    _load_nations_matches,
    _load_teams,
    _load_matches,
)
from src.team_researcher import research_all_teams

load_dotenv()

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PROFILES_CACHE = str(DATA_DIR / "team_profiles.json")
PREDICTION_CACHE_DIR = DATA_DIR / "prediction_cache"
OUTPUT_PATH = DATA_DIR / "enhanced_predictions.json"
MODEL = "o3"

SYSTEM_PROMPT = """You are an expert football match predictor for the 2026 FIFA World Cup.

You will receive detailed statistical profiles and scouting reports for two
teams about to play a group stage match. Predict the most likely scoreline.

Consider these factors in order of importance:
1. Current form and recent results (most predictive for short-term)
2. Squad quality, key player availability, and injury news
3. Head-to-head history (psychological edge, tactical familiarity)
4. Tactical matchup (playing style compatibility — e.g., high press vs
   counter-attack, possession vs defensive block)
5. Tournament pedigree (big-game composure, experience under pressure)
6. Motivation (must-win vs comfortable, nothing-to-lose underdog energy)
7. Home advantage (USA, Canada, Mexico are hosts — crowd, climate, travel)
8. FIFA seed (proxy for overall quality, but not sole determinant)

Statistical calibration for WC group stage matches:
- Average goals per match: ~2.5
- Upsets (lower seed wins): ~20-25% of matches
- Draws: ~20-25% of matches
- Most common scorelines: 1-0, 2-1, 1-1, 2-0, 0-0, 3-1
- Clean sheets: ~35% of matches feature at least one
- Goals per team per match: ~1.25 average

Important:
- Do NOT default to "the higher seed always wins". Upsets are real.
- Do NOT avoid draws. They are common in group stages.
- Do NOT inflate scorelines. 4-0 and 5-0 are rare in WC group matches.
- Consider each match independently. Don't engineer group outcomes.
- For debutant/unknown teams, predict conservatively (close matches).
- Home advantage is significant for USA, Mexico, and Canada."""


def _format_profile_for_prompt(profile: Dict[str, Any]) -> str:
    """Format a team profile dict into readable text for the prompt."""
    lines = []
    name = profile["name"]
    gc = profile.get("group_context", {})
    lines.append(f"Seed: {gc.get('seed', '?')} | Pot: {gc.get('pot', '?')} | "
                 f"Group: {gc.get('group', '?')}")

    if gc.get("is_host"):
        lines.append("** HOST NATION — home crowd advantage **")

    # Recent form
    rf = profile.get("recent_form", {})
    if rf.get("available"):
        lines.append(f"Recent Form (last {rf['matches']} matches): {rf['record']}")
        lines.append(f"  Win rate: {rf['win_rate']:.0%} | "
                     f"Goals/match: {rf['goals_scored_avg']} | "
                     f"Conceded/match: {rf['goals_conceded_avg']}")
        lines.append(f"  Clean sheet rate: {rf['clean_sheet_rate']:.0%} | "
                     f"Last 5 results: {rf['form_string']}")
        lines.append(f"  Last match: {rf.get('last_match_date', '?')}")
    else:
        lines.append("Recent Form: No historical data available")

    # Scoring profile
    sp = profile.get("scoring", {})
    if sp.get("available"):
        lines.append(f"All-time ({sp['total_matches']} matches): "
                     f"Scored {sp['avg_goals_scored']}/match, "
                     f"Conceded {sp['avg_goals_conceded']}/match, "
                     f"GD {sp['avg_goal_diff']:+.2f}")

    # xG
    xg = profile.get("xg", {})
    if xg.get("available"):
        lines.append(f"xG (WC 2018/2022, {xg['matches_with_xg']} matches): "
                     f"xG for {xg['avg_xg_for']}, xG against {xg.get('avg_xg_against', '?')}, "
                     f"clinical rating {xg['clinical_rating']} "
                     f"({'clinical finisher' if (xg['clinical_rating'] or 0) > 1.05 else 'underperformer' if (xg['clinical_rating'] or 0) < 0.95 else 'average efficiency'})")

    # Pedigree
    ped = profile.get("pedigree", {})
    lines.append(f"WC Pedigree: {ped.get('wc_appearances', 0)} appearances, "
                 f"{ped.get('wc_titles', 0)} titles, "
                 f"best: {ped.get('wc_best_round', '?')}")
    if ped.get("recent_wc"):
        lines.append(f"  Recent: {ped['recent_wc']}")

    return "\n".join(lines)


def _format_h2h_for_prompt(h2h: Dict[str, Any]) -> str:
    """Format head-to-head record for the prompt."""
    if h2h.get("total_meetings", 0) == 0:
        return "No previous meetings in available data."
    lines = [h2h["summary"]]
    for m in h2h.get("recent", []):
        lines.append(f"  {m}")
    return "\n".join(lines)


def predict_match(team_a: str, team_b: str,
                   profiles: Dict[str, Dict],
                   research: Dict[str, str],
                   wc_df, euro_df, nations_df,
                   group: str = "",
                   matchday: int = 0,
                   match_id: int = 0,
                   cache_dir: Optional[Path] = None,
                   force_refresh: bool = False) -> Dict[str, Any]:
    """Predict a single match using profiles + research via o3."""
    # Check cache
    cache_dir = cache_dir or PREDICTION_CACHE_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)
    safe = f"{team_a.replace(' ', '_')}_vs_{team_b.replace(' ', '_')}"
    cache_file = cache_dir / f"{safe}.json"

    if not force_refresh and cache_file.exists():
        with open(cache_file) as f:
            return json.load(f)

    # Build prompt components
    profile_a = profiles.get(team_a, {"name": team_a})
    profile_b = profiles.get(team_b, {"name": team_b})
    research_a = research.get(team_a, "No scouting report available.")
    research_b = research.get(team_b, "No scouting report available.")
    h2h = compute_head_to_head(team_a, team_b, wc_df, euro_df, nations_df)

    # Contextual notes
    notes = []
    gc_a = profile_a.get("group_context", {})
    gc_b = profile_b.get("group_context", {})
    if gc_a.get("is_host"):
        notes.append(f"{team_a} is a HOST NATION — expect strong home crowd support.")
    if gc_b.get("is_host"):
        notes.append(f"{team_b} is a HOST NATION — expect strong home crowd support.")
    if matchday == 3:
        notes.append("Matchday 3: final group game. Both teams may already know "
                     "their standings situation, affecting motivation and lineup choices.")
    if matchday == 1:
        notes.append("Matchday 1: opening group game. Teams may be cautious, "
                     "not wanting to lose their first match. Expect tighter play.")

    dq_a = profile_a.get("data_quality", {})
    dq_b = profile_b.get("data_quality", {})
    if dq_a.get("total_matches", 0) < 5:
        notes.append(f"{team_a} has very limited historical data ({dq_a.get('total_matches', 0)} matches). "
                     "Predict conservatively.")
    if dq_b.get("total_matches", 0) < 5:
        notes.append(f"{team_b} has very limited historical data ({dq_b.get('total_matches', 0)} matches). "
                     "Predict conservatively.")

    user_prompt = f"""=== MATCH: {team_a} vs {team_b} ===
Group {group}, Matchday {matchday}

--- {team_a} PROFILE ---
{_format_profile_for_prompt(profile_a)}

Scouting Report:
{research_a}

--- {team_b} PROFILE ---
{_format_profile_for_prompt(profile_b)}

Scouting Report:
{research_b}

--- HEAD TO HEAD ---
{_format_h2h_for_prompt(h2h)}

--- CONTEXTUAL NOTES ---
{chr(10).join(notes) if notes else "No special notes."}

Respond with ONLY valid JSON (no markdown fences):
{{"home_team": "{team_a}", "away_team": "{team_b}", "home_score": <int>, "away_score": <int>, "winner": "<team name or Draw>", "confidence": <float 0.0-1.0>, "reasoning": "<2-3 sentences explaining the key factors>"}}"""

    # Call o3
    client = OpenAI()
    for attempt in range(2):
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                max_completion_tokens=500,
            )
            raw = resp.choices[0].message.content or ""
            # Strip markdown fences if present
            raw = raw.strip()
            if raw.startswith("```"):
                raw = raw.split("\n", 1)[1] if "\n" in raw else raw[3:]
            if raw.endswith("```"):
                raw = raw[:-3]
            raw = raw.strip()

            result = json.loads(raw)
            result["match_id"] = match_id
            result["group"] = group
            result["matchday"] = matchday
            result["model"] = MODEL
            result["fallback"] = False
            break
        except Exception as e:
            if attempt == 0:
                time.sleep(2)
                continue
            # Fallback to simple seed-based prediction
            seed_a = gc_a.get("seed", 25)
            seed_b = gc_b.get("seed", 25)
            str_a = (49 - seed_a) / 48.0
            str_b = (49 - seed_b) / 48.0
            sc_a = max(0, round(0.5 + 2.0 * str_a))
            sc_b = max(0, round(0.5 + 2.0 * str_b))
            winner = team_a if sc_a > sc_b else (team_b if sc_b > sc_a else "Draw")
            result = {
                "home_team": team_a, "away_team": team_b,
                "home_score": sc_a, "away_score": sc_b,
                "winner": winner, "confidence": 0.3,
                "reasoning": f"Fallback prediction (API error: {e})",
                "match_id": match_id, "group": group,
                "matchday": matchday, "model": "heuristic_fallback",
                "fallback": True,
            }

    # Cache
    with open(cache_file, "w") as f:
        json.dump(result, f, indent=2)

    return result


# ---------------------------------------------------------------------------
# Full group stage runner
# ---------------------------------------------------------------------------

def run_group_predictions(force_refresh: bool = False,
                           max_matches: Optional[int] = None) -> Dict[str, Any]:
    """Run predictions for all 72 group stage matches."""
    print("=" * 60)
    print("  Enhanced WC2026 Group Stage Predictions")
    print("=" * 60)

    # Step 1: Load data
    print("\n[1/4] Loading data...")
    wc_df = _load_wc_matches()
    euro_df = _load_euro_matches()
    nations_df = _load_nations_matches()
    teams_data = _load_teams()
    matches_data = _load_matches()

    # Step 2: Build team profiles
    print("\n[2/4] Building team profiles...")
    profiles = build_all_profiles(cache_path=PROFILES_CACHE)

    # Step 3: Research teams
    print("\n[3/4] Researching teams via o3...")
    research = research_all_teams(teams_data, force_refresh=force_refresh)

    # Step 4: Predict matches
    print("\n[4/4] Predicting group matches via o3...")
    group_matches = [m for m in matches_data if m.get("type") == "group"]
    group_matches.sort(key=lambda m: (m.get("matchday", 0), m.get("group", ""), m.get("id", 0)))

    if max_matches:
        group_matches = group_matches[:max_matches]

    predictions = []
    total = len(group_matches)

    for i, match in enumerate(group_matches, 1):
        home = match.get("home_team", "")
        away = match.get("away_team", "")
        group = match.get("group", "")
        md = match.get("matchday", 0)
        mid = match.get("id", 0)

        print(f"  [{i:2d}/{total}] {home} vs {away} (Group {group}, MD{md})...",
              end="", flush=True)
        t0 = time.time()

        pred = predict_match(
            team_a=home, team_b=away,
            profiles=profiles, research=research,
            wc_df=wc_df, euro_df=euro_df, nations_df=nations_df,
            group=group, matchday=md, match_id=mid,
            force_refresh=force_refresh,
        )
        predictions.append(pred)
        elapsed = time.time() - t0
        cached = "(cached)" if elapsed < 0.5 else f"({elapsed:.1f}s)"

        hs = pred.get("home_score", "?")
        aws = pred.get("away_score", "?")
        winner = pred.get("winner", "?")
        conf = pred.get("confidence", 0)
        print(f" {hs}-{aws} → {winner} [{conf:.0%}] {cached}")

    output = {
        "metadata": {
            "model": MODEL,
            "timestamp": datetime.now().isoformat(),
            "total_matches": len(predictions),
        },
        "predictions": predictions,
    }

    return output


def print_predictions_table(output: Dict[str, Any]) -> None:
    """Pretty-print predictions grouped by group."""
    preds = output["predictions"]
    by_group: Dict[str, List[Dict]] = {}
    for p in preds:
        by_group.setdefault(p.get("group", "?"), []).append(p)

    print("\n" + "=" * 70)
    print("  GROUP STAGE PREDICTIONS — WORLD CUP 2026")
    print("=" * 70)

    for group in sorted(by_group.keys()):
        print(f"\n  Group {group}:")
        matches = sorted(by_group[group], key=lambda p: (p.get("matchday", 0), p.get("match_id", 0)))
        for p in matches:
            home = p["home_team"]
            away = p["away_team"]
            hs = p["home_score"]
            aws = p["away_score"]
            conf = p.get("confidence", 0)
            reasoning = p.get("reasoning", "")[:80]
            md = p.get("matchday", "?")
            print(f"    MD{md}: {home:20s} {hs}-{aws} {away:20s}  [{conf:.0%}] {reasoning}")


def save_predictions(output: Dict[str, Any], path: Optional[str] = None) -> None:
    """Save predictions to JSON file."""
    path = path or str(OUTPUT_PATH)
    with open(path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved to {path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Enhanced WC2026 group stage predictions")
    parser.add_argument("--test", type=int, default=None,
                        help="Run only N matches (for testing)")
    parser.add_argument("--force", action="store_true",
                        help="Force refresh all caches")
    args = parser.parse_args()

    output = run_group_predictions(
        force_refresh=args.force,
        max_matches=args.test,
    )

    print_predictions_table(output)
    save_predictions(output)
