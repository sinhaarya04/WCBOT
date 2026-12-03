"""
team_researcher.py
------------------
Use OpenAI o3 to research current (2025-June 2026) team status for each
of the 48 WC2026 teams. Fills the data gap since historical datasets only
extend to ~2024.

Results are cached per team as JSON files so repeated runs don't burn API
credits. Cache expires after 24 hours by default.
"""

import json
import os
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "team_research_cache"
MODEL = "o3"


def _build_research_prompt(team_name: str, seed: int, group: str,
                            opponents: List[str], pot: int) -> str:
    opp_str = ", ".join(opponents) if opponents else "unknown"
    return f"""You are a football intelligence analyst preparing a scouting report
for the 2026 FIFA World Cup (June-July 2026, hosted in USA/Canada/Mexico).

Team: {team_name}
FIFA Seed: {seed}
Group: {group} (opponents: {opp_str})
Pot: {pot}

Produce a structured scouting report covering:

1. SQUAD STATUS: Key players (top 5 most important), star performers, aging
   squad concerns, emerging young talents. Current club form of key players.

2. INJURIES & SUSPENSIONS: Any known injuries to key players heading into
   the World Cup. Who is doubtful, who is confirmed out?

3. COACHING: Current head coach, tactical system (e.g., 4-3-3, 3-5-2),
   playing style (possession, counter-attack, defensive, high-press, etc.).
   Any recent coaching changes since 2024?

4. QUALIFYING FORM: How did they qualify for WC 2026? Dominant campaign or
   barely squeezed through? Key qualifying results.

5. RECENT RESULTS (2025-2026): Last 5-10 international match results with
   scores. Notable wins or concerning losses.

6. STRENGTHS: What does this team do well? (set pieces, pressing,
   individual brilliance, defensive organisation, squad depth, etc.)

7. WEAKNESSES: Known vulnerabilities (slow centre-backs, poor at defending
   set pieces, lack of creativity, goalkeeper concerns, etc.)

8. TOURNAMENT OUTLOOK: Realistic expectation — favourites, contenders,
   dark horses, or likely group-stage exits?

Format as structured text with clear section headers.
Keep factual and concise. Each section should be 2-4 sentences max."""


def research_team(team_name: str, seed: int, group: str,
                   opponents: List[str], pot: int,
                   cache_dir: Optional[str] = None,
                   force_refresh: bool = False) -> str:
    """Research a single team via o3. Returns the scouting report text."""
    cache_path = Path(cache_dir or CACHE_DIR)
    cache_path.mkdir(parents=True, exist_ok=True)

    safe_name = team_name.replace(" ", "_").replace("/", "_")
    cache_file = cache_path / f"{safe_name}.json"

    # Check cache
    if not force_refresh and cache_file.exists():
        with open(cache_file) as f:
            cached = json.load(f)
        cached_at = datetime.fromisoformat(cached.get("timestamp", "2000-01-01"))
        if datetime.now() - cached_at < timedelta(hours=24):
            return cached["research"]

    # Call o3
    client = OpenAI()
    prompt = _build_research_prompt(team_name, seed, group, opponents, pot)

    for attempt in range(2):
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "user", "content": prompt},
                ],
                max_completion_tokens=2000,
            )
            research_text = resp.choices[0].message.content or ""
            break
        except Exception as e:
            if attempt == 0:
                time.sleep(2)
                continue
            research_text = f"[Research failed: {e}]"

    # Cache
    with open(cache_file, "w") as f:
        json.dump({
            "team": team_name,
            "timestamp": datetime.now().isoformat(),
            "model": MODEL,
            "research": research_text,
        }, f, indent=2)

    return research_text


def research_all_teams(teams_data: List[Dict[str, Any]],
                        cache_dir: Optional[str] = None,
                        force_refresh: bool = False) -> Dict[str, str]:
    """Research all 48 teams. Returns {team_name: scouting_report}."""
    # Build group lookup
    groups: Dict[str, List[str]] = {}
    for t in teams_data:
        groups.setdefault(t["group"], []).append(t["name"])

    results: Dict[str, str] = {}
    total = len(teams_data)

    for i, team in enumerate(teams_data, 1):
        name = team["name"]
        opponents = [n for n in groups.get(team["group"], []) if n != name]
        print(f"  [{i:2d}/{total}] Researching {name}...", end="", flush=True)
        t0 = time.time()

        text = research_team(
            team_name=name,
            seed=team["seed"],
            group=team["group"],
            opponents=opponents,
            pot=team["pot"],
            cache_dir=cache_dir,
            force_refresh=force_refresh,
        )
        results[name] = text
        elapsed = time.time() - t0
        cached = "(cached)" if elapsed < 0.5 else f"({elapsed:.1f}s)"
        print(f" done {cached}")

    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    with open(Path(__file__).resolve().parent.parent / "teams.json") as f:
        teams = json.load(f)

    reports = research_all_teams(teams)

    # Print a sample
    for name in ["France", "USA", "Morocco"]:
        print(f"\n{'='*60}")
        print(f"  {name}")
        print(f"{'='*60}")
        print(reports.get(name, "No report")[:500])
        print("...")
