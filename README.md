<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/LangGraph-ReAct%20Agent-purple?style=for-the-badge" />
  <img src="https://img.shields.io/badge/RAG-FAISS%20%2B%201664%20docs-green?style=for-the-badge" />
  <img src="https://img.shields.io/badge/LLM-GPT--4o--mini-orange?style=for-the-badge&logo=openai" />
</p>

<h1 align="center">⚽ WCBOT — World Cup 2026 AI Chatbot</h1>

AI-powered World Cup 2026 chatbot that answers historical questions, predicts match outcomes, and simulates the full 104-match tournament bracket.

Built for the **GenAI Hackathon (June 2026)** by Aryan Sinha.

---

## Features

- **RAG-powered Q&A** — Ask any question about World Cup history (1930-2022), powered by 1,664 indexed documents and FAISS vector search
- **Match predictions** — Structured predictions with scores, confidence levels, key factors, and stated limitations
- **Full bracket simulation** — Simulates all 104 matches from group stage through the Final using two strategies:
  - **Heuristic** — Fast, deterministic seed-based predictions (no API calls)
  - **LLM** — GPT-4o-mini powered predictions with reasoning and caching
- **Multi-scenario comparison** — Run the same bracket with different strategies and compare results
- **Interactive widgets** — Jupyter dropdowns for exploring groups, head-to-head matchups, and bracket rounds
- **Explainability** — Visual factor breakdowns showing what drives each prediction

---

## Architecture

```
Historical Data (1,664 documents)
    |
[Ingestion] (ingest.py)
    |
[Embeddings] (text-embedding-3-small)
    |
[FAISS Vector Store] (vectorstore.py)
    |
[LangGraph ReAct Agent] (agent.py)
    |--- search_world_cup     -> RAG retrieval
    |--- get_head_to_head     -> Historical comparison
    |--- predict_match        -> LLM prediction chain
    |--- get_team_profile     -> Team info lookup
    |--- generate_bracket     -> Full tournament simulation
```

---

## Enhanced Group-Stage Predictions (o3)

A second, non-agent pipeline predicts all 72 group-stage scorelines with OpenAI `o3`:

1. `src/feature_engine.py` builds a statistical profile for each of the 48 teams from the historical CSVs (recent form, scoring profile, xG efficiency, tournament pedigree, group context) and head-to-head records. Profiles are cached in `data/team_profiles.json`.
2. `src/team_researcher.py` asks `o3` for a scouting report on each team's 2025-26 status (squad, injuries, form), cached per team in `data/team_research_cache/` for 24 hours.
3. `src/enhanced_predict.py` combines both into a prompt per match, caches each answer in `data/prediction_cache/`, and writes `data/enhanced_predictions.json`.

```bash
python -m src.feature_engine            # rebuild team_profiles.json
python -m src.enhanced_predict --test 3 # predict 3 matches
python -m src.enhanced_predict          # all 72 (add --force to ignore caches)
```

Requires `OPENAI_API_KEY`. The research and prediction caches are generated output and are not committed.

---

## Data Sources

| Source | Records | Coverage |
|--------|---------|----------|
| World Cup matches | 964 | 1930-2022 (scores, xG, penalties) |
| World Cup summaries | 22 | Champions, runners-up, top scorers |
| Euro Championships | 153 | 2016, 2020, 2024 match data |
| Euro summaries | 7 | Tournament-level stats |
| Nations League | 356 | 2023, 2025 seasons |
| WC 2026 teams | 48 | Seeds, pots, groups |
| WC 2026 fixtures | 104 | Full schedule with kickoff times |

**Total: 1,664 documents** indexed for retrieval.

---

## Project Structure

```
WCBOT/
├── world_cup_chatbot.ipynb     # Main notebook (run this)
├── src/
│   ├── agent.py                # LangGraph ReAct agent
│   ├── bracket_generator.py    # 104-match bracket simulator
│   ├── chains.py               # RAG + prediction LLM chains
│   ├── enhanced_predict.py     # o3 group-stage predictor (profiles + scouting)
│   ├── feature_engine.py       # Per-team statistical profiles and head-to-head
│   ├── team_researcher.py      # o3 scouting reports per team (cached)
│   ├── ingest.py               # Data ingestion pipeline
│   ├── tools.py                # Agent tools (search, predict, h2h, profile)
│   └── vectorstore.py          # FAISS vector store wrapper
├── data/
│   ├── matches_1930_2022.csv   # Historical WC matches
│   ├── world_cup.csv           # WC tournament summaries
│   ├── euro_summary.csv        # Euro tournament summaries
│   ├── team_profiles.json      # Cached feature_engine output (48 teams)
│   ├── euro/                   # Euro match data (2016-2024)
│   └── nations/                # Nations League (2023-2025)
├── matches.json                # WC 2026 fixtures
├── teams.json                  # 48 qualified teams
├── generate_presentation.py    # Auto-generate PPTX with charts
├── slides_assets/              # Generated chart images
├── requirements.txt            # Python dependencies
└── .env.example                # API key template
```

---

## Quick Start

```bash
# 1. Clone
git clone https://github.com/sinhaarya04/WCBOT.git
cd WCBOT

# 2. Create virtual environment
python -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set up API key
cp .env.example .env
# Edit .env and add your OpenAI API key

# 5. Run the notebook
jupyter notebook world_cup_chatbot.ipynb
```

The FAISS vector index will be built automatically on first run (~2 min). Subsequent runs load from cache.

---

## Bracket Engine

Handles the full FIFA 2026 format:

1. **Group stage** — 12 groups of 4 teams, round-robin (72 matches)
2. **Standings** — FIFA tiebreaker cascade: points > GD > GF > FIFA seed
3. **Third-place qualification** — Top 8 of 12 third-place teams advance
4. **Third-place slot assignment** — Backtracking solver assigns teams to R32 slots per FIFA eligibility constraints
5. **Knockout stage** — R32 (16) > R16 (8) > QF (4) > SF (2) > Third-place match > Final

### Heuristic Prediction

```
Strength = (49 - seed) / 48.0
Expected goals = 0.5 + 2.0 * strength + noise
```

Deterministic, reproducible, no API calls.

### LLM Prediction

Uses GPT-4o-mini with match context from the RAG system. Results are cached to avoid duplicate API calls across the bracket.

---

## Dependencies

- `langchain` / `langchain-openai` / `langchain-community` — LLM framework
- `openai` — API access
- `faiss-cpu` — Vector similarity search
- `pandas` — Data manipulation
- `plotly` — Interactive visualizations
- `jupyter` / `ipywidgets` — Notebook + interactive UI

---

## Evaluation

Tested against 2022 World Cup upsets:

| Match | Prediction | Actual | Result |
|-------|-----------|--------|--------|
| Saudi Arabia vs Argentina | Argentina win | Saudi Arabia win | Wrong |
| Japan vs Germany | Germany win | Japan win | Wrong |
| France vs Morocco | France win | France win | Correct |

**Honest assessment:** The model favors higher-ranked teams and struggles with upsets — a known limitation of seed-based and historical-data-driven approaches.

---

## Presentation

- `WC2026_GenAI_Chatbot_Presentation.pptx` — 12-slide deck
- `presentation_script.md` — 6-minute video script
- `slides_assets/` — Auto-generated charts (architecture, standings, champion path, factor breakdown)
