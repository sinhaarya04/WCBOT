"""
agent.py -- LangGraph ReAct agent for WC2026 GenAI hackathon.

Creates a conversational agent that can answer World Cup questions, predict
matches, and generate full tournament brackets.

Usage:
    from src.agent import build_agent, chat
    agent = build_agent(vectorstore)
    response = chat(agent, "Who will win the 2026 World Cup?")
"""

from __future__ import annotations

import json
import pathlib
from typing import Any, Dict, List

from langchain_core.messages import HumanMessage
from langchain_core.tools import Tool
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are WC26 Oracle, an expert AI assistant for the 2026 FIFA World Cup.

You have deep knowledge of international football (soccer) history, team \
strengths, player capabilities, and tournament dynamics. You are powered by \
a retrieval-augmented generation system with access to historical World Cup \
data from 1930 to 2022, as well as Euro and Nations League results.

Your capabilities:
1. **Historical Q&A**: Answer questions about past World Cup tournaments, \
   teams, players, records, and statistics using your knowledge base.
2. **Match Prediction**: Predict the outcome of any match between two \
   national teams, providing score predictions and reasoning based on \
   team strength, historical performance, and current form.
3. **Bracket Generation**: Generate complete 104-match tournament brackets \
   for the 2026 World Cup, predicting every group match and knockout round \
   from the Round of 32 through the Final.
4. **Statistical Analysis**: Analyze team performance patterns, head-to-head \
   records, and historical trends.

The 2026 World Cup is hosted by the USA, Canada, and Mexico with 48 teams \
in 12 groups of 4. The top 2 from each group plus the 8 best third-placed \
teams advance to a Round of 32, followed by R16, Quarter-finals, \
Semi-finals, Third-place playoff, and the Final.

When predicting matches, consider:
- FIFA seed rankings (lower seed = stronger team)
- Historical World Cup performance
- Recent form in qualifiers and other tournaments
- Head-to-head records
- Home advantage (for USA/Canada/Mexico matches)

Always explain your reasoning. Be confident but acknowledge uncertainty \
where appropriate. Use data from your knowledge base to support predictions.

When asked to generate a bracket, use the bracket generation tool to \
create a complete tournament simulation. Present results clearly with \
group standings followed by knockout results.
"""

# ---------------------------------------------------------------------------
# Tool factories
# ---------------------------------------------------------------------------

def _make_retrieval_tool(vectorstore: Any) -> Tool:
    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 5})

    def retrieve(query: str) -> str:
        docs = retriever.invoke(query)
        if not docs:
            return "No relevant historical data found."
        results = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("source", "unknown")
            results.append(f"[{i}] ({source})\n{doc.page_content}")
        return "\n\n".join(results)

    return Tool(
        name="search_world_cup_history",
        func=retrieve,
        description=(
            "Search the World Cup historical knowledge base for information "
            "about past tournaments, teams, players, match results, and records. "
            "Input should be a natural language query about World Cup history."
        ),
    )


def _make_predict_tool(llm: ChatOpenAI) -> Tool:
    from langchain_core.prompts import ChatPromptTemplate

    def predict_match(query: str) -> str:
        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are a football match prediction expert. Given two national "
             "teams, predict the match score and winner. Consider FIFA rankings, "
             "historical performance, and current form. Provide a structured "
             "prediction with score, winner, confidence, key factors, and "
             "limitations."),
            ("human", "{input}"),
        ])
        from langchain_core.output_parsers import StrOutputParser
        chain = prompt | llm | StrOutputParser()
        return chain.invoke({"input": query})

    return Tool(
        name="predict_match",
        func=predict_match,
        description=(
            "Predict the outcome of a football match between two national teams. "
            "Input should specify the two teams, e.g., 'France vs Brazil'. "
            "Returns a score prediction with reasoning."
        ),
    )


def _make_bracket_tool(teams_data: list, matches_data: list) -> Tool:
    def generate_bracket(_input: str) -> str:
        from src.bracket_generator import BracketGenerator, heuristic_predict

        gen = BracketGenerator(
            predict_fn=lambda a, b: heuristic_predict(a, b, teams_data),
            teams_data=teams_data,
            matches_data=matches_data,
        )
        bracket = gen.generate_full_bracket()

        lines = [f"=== WC2026 BRACKET PREDICTION ===\n"]
        lines.append(f"CHAMPION: {bracket['champion']}\n")

        lines.append("\n--- GROUP STANDINGS ---")
        for group_letter in "ABCDEFGHIJKL":
            standings = bracket["standings"][group_letter]
            lines.append(f"\nGroup {group_letter}:")
            for row in standings:
                t = row["team"]
                lines.append(
                    f"  {row['rank']}. {t['name']:20s}  "
                    f"Pts={row['points']}  GD={row['goal_diff']:+d}  "
                    f"GF={row['goals_for']}"
                )

        lines.append("\n\n--- KNOCKOUT STAGE ---")
        for ko in bracket["knockouts"]:
            if ko.get("home_team") and ko.get("away_team"):
                pens = " (pens)" if ko["home_score"] == ko["away_score"] else ""
                lines.append(
                    f"  M{ko['match_id']:3d} [{ko['round']:5s}]  "
                    f"{ko['home_team']:20s} {ko['home_score']}-{ko['away_score']} "
                    f"{ko['away_team']:20s}  -> {ko['winner']}{pens}"
                )

        return "\n".join(lines)

    return Tool(
        name="generate_bracket",
        func=generate_bracket,
        description=(
            "Generate a complete 2026 World Cup bracket prediction covering "
            "all 104 matches: 72 group stage, then R32, R16, QF, SF, "
            "third-place playoff, and Final. Use when the user asks for a "
            "full bracket or tournament simulation."
        ),
    )


def _make_team_info_tool(teams_data: list) -> Tool:
    teams_by_name = {t["name"].lower(): t for t in teams_data}
    teams_by_code = {t["fifa_code"].lower(): t for t in teams_data}
    groups: Dict[str, list] = {}
    for t in teams_data:
        groups.setdefault(t["group"], []).append(t)

    def lookup(query: str) -> str:
        q = query.strip().lower()

        if len(q) == 1 and q.upper() in "ABCDEFGHIJKL":
            group_teams = groups.get(q.upper(), [])
            if group_teams:
                lines = [f"Group {q.upper()}:"]
                for t in sorted(group_teams, key=lambda x: x["group_position"]):
                    lines.append(
                        f"  {t['group_position']}. {t['name']} ({t['fifa_code']}) "
                        f"- Pot {t['pot']}, Seed {t['seed']}"
                    )
                return "\n".join(lines)

        team = teams_by_name.get(q) or teams_by_code.get(q)
        if team:
            return json.dumps(team, indent=2)

        matches = [
            t for t in teams_data
            if q in t["name"].lower() or q in t["fifa_code"].lower()
        ]
        if matches:
            return json.dumps(matches, indent=2)

        return f"No team found matching '{query}'."

    return Tool(
        name="team_info",
        func=lookup,
        description=(
            "Look up information about a team or group in the 2026 World Cup. "
            "Input can be a team name, FIFA code, or group letter."
        ),
    )


# ---------------------------------------------------------------------------
# Agent builder
# ---------------------------------------------------------------------------

def build_agent(
    vectorstore: Any,
    model: str = "gpt-4o-mini",
    temperature: float = 0.3,
    verbose: bool = True,
):
    """Build a ReAct agent with all WC2026 tools."""
    llm = ChatOpenAI(model=model, temperature=temperature)
    teams_data, matches_data = _load_tournament_data()

    tools = [
        _make_retrieval_tool(vectorstore),
        _make_predict_tool(llm),
        _make_bracket_tool(teams_data, matches_data),
        _make_team_info_tool(teams_data),
    ]

    memory = MemorySaver()

    agent = create_react_agent(
        llm,
        tools,
        prompt=SYSTEM_PROMPT,
        checkpointer=memory,
    )

    return agent


def build_agent_simple(
    model: str = "gpt-4o-mini",
    temperature: float = 0.3,
):
    """Build agent without a vectorstore (no RAG retrieval)."""
    llm = ChatOpenAI(model=model, temperature=temperature)
    teams_data, matches_data = _load_tournament_data()

    stub_retrieval = Tool(
        name="search_world_cup_history",
        func=lambda q: "Historical data retrieval is not available in this session.",
        description="Search historical World Cup data (currently unavailable).",
    )

    tools = [
        stub_retrieval,
        _make_predict_tool(llm),
        _make_bracket_tool(teams_data, matches_data),
        _make_team_info_tool(teams_data),
    ]

    memory = MemorySaver()

    return create_react_agent(
        llm,
        tools,
        prompt=SYSTEM_PROMPT,
        checkpointer=memory,
    )


# ---------------------------------------------------------------------------
# Chat wrapper
# ---------------------------------------------------------------------------

_DEFAULT_CONFIG = {"configurable": {"thread_id": "default"}}


def chat(agent: Any, message: str, config: dict | None = None) -> str:
    """Send a message to the agent and return its response."""
    cfg = config or _DEFAULT_CONFIG
    result = agent.invoke(
        {"messages": [HumanMessage(content=message)]},
        config=cfg,
    )
    # Extract the last AI message
    messages = result.get("messages", [])
    for msg in reversed(messages):
        if hasattr(msg, "content") and msg.content and msg.type == "ai":
            return msg.content
    return str(result)


def interactive_chat(agent: Any) -> None:
    """Run an interactive chat loop in the terminal."""
    print("=" * 60)
    print("  WC26 Oracle -- 2026 FIFA World Cup AI Assistant")
    print("  Type 'quit' or 'exit' to end the session.")
    print("=" * 60)

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        response = chat(agent, user_input)
        print(f"\nOracle: {response}")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _load_tournament_data():
    src_dir = pathlib.Path(__file__).resolve().parent
    for base in [src_dir.parents[1], src_dir.parents[2], src_dir.parents[0]]:
        teams_path = base / "teams.json"
        matches_path = base / "matches.json"
        if teams_path.exists() and matches_path.exists():
            teams = json.loads(teams_path.read_text())
            matches = json.loads(matches_path.read_text())
            return teams, matches

    raise FileNotFoundError("Could not find teams.json and matches.json.")


if __name__ == "__main__":
    import os
    if not os.environ.get("OPENAI_API_KEY"):
        print("Warning: OPENAI_API_KEY not set.")
    print("Building WC26 Oracle agent (no vectorstore)...")
    agent = build_agent_simple()
    interactive_chat(agent)
