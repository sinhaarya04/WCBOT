"""
LangChain tools for the World Cup GenAI agent.

Tools:
    search_world_cup   -- free-text search over historical World Cup data
    get_head_to_head   -- head-to-head record between two teams
    predict_match      -- structured match prediction for two teams
    get_team_profile   -- tournament history and 2026 group info for a team

All tools require a FAISS vectorstore at construction time. Use the
``create_tools`` factory to build the complete tool list.
"""

from __future__ import annotations

from langchain.tools import BaseTool, tool
from langchain_community.vectorstores import FAISS

from src.chains import build_prediction_chain


def create_tools(vectorstore: FAISS) -> list[BaseTool]:
    """Create and return all agent tools wired to the given vectorstore.

    This factory captures the vectorstore in each tool's closure so the
    agent can call them without managing state.

    Args:
        vectorstore: A FAISS vectorstore containing World Cup documents.

    Returns:
        A list of LangChain BaseTool instances ready for agent use.
    """

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 8},
    )

    prediction_chain = build_prediction_chain()

    # ------------------------------------------------------------------
    # Tool 1 -- general World Cup search
    # ------------------------------------------------------------------

    @tool
    def search_world_cup(query: str) -> str:
        """Search historical World Cup data.

        Use this tool to find information about past FIFA World Cup
        tournaments, matches, scores, teams, players, and statistics.
        Provide a natural-language query describing what you want to
        know (e.g. "Who won the 2014 World Cup final?").
        """
        docs = retriever.invoke(query)
        if not docs:
            return "No relevant World Cup data found for that query."

        results = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("source", "unknown")
            results.append(f"[{i}] (source: {source})\n{doc.page_content}")
        return "\n\n".join(results)

    # ------------------------------------------------------------------
    # Tool 2 -- head-to-head lookup
    # ------------------------------------------------------------------

    @tool
    def get_head_to_head(team_a: str, team_b: str) -> str:
        """Get the head-to-head record between two national teams.

        Use this tool when you need to compare two specific teams'
        history against each other. Provide the full team names
        (e.g. team_a="Brazil", team_b="Germany").
        Returns matches where both teams were involved.
        """
        query = (
            f"Head-to-head matches between {team_a} and {team_b} "
            f"in World Cup and international tournaments"
        )
        docs = retriever.invoke(query)

        team_a_lower = team_a.lower()
        team_b_lower = team_b.lower()

        filtered = [
            doc
            for doc in docs
            if team_a_lower in doc.page_content.lower()
            and team_b_lower in doc.page_content.lower()
        ]

        if not filtered:
            return (
                f"No head-to-head records found between {team_a} and "
                f"{team_b}. They may not have faced each other in the "
                f"indexed data."
            )

        results = []
        for i, doc in enumerate(filtered, 1):
            source = doc.metadata.get("source", "unknown")
            results.append(f"[{i}] (source: {source})\n{doc.page_content}")
        return "\n\n".join(results)

    # ------------------------------------------------------------------
    # Tool 3 -- match prediction
    # ------------------------------------------------------------------

    @tool
    def predict_match(team_a: str, team_b: str) -> str:
        """Predict the outcome of a match between two national teams.

        Use this tool to generate a structured prediction for a
        hypothetical or upcoming match. Provide the full team names
        (e.g. team_a="France", team_b="Argentina").
        Returns a prediction with score, winner, confidence level,
        key factors, and limitations.
        """
        query = (
            f"{team_a} vs {team_b} World Cup history, recent form, "
            f"FIFA ranking, tournament record"
        )
        docs = retriever.invoke(query)

        context_parts = [doc.page_content for doc in docs]
        context = "\n\n".join(context_parts) if context_parts else (
            "No historical context available for these teams."
        )

        result = prediction_chain.invoke(
            {"team_a": team_a, "team_b": team_b, "context": context}
        )
        return result.get("text", str(result))

    # ------------------------------------------------------------------
    # Tool 4 -- team profile
    # ------------------------------------------------------------------

    @tool
    def get_team_profile(team: str) -> str:
        """Get the World Cup and tournament profile for a national team.

        Use this tool to retrieve a team's World Cup history, Euro/Copa
        America results, 2026 World Cup group placement, and general
        tournament track record. Provide the full team name
        (e.g. team="Spain").
        """
        query = (
            f"{team} FIFA World Cup history, tournament record, "
            f"Euro or Copa America results, 2026 World Cup group"
        )
        docs = retriever.invoke(query)

        team_lower = team.lower()

        relevant = [
            doc
            for doc in docs
            if team_lower in doc.page_content.lower()
        ]

        if not relevant:
            relevant = docs

        if not relevant:
            return f"No profile data found for {team}."

        results = []
        for i, doc in enumerate(relevant, 1):
            source = doc.metadata.get("source", "unknown")
            results.append(f"[{i}] (source: {source})\n{doc.page_content}")
        return "\n\n".join(results)

    # ------------------------------------------------------------------

    return [search_world_cup, get_head_to_head, predict_match, get_team_profile]
