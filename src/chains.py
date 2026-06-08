"""
LangChain chains for World Cup Q&A and match prediction.

Uses LCEL (LangChain Expression Language) for the RAG conversational
chain and a simple prompt | llm chain for match predictions.
"""

from __future__ import annotations

from operator import itemgetter
from typing import Any

from langchain_community.vectorstores import FAISS
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_openai import ChatOpenAI

# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

RAG_SYSTEM = """\
You are a World Cup football historian and analyst. Answer the user's
question using ONLY the retrieved context below. Follow these rules
strictly:

1. Base every claim on the retrieved context. Do not invent facts.
2. Cite specific matches, years, scores, and data points whenever possible.
3. If the context does not contain enough information to answer the
   question, say: "I don't have data on that."
4. Keep answers concise but thorough.

Context:
{context}"""

PREDICTION_TEMPLATE = """\
You are a football match prediction analyst specializing in FIFA World Cup
and international tournaments. Given the historical context and the two
teams below, produce a structured prediction.

Team A: {team_a}
Team B: {team_b}

Historical context (head-to-head results, recent form, tournament records):
{context}

Analyze the following factors:
- Head-to-head history between the two teams
- Recent form in the last 2-4 years
- Tournament track record (World Cup and continental championships)
- Current FIFA rankings and overall squad strength

Return your prediction in EXACTLY this format:

predicted_score: <Team A> X - Y <Team B>
winner: <winning team name, or "Draw">
confidence: <low | medium | high>
key_factors:
- <factor 1>
- <factor 2>
- <factor 3>
limitations:
- <limitation 1>
- <limitation 2>

Be honest about uncertainty. If data is thin, set confidence to "low" and
list the gaps under limitations."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _format_docs(docs: list[Document]) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


# ---------------------------------------------------------------------------
# RAG conversational chain
# ---------------------------------------------------------------------------

class RAGChain:
    """Conversational RAG chain with chat history."""

    def __init__(self, vectorstore: FAISS, model: str = "gpt-4o", temperature: float = 0.2):
        self.llm = ChatOpenAI(model=model, temperature=temperature)
        self.retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 6})
        self.history = InMemoryChatMessageHistory()

        # Condense follow-up questions into standalone queries
        self._condense_prompt = ChatPromptTemplate.from_messages([
            ("system",
             "Given the chat history and a follow-up question, rephrase the "
             "follow-up as a standalone question. If it's already standalone, "
             "return it unchanged."),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{question}"),
        ])

        self._answer_prompt = ChatPromptTemplate.from_messages([
            ("system", RAG_SYSTEM),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{question}"),
        ])

    def invoke(self, inputs: dict[str, Any]) -> dict[str, Any]:
        question = inputs["question"]
        history_messages = self.history.messages

        # Step 1: condense question if there's history
        if history_messages:
            condense_chain = self._condense_prompt | self.llm | StrOutputParser()
            standalone = condense_chain.invoke({
                "chat_history": history_messages,
                "question": question,
            })
        else:
            standalone = question

        # Step 2: retrieve docs
        docs = self.retriever.invoke(standalone)
        context = _format_docs(docs)

        # Step 3: answer
        answer_chain = self._answer_prompt | self.llm | StrOutputParser()
        answer = answer_chain.invoke({
            "context": context,
            "chat_history": history_messages,
            "question": question,
        })

        # Step 4: update history
        self.history.add_user_message(question)
        self.history.add_ai_message(answer)

        return {
            "answer": answer,
            "source_documents": docs,
        }


def build_rag_chain(vectorstore: FAISS) -> RAGChain:
    """Build a conversational RAG chain for World Cup Q&A."""
    return RAGChain(vectorstore)


# ---------------------------------------------------------------------------
# Prediction chain
# ---------------------------------------------------------------------------

class PredictionChain:
    """Structured match prediction chain."""

    def __init__(self, model: str = "gpt-4o", temperature: float = 0.4):
        self.llm = ChatOpenAI(model=model, temperature=temperature)
        self.prompt = ChatPromptTemplate.from_messages([
            ("human", PREDICTION_TEMPLATE),
        ])
        self.chain = self.prompt | self.llm | StrOutputParser()

    def invoke(self, inputs: dict[str, Any]) -> dict[str, str]:
        result = self.chain.invoke(inputs)
        return {"text": result}


def build_prediction_chain() -> PredictionChain:
    """Build a chain that predicts the outcome of a match between two teams."""
    return PredictionChain()
