# utils/rag_chain.py
"""Headless RAG chain: retrieval + structured generation.

Extracted from scripts/MistralChat.py so the same chain can be driven by the
Streamlit UI, the RAGAS evaluation script, or any batch job. The LLM output
is forced into the RAGAnswer schema through a Pydantic AI agent.
"""
import logging
import time
from typing import List, Optional

import logfire
from pydantic import BaseModel, Field
from pydantic_ai import Agent
from pydantic_ai.messages import ToolReturnPart
from pydantic_ai.models.mistral import MistralModel
from pydantic_ai.providers.mistral import MistralProvider

from .config import MISTRAL_API_KEY, MODEL_NAME, SEARCH_K
from .models import RAGAnswer, SearchResult
from .observability import setup_observability
from .vector_store import VectorStoreManager

logger = logging.getLogger(__name__)

INSTRUCTIONS = """Tu es 'NBA Analyst AI', un assistant expert sur la ligue de basketball NBA
au service des coachs et analystes de SportSee.
Réponds en français, uniquement à partir du CONTEXTE fourni dans le message.
Si le contexte ne permet pas de répondre, dis-le explicitement, mets grounded=false
et ne réponds pas de mémoire. Cite dans 'sources' les documents réellement utilisés."""

SQL_TOOL_INSTRUCTIONS = """

Pour toute question chiffrée (classements, records, comparaisons statistiques,
agrégations sur la saison), appelle l'outil query_stats_database au lieu de te
fier au contexte documentaire. Synthétise ensuite ses résultats en français,
mets grounded=true et ajoute 'base SQL (stats saison 2024-25)' aux sources.
Si l'outil ne peut pas répondre (par exemple données match par match
inexistantes), dis-le explicitement avec grounded=false."""

USER_PROMPT_TEMPLATE = """CONTEXTE:
---
{context_str}
---

QUESTION DU FAN:
{question}"""

NO_CONTEXT_PLACEHOLDER = "Aucune information pertinente trouvée dans la base de connaissances pour cette question."

# Free "Experiment" tier allows ~1 request/second
API_CALL_INTERVAL_S = 1.1


class RAGChainResult(BaseModel):
    """Everything produced for one question: answer + evaluation material."""
    question: str
    answer: RAGAnswer
    contexts: List[str] = Field(
        default_factory=list,
        description="All evidence used to answer (retrieved chunks + tool outputs), for RAGAS",
    )
    retrieved: List[SearchResult] = Field(default_factory=list)
    tool_outputs: List[str] = Field(
        default_factory=list, description="Raw results returned by the agent tools (e.g. SQL rows)"
    )


class RAGChain:
    """Retrieval-augmented generation pipeline over the FAISS vector store."""

    def __init__(
        self,
        vector_store: Optional[VectorStoreManager] = None,
        model_name: str = MODEL_NAME,
        k: int = SEARCH_K,
        enable_sql_tool: bool = True,
    ):
        if not MISTRAL_API_KEY:
            raise ValueError("MISTRAL_API_KEY is not set: the RAG chain cannot call the LLM.")
        setup_observability()
        self.vector_store = vector_store or VectorStoreManager()
        self.k = k
        self.model_name = model_name
        self.enable_sql_tool = enable_sql_tool

        # The SQL tool is optional so the v1 (RAG only) and v2 (RAG + SQL)
        # systems can be evaluated against each other.
        tools = []
        instructions = INSTRUCTIONS
        if enable_sql_tool:
            from utils.sql_tool import query_stats_database
            tools.append(query_stats_database)
            instructions += SQL_TOOL_INSTRUCTIONS

        # Pydantic AI agent: validates/retries until the output matches RAGAnswer
        self.agent = Agent(
            MistralModel(model_name, provider=MistralProvider(api_key=MISTRAL_API_KEY)),
            output_type=RAGAnswer,
            instructions=instructions,
            tools=tools,
            model_settings={"temperature": 0.1},
            retries=2,
        )

    def retrieve(self, question: str) -> List[SearchResult]:
        """Fetch the k most relevant chunks for the question."""
        with logfire.span("rag.retrieve", question=question, k=self.k) as span:
            raw = self.vector_store.search(question, k=self.k)
            results = [SearchResult.model_validate(r) for r in raw]
            span.set_attribute("n_results", len(results))
            span.set_attribute("sources", [r.metadata.source for r in results])
            span.set_attribute("best_score", results[0].score if results else None)
        return results

    @staticmethod
    def format_context(results: List[SearchResult]) -> str:
        """Format retrieved chunks into the context block of the prompt."""
        if not results:
            return NO_CONTEXT_PLACEHOLDER
        return "\n\n---\n\n".join(
            f"Source: {r.metadata.source} (Score: {r.score:.1f}%)\nContenu: {r.text}"
            for r in results
        )

    @staticmethod
    def _tool_outputs(run) -> List[str]:
        """Collect what the tools returned during an agent run.

        Tool results are evidence the agent actually used, so they belong in the
        contexts handed to RAGAS. Without them, an answer computed from the SQL
        database is graded against the vector-store chunks alone and scored as
        unfaithful even when it is exactly right.
        """
        outputs = []
        for message in run.all_messages():
            for part in getattr(message, "parts", []):
                # final_result is the structured-output plumbing, not a tool result
                if isinstance(part, ToolReturnPart) and part.tool_name != "final_result":
                    outputs.append(f"[Outil {part.tool_name}]\n{part.content}")
        return outputs

    def answer(self, question: str) -> RAGChainResult:
        """Run the full chain: retrieve, build the prompt, generate a validated answer."""
        logger.info(f"RAG chain invoked for question: '{question}'")
        with logfire.span("rag.answer", question=question, model=self.model_name) as span:
            retrieved = self.retrieve(question)
            context_str = self.format_context(retrieved)
            prompt = USER_PROMPT_TEMPLATE.format(context_str=context_str, question=question)

            time.sleep(API_CALL_INTERVAL_S)  # respect the free-tier rate limit
            # The agent run itself is traced by logfire.instrument_pydantic_ai()
            run = self.agent.run_sync(prompt)
            answer: RAGAnswer = run.output
            tool_outputs = self._tool_outputs(run)
            span.set_attribute("grounded", answer.grounded)
            span.set_attribute("cited_sources", answer.sources)
            span.set_attribute("n_tool_outputs", len(tool_outputs))
        logger.info(f"Answer generated (grounded={answer.grounded}, {len(retrieved)} chunks, "
                    f"{len(tool_outputs)} tool output(s)).")

        return RAGChainResult(
            question=question,
            answer=answer,
            contexts=[r.text for r in retrieved] + tool_outputs,
            retrieved=retrieved,
            tool_outputs=tool_outputs,
        )
