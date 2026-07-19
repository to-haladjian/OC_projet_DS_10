# utils/models.py
"""Pydantic schemas validating every boundary of the RAG pipeline.

Data flow: SourceDocument (extraction) -> Chunk (splitting/indexing)
-> SearchResult (retrieval) -> RAGAnswer (LLM structured output).
TestCase/TestSet validate the RAGAS evaluation dataset.
"""
from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

# Categories used to stratify the evaluation test set
TestCategory = Literal["simple", "complex", "noisy", "numeric", "mixed", "out_of_scope"]


class DocumentMetadata(BaseModel):
    """Metadata attached to an extracted source document."""
    model_config = ConfigDict(extra="allow")  # tolerate extra keys added downstream

    source: str = Field(min_length=1, description="Relative path (and sheet) of the source")
    filename: str = Field(min_length=1)
    category: str = "root"
    full_path: Optional[str] = None
    sheet: Optional[str] = None


class SourceDocument(BaseModel):
    """A parsed source document entering the indexing pipeline."""
    page_content: str = Field(min_length=1, description="Extracted text, must not be empty")
    metadata: DocumentMetadata


class ChunkMetadata(DocumentMetadata):
    """Metadata attached to a chunk after splitting."""
    chunk_id_in_doc: int = Field(ge=0)
    start_index: int = Field(ge=-1, description="Char offset in the source document, -1 if unknown")


class Chunk(BaseModel):
    """A text chunk ready to be embedded and indexed."""
    id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    metadata: ChunkMetadata


class SearchResult(BaseModel):
    """A chunk returned by the vector store for a query."""
    score: float = Field(ge=-100.0, le=100.001, description="Cosine similarity as a percentage")
    raw_score: float = Field(ge=-1.0, le=1.001)
    text: str = Field(min_length=1)
    metadata: ChunkMetadata


class RAGAnswer(BaseModel):
    """Structured LLM output enforced through Pydantic AI."""
    answer: str = Field(min_length=1, description="Answer to the user question, in French")
    sources: List[str] = Field(
        default_factory=list,
        description="Names of the sources actually used to answer (e.g. 'Reddit 1.pdf')",
    )
    grounded: bool = Field(
        description="True if the answer is supported by the provided context, "
                    "False if the context was insufficient",
    )


class TestCase(BaseModel):
    """One evaluation question with its expected answer."""
    id: str = Field(min_length=1)
    question: str = Field(min_length=5)
    ground_truth: str = Field(min_length=1)
    category: TestCategory


class TestSet(BaseModel):
    """The whole evaluation dataset (evaluation/testset.json)."""
    description: str = ""
    cases: List[TestCase] = Field(min_length=1)

    def by_category(self) -> dict:
        """Group cases by category, for the per-category score table."""
        grouped: dict[str, List[TestCase]] = {}
        for case in self.cases:
            grouped.setdefault(case.category, []).append(case)
        return grouped
