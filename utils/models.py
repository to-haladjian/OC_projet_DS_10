# utils/models.py
"""Pydantic schemas validating every boundary of the RAG pipeline.

Data flow: SourceDocument (extraction) -> Chunk (splitting/indexing)
-> SearchResult (retrieval) -> RAGAnswer (LLM structured output).
TestCase/TestSet validate the RAGAS evaluation dataset.
"""
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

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


class PlayerRow(BaseModel):
    """One player row of 'regular NBA.xlsx', validated before SQL insertion.

    Hard rules (row rejected): impossible ranges, made > attempted shots,
    W + L != GP. Soft rules (row kept, anomaly logged) are handled by
    consistency_warnings() — e.g. OREB + DREB != REB, which occurs on ~36%
    of the delivered rows.
    """
    name: str = Field(min_length=2, max_length=80)
    team: str = Field(pattern=r"^[A-Z]{3}$", description="3-letter NBA team code")
    age: int = Field(ge=17, le=50)
    gp: int = Field(ge=1, le=82)
    w: int = Field(ge=0, le=82)
    l: int = Field(ge=0, le=82)
    min_pg: float = Field(ge=0, le=48)
    pts: int = Field(ge=0)
    fgm: int = Field(ge=0)
    fga: int = Field(ge=0)
    fg_pct: float = Field(ge=0, le=100)
    fg3m: int = Field(ge=0)
    fg3a: int = Field(ge=0)
    fg3_pct: float = Field(ge=0, le=100)
    ftm: int = Field(ge=0)
    fta: int = Field(ge=0)
    ft_pct: float = Field(ge=0, le=100)
    oreb: int = Field(ge=0)
    dreb: int = Field(ge=0)
    reb: int = Field(ge=0)
    ast: int = Field(ge=0)
    tov: int = Field(ge=0)
    stl: int = Field(ge=0)
    blk: int = Field(ge=0)
    pf: int = Field(ge=0)
    dd2: int = Field(ge=0)
    td3: int = Field(ge=0)
    plus_minus: float
    offrtg: float = Field(ge=0, le=200)
    defrtg: float = Field(ge=0, le=200)
    netrtg: float = Field(ge=-100, le=100)
    efg_pct: float = Field(ge=0, le=100)
    ts_pct: float = Field(ge=0, le=100)
    usg_pct: float = Field(ge=0, le=100)
    pace: float = Field(ge=0, le=200)
    pie: float = Field(ge=-100, le=100)

    @model_validator(mode="after")
    def check_consistency(self) -> "PlayerRow":
        if self.w + self.l != self.gp:
            raise ValueError(f"W ({self.w}) + L ({self.l}) != GP ({self.gp})")
        if self.fgm > self.fga:
            raise ValueError(f"FGM ({self.fgm}) > FGA ({self.fga})")
        if self.fg3m > self.fg3a:
            raise ValueError(f"3PM ({self.fg3m}) > 3PA ({self.fg3a})")
        if self.ftm > self.fta:
            raise ValueError(f"FTM ({self.ftm}) > FTA ({self.fta})")
        return self

    def consistency_warnings(self) -> List[str]:
        """Non-blocking anomalies, reported but not rejected."""
        warnings = []
        if self.oreb + self.dreb != self.reb:
            warnings.append(f"OREB ({self.oreb}) + DREB ({self.dreb}) != REB ({self.reb})")
        return warnings


class MetricThreshold(BaseModel):
    """Expected minimum for one RAGAS metric, with the reason it was set there."""
    min: float = Field(ge=0.0, le=1.0)
    justification: str = Field(min_length=20, description="Why this value, in business terms")


class CategoryExpectation(BaseModel):
    """Qualitative expectation for one test category (documentary)."""
    comment: str = Field(min_length=10)
    expected_v1: Literal["pass", "fail", "n/a"]
    expected_v2: Literal["pass", "fail", "n/a"]


class ThresholdSet(BaseModel):
    """evaluation/thresholds.json — performance expectations for the assistant."""
    description: str = ""
    global_: Dict[str, MetricThreshold] = Field(alias="global")
    expectations_by_category: Dict[str, CategoryExpectation] = Field(default_factory=dict)

    model_config = ConfigDict(populate_by_name=True)

    def verdict(self, metric: str, score: float) -> Optional[bool]:
        """True/False if the metric has a threshold, None when untracked or NaN.

        The result is cast to a builtin bool: pandas hands over numpy floats,
        and a numpy.bool_ would silently fail an `is False` identity test.
        """
        threshold = self.global_.get(metric)
        if threshold is None or score is None or score != score:  # score != score catches NaN
            return None
        return bool(score >= threshold.min)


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
