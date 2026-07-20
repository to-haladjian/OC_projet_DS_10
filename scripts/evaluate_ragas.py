# scripts/evaluate_ragas.py
"""RAGAS evaluation harness for the SportSee RAG assistant.

Runs the RAG chain on the business test set (evaluation/testset.json), then
scores the answers with RAGAS metrics (faithfulness, answer relevancy,
context precision, context recall) using a Mistral judge, and produces:

- evaluation/answers_<tag>.json  : raw chain outputs (resumable cache)
- evaluation/results_<tag>.csv   : per-question metric scores
- evaluation/summary_<tag>.csv   : mean scores per test category

Usage:
    python scripts/evaluate_ragas.py                 # tag v1, defaults
    python scripts/evaluate_ragas.py --tag v2 --k 5  # second evaluation round

Free-tier notes: the Mistral "Experiment" plan allows ~1 request/second, so
generation is sequential and RAGAS runs with max_workers=1. A full run takes
several minutes; answers are cached so an interrupted run resumes for free.
"""
import argparse
import json
import logging
import sys
import warnings
from pathlib import Path

import logfire
import pandas as pd

# Allow running as `python scripts/evaluate_ragas.py`: add the project root to
# sys.path so the `utils` package resolves regardless of the working directory.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.config import MISTRAL_API_KEY
from utils.models import TestSet
from utils.observability import setup_observability
from utils.rag_chain import RAGChain

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

EVAL_DIR = Path("evaluation")
DEFAULT_TESTSET = EVAL_DIR / "testset.json"
DEFAULT_JUDGE = "mistral-large-latest"
METRIC_COLUMNS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]


def load_testset(path: Path) -> TestSet:
    """Load and validate the test set with its Pydantic schema."""
    testset = TestSet.model_validate_json(path.read_text(encoding="utf-8"))
    logger.info(f"Test set loaded: {len(testset.cases)} cases, categories: {sorted(testset.by_category())}")
    return testset


def generate_answers(testset: TestSet, k: int, answers_path: Path, enable_sql_tool: bool) -> dict:
    """Run the RAG chain on every test case, reusing cached answers if present."""
    answers: dict = {}
    if answers_path.exists():
        answers = json.loads(answers_path.read_text(encoding="utf-8"))
        logger.info(f"Resuming: {len(answers)} cached answer(s) found in {answers_path}")

    chain = RAGChain(k=k, enable_sql_tool=enable_sql_tool)
    for case in testset.cases:
        if case.id in answers:
            continue
        logger.info(f"[{case.id}] {case.question}")
        try:
            with logfire.span("eval.case", case_id=case.id, category=case.category):
                result = chain.answer(case.question)
        except Exception as e:
            logger.error(f"[{case.id}] chain failed: {e}")
            continue
        answers[case.id] = {
            "question": case.question,
            "category": case.category,
            "ground_truth": case.ground_truth,
            "answer": result.answer.answer,
            "grounded": result.answer.grounded,
            "sources": result.answer.sources,
            "contexts": result.contexts,
        }
        # Persist after every answer so an interrupted run loses nothing
        answers_path.write_text(json.dumps(answers, ensure_ascii=False, indent=2), encoding="utf-8")

    missing = [c.id for c in testset.cases if c.id not in answers]
    if missing:
        raise RuntimeError(f"{len(missing)} case(s) could not be answered: {missing}. Re-run to retry.")
    return answers


def run_ragas(answers: dict, judge_model: str) -> pd.DataFrame:
    """Score all answers with RAGAS metrics judged by a Mistral model."""
    # Deprecated in ragas 1.0, but the pinned 0.4.3 legacy path is the only one
    # accepting LangChain-wrapped (i.e. non-OpenAI) judges.
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    from langchain_mistralai import ChatMistralAI, MistralAIEmbeddings
    from ragas import EvaluationDataset, RunConfig, SingleTurnSample, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness

    judge = LangchainLLMWrapper(ChatMistralAI(model=judge_model, temperature=0, max_retries=8))
    embeddings = LangchainEmbeddingsWrapper(MistralAIEmbeddings(model="mistral-embed", max_retries=8))

    samples = [
        SingleTurnSample(
            user_input=a["question"],
            retrieved_contexts=a["contexts"] or ["(aucun contexte récupéré)"],
            response=a["answer"],
            reference=a["ground_truth"],
        )
        for a in answers.values()
    ]
    dataset = EvaluationDataset(samples=samples)

    logger.info(f"Running RAGAS ({len(samples)} samples, judge={judge_model}, sequential)...")
    with logfire.span("eval.ragas", n_samples=len(samples), judge=judge_model):
        result = evaluate(
            dataset=dataset,
            metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
            llm=judge,
            embeddings=embeddings,
            # Sequential + patient retries: mandatory on the free tier (~1 req/s)
            run_config=RunConfig(max_workers=1, timeout=180, max_retries=10, max_wait=60),
        )

    df = result.to_pandas()
    meta = pd.DataFrame(
        [{"id": cid, "category": a["category"], "grounded": a["grounded"]} for cid, a in answers.items()]
    )
    df = pd.concat([meta.reset_index(drop=True), df.reset_index(drop=True)], axis=1)
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Mean metric scores per category, plus a global row."""
    available = [c for c in METRIC_COLUMNS if c in df.columns]
    summary = df.groupby("category")[available].mean().round(3)
    summary.loc["ALL"] = df[available].mean().round(3)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="RAGAS evaluation of the SportSee RAG assistant")
    parser.add_argument("--testset", type=Path, default=DEFAULT_TESTSET)
    parser.add_argument("--tag", default="v1", help="Run tag used in output file names (v1, v2...)")
    parser.add_argument("--k", type=int, default=5, help="Number of chunks retrieved per question")
    parser.add_argument("--judge-model", default=DEFAULT_JUDGE)
    parser.add_argument("--answers-only", action="store_true",
                        help="Only generate/complete the answers cache, skip RAGAS scoring")
    parser.add_argument("--no-sql-tool", action="store_true",
                        help="Disable the SQL tool (evaluate the RAG-only v1 system)")
    args = parser.parse_args()

    if not MISTRAL_API_KEY:
        logger.error("MISTRAL_API_KEY is not set in .env: cannot run the evaluation.")
        return 1

    EVAL_DIR.mkdir(exist_ok=True)
    answers_path = EVAL_DIR / f"answers_{args.tag}.json"
    results_path = EVAL_DIR / f"results_{args.tag}.csv"
    summary_path = EVAL_DIR / f"summary_{args.tag}.csv"

    testset = load_testset(args.testset)
    answers = generate_answers(testset, k=args.k, answers_path=answers_path,
                               enable_sql_tool=not args.no_sql_tool)
    logger.info(f"All {len(answers)} answers available in {answers_path}")
    if args.answers_only:
        return 0

    df = run_ragas(answers, judge_model=args.judge_model)
    df.to_csv(results_path, index=False)
    logger.info(f"Per-question results written to {results_path}")

    summary = summarize(df)
    summary.to_csv(summary_path)
    logger.info(f"Per-category summary written to {summary_path}")
    print("\n=== Mean RAGAS scores per category ===")
    print(summary.to_markdown())
    return 0


if __name__ == "__main__":
    sys.exit(main())
