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
from typing import Optional
from pathlib import Path

import logfire
import pandas as pd

# Allow running as `python scripts/evaluate_ragas.py`: add the project root to
# sys.path so the `utils` package resolves regardless of the working directory.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.config import MISTRAL_API_KEY
from utils.models import ThresholdSet, TestSet
from utils.observability import setup_observability
from utils.rag_chain import RAGChain

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

EVAL_DIR = Path("evaluation")
DEFAULT_TESTSET = EVAL_DIR / "testset.json"
DEFAULT_THRESHOLDS = EVAL_DIR / "thresholds.json"
DEFAULT_JUDGE = "mistral-large-latest"
METRIC_COLUMNS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]

# Categories excluded from the global aggregate but still shown per category.
# out_of_scope holds legitimate refusals, which RAGAS scores answer_relevancy=0
# by construction: averaging them into the headline figure would penalise the
# system for behaving correctly. It is judged on its own row instead.
EXCLUDED_FROM_GLOBAL = ("out_of_scope",)
GLOBAL_ROW_LABEL = "GLOBAL (hors out_of_scope)"


def load_thresholds(path: Path) -> Optional[ThresholdSet]:
    """Load the performance expectations, if the file exists."""
    if not path.exists():
        logger.warning(f"No threshold file at {path}: scores will be reported without PASS/FAIL.")
        return None
    thresholds = ThresholdSet.model_validate_json(path.read_text(encoding="utf-8"))
    logger.info(f"Thresholds loaded: "
                f"{ {name: t.min for name, t in thresholds.global_.items()} }")
    return thresholds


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


def _patch_mistral_token_usage(chat_cls) -> None:
    """Work around a langchain-mistralai 0.2.12 bug that breaks answer_relevancy.

    `_combine_llm_outputs` sums token-usage counters across generations with
    `+=`. The Mistral API returns nested dicts for some counters, so the sum
    raises TypeError as soon as a metric requests several generations.
    answer_relevancy is the only metric that does (strictness=3), so it was the
    only one scoring NaN. Token usage is telemetry: rebuilding it defensively
    (numeric counters only) cannot change any metric score.
    """
    def _combine_llm_outputs(self, llm_outputs):
        overall: dict = {}
        model_name = None
        for output in llm_outputs:
            if not output:
                continue
            model_name = output.get("model_name", model_name)
            for key, value in (output.get("token_usage") or {}).items():
                if isinstance(value, (int, float)):
                    overall[key] = overall.get(key, 0) + value
        return {"token_usage": overall, "model_name": model_name}

    chat_cls._combine_llm_outputs = _combine_llm_outputs


def run_ragas(answers: dict, judge_model: str, metric_names: list[str] | None = None) -> pd.DataFrame:
    """Score all answers with RAGAS metrics judged by a Mistral model.

    metric_names restricts the computation to a subset of METRIC_COLUMNS, which
    keeps a backfill of one missing metric cheap on the free tier (one API pass
    per metric instead of four).
    """
    # Deprecated in ragas 1.0, but the pinned 0.4.3 legacy path is the only one
    # accepting LangChain-wrapped (i.e. non-OpenAI) judges.
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    from langchain_mistralai import ChatMistralAI, MistralAIEmbeddings
    from ragas import EvaluationDataset, RunConfig, SingleTurnSample, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness

    _patch_mistral_token_usage(ChatMistralAI)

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

    available = {
        "faithfulness": faithfulness,
        "answer_relevancy": answer_relevancy,
        "context_precision": context_precision,
        "context_recall": context_recall,
    }
    selected = [available[name] for name in (metric_names or METRIC_COLUMNS)]

    logger.info(f"Running RAGAS ({len(samples)} samples, judge={judge_model}, sequential, "
                f"metrics={[m.name for m in selected]})...")
    with logfire.span("eval.ragas", n_samples=len(samples), judge=judge_model):
        result = evaluate(
            dataset=dataset,
            metrics=selected,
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


def summarize(df: pd.DataFrame, thresholds: Optional[ThresholdSet] = None) -> pd.DataFrame:
    """Mean metric scores per category, plus a global row.

    When thresholds are provided, a PASS/FAIL column is added next to each
    metric so the results are read against an expectation rather than in the
    abstract.
    """
    available = [c for c in METRIC_COLUMNS if c in df.columns]
    summary = df.groupby("category")[available].mean().round(3)
    # Global row averages every category except the excluded ones (still shown above)
    global_rows = df[~df["category"].isin(EXCLUDED_FROM_GLOBAL)]
    summary.loc[GLOBAL_ROW_LABEL] = global_rows[available].mean().round(3)

    if thresholds is None:
        return summary

    for metric in available:
        verdicts = summary[metric].map(lambda score: thresholds.verdict(metric, score))
        summary[f"{metric}_ok"] = verdicts.map({True: "PASS", False: "FAIL"}).fillna("-")
    # Keep each verdict directly next to the score it judges
    ordered = [col for metric in available for col in (metric, f"{metric}_ok")]
    return summary[ordered]


def report_threshold_gaps(summary: pd.DataFrame, thresholds: ThresholdSet) -> None:
    """Log the metrics whose global mean falls below its expected minimum."""
    failures = []
    for metric, threshold in thresholds.global_.items():
        if metric not in summary.columns or GLOBAL_ROW_LABEL not in summary.index:
            continue
        score = summary.loc[GLOBAL_ROW_LABEL, metric]
        if thresholds.verdict(metric, score) is False:
            failures.append(f"{metric}={score:.3f} < {threshold.min}")
    if failures:
        logger.warning(f"Thresholds not met globally: {'; '.join(failures)}")
    else:
        logger.info("All global thresholds met.")


def main() -> int:
    parser = argparse.ArgumentParser(description="RAGAS evaluation of the SportSee RAG assistant")
    parser.add_argument("--testset", type=Path, default=DEFAULT_TESTSET)
    parser.add_argument("--thresholds", type=Path, default=DEFAULT_THRESHOLDS,
                        help="Performance expectations used to mark each metric PASS/FAIL")
    parser.add_argument("--tag", default="v1", help="Run tag used in output file names (v1, v2...)")
    parser.add_argument("--k", type=int, default=5, help="Number of chunks retrieved per question")
    parser.add_argument("--judge-model", default=DEFAULT_JUDGE)
    parser.add_argument("--answers-only", action="store_true",
                        help="Only generate/complete the answers cache, skip RAGAS scoring")
    parser.add_argument("--summarize-only", action="store_true",
                        help="Rebuild the summary from an existing results CSV (no API call). "
                             "Use it after editing the thresholds.")
    parser.add_argument("--no-sql-tool", action="store_true",
                        help="Disable the SQL tool (evaluate the RAG-only v1 system)")
    parser.add_argument("--metrics", default=None,
                        help="Comma-separated subset of metrics to compute "
                             f"({', '.join(METRIC_COLUMNS)}). Newly computed columns are merged "
                             "into an existing results CSV, so a single missing metric can be "
                             "backfilled without recomputing the others.")
    args = parser.parse_args()

    metric_names = None
    if args.metrics:
        metric_names = [m.strip() for m in args.metrics.split(",") if m.strip()]
        unknown = [m for m in metric_names if m not in METRIC_COLUMNS]
        if unknown:
            logger.error(f"Unknown metric(s): {unknown}. Valid: {METRIC_COLUMNS}")
            return 1

    EVAL_DIR.mkdir(exist_ok=True)
    answers_path = EVAL_DIR / f"answers_{args.tag}.json"
    results_path = EVAL_DIR / f"results_{args.tag}.csv"
    summary_path = EVAL_DIR / f"summary_{args.tag}.csv"

    # Rebuilding a summary only reads an existing CSV: no API key needed.
    if args.summarize_only:
        if not results_path.exists():
            logger.error(f"{results_path} not found: run the evaluation first.")
            return 1
        thresholds = load_thresholds(args.thresholds)
        summary = summarize(pd.read_csv(results_path), thresholds)
        summary.to_csv(summary_path)
        logger.info(f"Per-category summary rebuilt from {results_path} -> {summary_path}")
        print(f"\n=== Mean RAGAS scores per category ({args.tag}) ===")
        print(summary.to_markdown())
        if thresholds:
            report_threshold_gaps(summary, thresholds)
        return 0

    if not MISTRAL_API_KEY:
        logger.error("MISTRAL_API_KEY is not set in .env: cannot run the evaluation.")
        return 1

    testset = load_testset(args.testset)
    answers = generate_answers(testset, k=args.k, answers_path=answers_path,
                               enable_sql_tool=not args.no_sql_tool)
    logger.info(f"All {len(answers)} answers available in {answers_path}")
    if args.answers_only:
        return 0

    df = run_ragas(answers, judge_model=args.judge_model, metric_names=metric_names)

    # Backfill mode: merge the freshly computed metric columns into the existing
    # results instead of dropping the metrics already scored in a previous run.
    if metric_names and results_path.exists():
        previous = pd.read_csv(results_path)
        merged = previous.drop(columns=[c for c in metric_names if c in previous.columns])
        merged = merged.merge(df[["id"] + metric_names], on="id", how="left")
        logger.info(f"Merged {metric_names} into the existing {results_path}")
        df = merged

    df.to_csv(results_path, index=False)
    logger.info(f"Per-question results written to {results_path}")

    thresholds = load_thresholds(args.thresholds)
    summary = summarize(df, thresholds)
    summary.to_csv(summary_path)
    logger.info(f"Per-category summary written to {summary_path}")
    print("\n=== Mean RAGAS scores per category ===")
    print(summary.to_markdown())
    if thresholds:
        report_threshold_gaps(summary, thresholds)
    return 0


if __name__ == "__main__":
    sys.exit(main())
