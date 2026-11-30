"""평가 실행과 두 파이프라인 회귀 비교."""
from evaluation.dataset_builder import collect_pipeline_io, load_golden_qa
from evaluation.failure_analyzer import diagnose
from evaluation.metrics_runner import apply_compat_patch, mean_of, run_ragas
from evaluation.schemas import (
    METRIC_NAMES, DatasetResponse, EvaluationRunRequest, EvaluationRunResponse,
    RegressionRequest, RegressionResponse, SampleEvaluationResult,
)
from shared.core.logger import get_logger

logger = get_logger(__name__)

# 평균이 올라도 특정 지표가 크게 깎였으면 통과시키지 않는다.
# 평균만 보면 한 지표를 희생해 다른 지표로 메운 변경이 통과한다.
MAX_ALLOWED_DROP = 0.05


def get_dataset() -> DatasetResponse:
    items = load_golden_qa()
    counts: dict[str, int] = {}
    for it in items:
        counts[it.query_type] = counts.get(it.query_type, 0) + 1
    return DatasetResponse(total=len(items), by_query_type=counts, items=items)


def run_evaluation(req: EvaluationRunRequest) -> EvaluationRunResponse:
    collected = collect_pipeline_io(req.mode, req.top_k, req.limit)
    scores = run_ragas(collected)

    per_sample = [
        SampleEvaluationResult(
            question_id=c["item"].question_id, query_type=c["item"].query_type,
            question=c["question"], answer=c["answer"],
            retrieved_count=len(c["contexts"]),
            retrieved_model_codes=c["retrieved_model_codes"], **s,
        )
        for c, s in zip(collected, scores)
    ]
    metrics = {m: mean_of([getattr(s, m) for s in per_sample]) for m in METRIC_NAMES}
    logger.info("[%s] 지표: %s", req.mode, metrics)

    return EvaluationRunResponse(
        mode=req.mode, samples_evaluated=len(per_sample), metrics=metrics,
        diagnoses=diagnose(metrics), per_sample=per_sample,
        compat_patch_applied=apply_compat_patch(),
    )


def run_regression(req: RegressionRequest) -> RegressionResponse:
    base = run_evaluation(EvaluationRunRequest(mode=req.baseline_mode, top_k=req.top_k, limit=req.limit))
    imp = run_evaluation(EvaluationRunRequest(mode=req.improved_mode, top_k=req.top_k, limit=req.limit))

    delta = {m: round(imp.metrics[m] - base.metrics[m], 4) for m in METRIC_NAMES}
    mean_delta = round(sum(delta.values()) / len(delta), 4)
    no_big_drop = all(d >= -MAX_ALLOWED_DROP for d in delta.values())
    passed = mean_delta >= req.required_delta and no_big_drop

    changes = ", ".join(f"{m} {delta[m]:+.4f}" for m in METRIC_NAMES)
    return RegressionResponse(
        baseline=base, improved=imp, improvement_delta=delta, mean_delta=mean_delta,
        regression_passed=passed,
        summary=(f"{req.baseline_mode} 대비 {req.improved_mode}: {changes}. "
                 f"평균 {mean_delta:+.4f}, 하락 폭은 허용 범위 "
                 f"{'안' if no_big_drop else '밖'}이므로 {'통과' if passed else '미통과'}."),
    )
