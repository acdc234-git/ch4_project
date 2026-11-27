"""RAGAS 정량 평가와 회귀 검증.

흐름: 골든 QA -> 모드별 파이프라인 실행(문맥·답변 수집) -> RAGAS 4대 지표
-> 임계치 대조로 실패 원인·처방전 -> 두 모드 비교로 회귀 판정.
"""
import json
from pathlib import Path
from typing import Any

from shared.core.config import get_settings
from shared.core.exceptions import ExternalServiceError, InvalidInputError
from shared.core.logger import get_logger
from shared.core.vector_store import get_embeddings, get_llm
from src.evaluations import ragas_patch
from src.evaluations.schemas import (
    DatasetResponse, Diagnosis, GoldenQAItem, RegressionRequest,
    RegressionResponse, RunRequest, RunResponse, SampleScore,
)
from src.recommend import service as rec

log = get_logger(__name__)
DATA = Path(__file__).resolve().parents[2] / "data" / "golden_qa.json"

METRIC_NAMES = ("context_precision", "context_recall", "faithfulness", "answer_relevancy")

# 임계치와 처방전. 지표마다 원인이 다르므로 처방도 달라야 한다.
RULES: list[tuple[str, str, float, str]] = [
    ("RETRIEVAL_FAILURE", "context_recall", 0.70,
     "1차 검색에서 정답 문서를 아예 못 가져왔다. BM25 가중치를 올리고 "
     "카테고리·예산 Pre-filtering 으로 후보 공간을 좁힐 것."),
    ("RANKING_FAILURE", "context_precision", 0.60,
     "정답은 후보에 있으나 하위 순위로 밀렸다. 2단계 Re-ranking(cross-encoder 또는 "
     "LLM 재정렬)을 붙여 상위로 끌어올릴 것."),
    ("HALLUCINATION", "faithfulness", 0.80,
     "문맥에 없는 내용을 지어냈다. 시스템 프롬프트에 '문맥 밖 금지'를 명시하고 "
     "with_structured_output 스키마로 출력 형식을 제약할 것."),
    ("ANSWER_RELEVANCE_FAILURE", "answer_relevancy", 0.70,
     "검색은 맞았으나 답이 질문을 비껴갔다. Query Rewrite 로 질문 의도를 "
     "명확히 하고 답변 프롬프트에 질문 재진술을 넣을 것."),
]

_ANSWER_PROMPT = """아래 상품 정보만 근거로 질문에 답하십시오.
정보에 없는 내용은 지어내지 말고, 없으면 없다고 하십시오. 2~3문장으로 답하십시오.

상품 정보
{context}

질문: {question}
"""


def load_golden() -> list[GoldenQAItem]:
    if not DATA.exists():
        raise InvalidInputError(f"{DATA.name} 이 없습니다. scripts/generate_data.py 를 먼저 실행하세요.")
    return [GoldenQAItem(**r) for r in json.loads(DATA.read_text(encoding="utf-8"))]


def dataset() -> DatasetResponse:
    items = load_golden()
    counts: dict[str, int] = {}
    for it in items:
        counts[it.query_type] = counts.get(it.query_type, 0) + 1
    return DatasetResponse(total=len(items), by_query_type=counts, items=items)


def _collect(mode: str, top_k: int, limit: int | None) -> list[dict[str, Any]]:
    """모드별로 문맥과 답변을 모은다. 여기가 파이프라인 입출력 수집부다."""
    items = load_golden()[:limit] if limit else load_golden()
    rows = rec._by_id()
    llm = get_llm()
    out = []
    for it in items:
        search_mode = "vector_only" if mode == "vector_only" else "hybrid"
        hits = rec.search(it.question, it.question, search_mode,
                          top_k=top_k, candidate_k=max(top_k * 4, 20))
        ctxs = [rec._page_content(rows[pid]) for pid, *_ in hits if pid in rows]
        answer = ""
        if ctxs:
            try:
                answer = llm.invoke(_ANSWER_PROMPT.format(
                    context="\n".join(f"- {c}" for c in ctxs), question=it.question
                )).content
            except Exception as exc:
                raise ExternalServiceError(f"답변 생성에 실패했습니다: {exc}") from exc
        out.append({
            "item": it, "question": it.question, "answer": answer or "정보를 찾을 수 없습니다.",
            "contexts": ctxs or ["(검색 결과 없음)"], "ground_truth": it.ground_truth,
        })
    return out


def _evaluate_with_ragas(collected: list[dict[str, Any]]) -> list[dict[str, float | None]]:
    """RAGAS 4대 지표를 샘플별로 낸다. 실패해도 평가 전체를 멈추지 않는다."""
    patched = ragas_patch.apply()
    log.info("ragas 패치 적용 여부: %s", patched)

    from datasets import Dataset
    from ragas import evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (answer_relevancy, context_precision,
                               context_recall, faithfulness)

    payload = {
        "question": [c["question"] for c in collected],
        "answer": [c["answer"] for c in collected],
        "contexts": [c["contexts"] for c in collected],
        "ground_truth": [c["ground_truth"] for c in collected],
    }
    metrics = [context_precision, context_recall, faithfulness, answer_relevancy]
    kwargs = dict(
        llm=LangchainLLMWrapper(get_llm()),
        embeddings=LangchainEmbeddingsWrapper(get_embeddings()),
        # 한 샘플이 터져도 NaN 으로 두고 나머지를 계속 평가한다.
        raise_exceptions=False,
    )
    try:
        result = evaluate(Dataset.from_dict(payload), metrics=metrics, **kwargs)
    except (KeyError, ValueError) as exc:
        # ragas 0.2 계열은 컬럼명이 바뀌었다. 한 번 더 시도한다.
        log.warning("레거시 컬럼명 실패(%s). 신규 컬럼명으로 재시도합니다.", exc)
        renamed = {
            "user_input": payload["question"],
            "response": payload["answer"],
            "retrieved_contexts": payload["contexts"],
            "reference": payload["ground_truth"],
        }
        result = evaluate(Dataset.from_dict(renamed), metrics=metrics, **kwargs)

    df = result.to_pandas()
    rows: list[dict[str, float | None]] = []
    for _, r in df.iterrows():
        row: dict[str, float | None] = {}
        for m in METRIC_NAMES:
            v = r.get(m)
            try:
                fv = float(v)
                row[m] = None if fv != fv else round(fv, 4)   # NaN 거르기
            except (TypeError, ValueError):
                row[m] = None
        rows.append(row)
    return rows


def _mean(values: list[float | None]) -> float:
    vals = [v for v in values if v is not None]
    return round(sum(vals) / len(vals), 4) if vals else 0.0


def _diagnose(metrics: dict[str, float]) -> list[Diagnosis]:
    out = []
    for failure, metric, th, presc in RULES:
        v = metrics.get(metric, 0.0)
        if v < th:
            out.append(Diagnosis(failure_type=failure, metric=metric,
                                 value=v, threshold=th, prescription=presc))
    return out


def run(req: RunRequest) -> RunResponse:
    collected = _collect(req.mode, req.top_k, req.limit)
    scores = _evaluate_with_ragas(collected)

    per_sample = []
    for c, sc in zip(collected, scores):
        it: GoldenQAItem = c["item"]
        per_sample.append(SampleScore(
            question_id=it.question_id, query_type=it.query_type, question=it.question,
            answer=c["answer"], retrieved_count=len(c["contexts"]), **sc,
        ))
    metrics = {m: _mean([getattr(s, m) for s in per_sample]) for m in METRIC_NAMES}
    return RunResponse(
        mode=req.mode, samples_evaluated=len(per_sample), metrics=metrics,
        diagnoses=_diagnose(metrics), per_sample=per_sample,
        patch_applied=ragas_patch.apply(),
    )


def regression(req: RegressionRequest) -> RegressionResponse:
    base = run(RunRequest(mode=req.baseline_mode, top_k=req.top_k, limit=req.limit))
    imp = run(RunRequest(mode=req.improved_mode, top_k=req.top_k, limit=req.limit))

    delta = {m: round(imp.metrics[m] - base.metrics[m], 4) for m in METRIC_NAMES}
    mean_delta = round(sum(delta.values()) / len(delta), 4)
    # 평균이 올랐고, 어느 지표도 눈에 띄게 떨어지지 않아야 통과다.
    no_big_drop = all(d >= -0.05 for d in delta.values())
    passed = mean_delta >= req.required_delta and no_big_drop

    changes = ", ".join(f"{m} {delta[m]:+.4f}" for m in METRIC_NAMES)
    return RegressionResponse(
        baseline=base, improved=imp, improvement_delta=delta, mean_delta=mean_delta,
        regression_passed=passed,
        summary=(f"{req.baseline_mode} 대비 {req.improved_mode} 의 지표 변화: {changes}. "
                 f"평균 {mean_delta:+.4f} 이고 하락 폭이 허용 범위 "
                 f"{'안' if no_big_drop else '밖'}이므로 "
                 f"{'통과' if passed else '미통과'}입니다."),
    )
