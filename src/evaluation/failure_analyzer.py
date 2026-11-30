"""지표 조합으로 실패 원인을 가르고 처방을 낸다.

점수가 낮다는 것만으로는 고칠 수 없다. 검색이 못 가져온 것인지(Recall),
가져왔는데 순위가 밀린 것인지(Precision), 가져온 걸 안 쓰고 지어낸 것인지
(Faithfulness)를 갈라야 손댈 곳이 정해진다.
"""
from evaluation.schemas import FailureDiagnosis

RULES: list[tuple[str, str, float, str]] = [
    ("RETRIEVAL_FAILURE", "context_recall", 0.70,
     "1차 검색이 정답 문서를 아예 못 가져왔다. BM25 가중치를 올리고 "
     "카테고리·예산 Pre-filtering 으로 후보 공간을 좁힐 것."),
    ("RANKING_FAILURE", "context_precision", 0.60,
     "정답은 후보에 있으나 하위 순위로 밀렸다. 2단계 Re-ranking 을 붙여 "
     "상위로 끌어올릴 것."),
    ("HALLUCINATION", "faithfulness", 0.80,
     "문맥에 없는 내용을 지어냈다. 시스템 프롬프트에 '문맥 밖 금지'를 명시하고 "
     "with_structured_output 스키마로 출력 형식을 제약할 것."),
    ("ANSWER_RELEVANCE_FAILURE", "answer_relevancy", 0.70,
     "검색은 맞았으나 답이 질문을 비껴갔다. Query Rewrite 로 질문 의도를 "
     "명확히 하고 답변 프롬프트에 질문 재진술을 넣을 것."),
]


def diagnose(metrics: dict[str, float]) -> list[FailureDiagnosis]:
    out: list[FailureDiagnosis] = []
    for failure_type, metric, threshold, prescription in RULES:
        value = metrics.get(metric, 0.0)
        if value < threshold:
            out.append(FailureDiagnosis(
                failure_type=failure_type, metric=metric,
                value=value, threshold=threshold, prescription=prescription,
            ))
    return out
