"""Golden QA 구축과 파이프라인 입출력 수집.

평가셋은 korean_products.json 에 **실제로 있는** 상품을 타겟으로 만든다.
없는 상품을 물으면 어느 모드도 못 찾아 두 파이프라인의 차이가 안 드러난다.
"""
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from evaluation.schemas import EvalQAItem, PipelineMode
from recommend.hybrid_rrf import hybrid_search, search_vector_catalog
from shared.core.exceptions import ExternalServiceException, NotFoundException
from shared.core.logger import get_logger
from shared.core.vector_store import get_llm

logger = get_logger(__name__)

PRODUCTS_PATH = "data/korean_products.json"
GOLDEN_PATH = Path("data/golden_qa.json")

# 핀포인트 검색 비교용. 같은 라인업의 파생 모델이 여럿이라
# vector_only 는 설명이 비슷한 엉뚱한 파생 모델을 가져온다.
PINPOINT_CODES = ["16ZD90SP-KR0193", "27UQ850V-KR0002", "TS4-US-AMZ-KR0008"]

ANSWER_PROMPT = """아래 상품 정보만 근거로 질문에 답하십시오.
정보에 없는 내용은 지어내지 말고, 없으면 없다고 하십시오. 2~3문장으로 답하십시오.

상품 정보
{context}

질문: {question}
"""


@lru_cache
def _load_products() -> list[dict[str, Any]]:
    path = Path(PRODUCTS_PATH)
    if not path.exists():
        raise NotFoundException(f"상품 데이터셋을 찾을 수 없습니다: {PRODUCTS_PATH}")
    return json.loads(path.read_text(encoding="utf-8"))


def build_golden_qa() -> list[EvalQAItem]:
    """상품 데이터에서 Golden QA 를 만든다. 정답을 실제 필드에서 가져오므로 틀릴 수 없다."""
    by_code = {p["model_code"]: p for p in _load_products()}
    items: list[EvalQAItem] = []

    for i, code in enumerate(PINPOINT_CODES, 1):
        p = by_code.get(code)
        if not p:
            logger.warning("모델코드 %s 가 데이터셋에 없어 건너뜁니다.", code)
            continue
        items.append(EvalQAItem(
            question_id=f"QA-EK-{i:03d}",
            query_type="exact_keyword",
            question=f"{code} 모델의 상세 스펙과 가격을 알려주세요.",
            ground_truth=f"{p['title']} 의 상세 스펙은 {p['specs']} 이며 가격은 {p['price']:,}원입니다.",
            target_model_codes=[code],
        ))

    laptops = [p for p in _load_products() if p["category"] == "노트북"]
    cheap = min(laptops, key=lambda x: x["price"])
    items += [
        EvalQAItem(
            question_id="QA-SH-001", query_type="single_hop",
            question="도커 컨테이너를 여러 개 띄워도 버티는 램 64GB 노트북을 추천해 주세요.",
            ground_truth="RAM 64GB 를 탑재한 노트북이라면 다중 컨테이너와 IDE 동시 실행에 적합합니다.",
            target_model_codes=[p["model_code"] for p in laptops if "64GB" in p["specs"]][:3],
        ),
        EvalQAItem(
            question_id="QA-SH-002", query_type="single_hop",
            question="노트북 중 가장 저렴한 제품은 얼마인가요?",
            ground_truth=f"노트북 카테고리에서 가장 저렴한 제품은 {cheap['title']} 로 {cheap['price']:,}원입니다.",
            target_model_codes=[cheap["model_code"]],
        ),
        EvalQAItem(
            question_id="QA-SH-003", query_type="single_hop",
            question="KVM 스위치가 내장된 4K 모니터가 있나요?",
            ground_truth="KVM 스위치를 내장한 27인치 4K 모니터 제품이 있습니다.",
            target_model_codes=["27UQ850V-KR0002"],
        ),
        EvalQAItem(
            question_id="QA-MH-001", query_type="multi_hop",
            question="16ZD90SP-KR0193 과 함께 쓸 썬더볼트 독을 추천하고, 둘을 합한 가격을 알려주세요.",
            ground_truth="그램 프로 16(16ZD90SP-KR0193)과 썬더볼트4 독을 함께 구성하면 "
                         "노트북 가격과 독 가격을 합한 금액이 됩니다.",
            target_model_codes=["16ZD90SP-KR0193", "TS4-US-AMZ-KR0008"],
        ),
        EvalQAItem(
            question_id="QA-MH-002", query_type="multi_hop",
            question="16ZD90SP-KR0193 과 16ZD90SP-KR0361 은 무엇이 다른가요?",
            ground_truth="두 제품은 같은 그램 프로 16 라인업의 파생 모델로 스펙 구성과 가격이 다릅니다.",
            target_model_codes=["16ZD90SP-KR0193", "16ZD90SP-KR0361"],
        ),
    ]
    return items


def load_golden_qa(regenerate: bool = False) -> list[EvalQAItem]:
    """파일이 있으면 읽고 없으면 만들어 저장한다. 평가셋이 실행마다 바뀌면 비교가 무의미하다."""
    if GOLDEN_PATH.exists() and not regenerate:
        return [EvalQAItem(**r) for r in json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))]
    items = build_golden_qa()
    GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    GOLDEN_PATH.write_text(
        json.dumps([i.model_dump() for i in items], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info("Golden QA %d건을 생성해 %s 에 저장했습니다.", len(items), GOLDEN_PATH)
    return items


def collect_pipeline_io(mode: PipelineMode, top_k: int, limit: int | None) -> list[dict[str, Any]]:
    """모드별로 contexts 와 answer 를 수집한다. RAGAS 입력이 된다."""
    items = load_golden_qa()[:limit] if limit else load_golden_qa()
    llm = get_llm()
    collected: list[dict[str, Any]] = []

    for it in items:
        if mode == "vector_only":
            docs = search_vector_catalog(it.question, top_k=top_k)
        else:
            fused, _ = hybrid_search(
                keyword_query=it.question, semantic_query=it.question,
                top_k=top_k, candidate_k=max(top_k * 4, 20),
            )
            docs = [d for d, *_ in fused]

        contexts = [d.page_content for d in docs]
        answer = "검색 결과가 없어 답변할 수 없습니다."
        if contexts:
            try:
                answer = llm.invoke(ANSWER_PROMPT.format(
                    context="\n\n".join(contexts), question=it.question
                )).content
            except Exception as exc:
                raise ExternalServiceException(f"답변 생성에 실패했습니다: {exc}") from exc

        collected.append({
            "item": it,
            "question": it.question,
            "answer": answer,
            "contexts": contexts or ["(검색 결과 없음)"],
            "ground_truth": it.ground_truth,
            "retrieved_model_codes": [d.metadata.get("model_code", "") for d in docs],
        })
    return collected
