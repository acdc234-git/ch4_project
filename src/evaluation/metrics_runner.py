"""RAGAS 4대 지표 측정.

LangchainLLMWrapper / LangchainEmbeddingsWrapper 로 우리 팩토리의 모델을 꽂는다.
RAGAS 가 자체 기본 모델을 쓰지 않게 해야 평가 비용과 결과가 통제된다.
"""
import sys
import types
from typing import Any

from evaluation.schemas import METRIC_NAMES
from shared.core.exceptions import ExternalServiceException
from shared.core.logger import get_logger
from shared.core.config import settings
from shared.core.vector_store import get_embeddings, get_llm

logger = get_logger(__name__)

# langchain-community 버전에 따라 RAGAS 내부가 ChatVertexAI 를 참조하다 죽는다.
# 우리는 Vertex 를 안 쓰므로 참조만 만족시키는 빈 모듈을 미리 꽂아 둔다.
_VERTEX_TARGETS = {
    "langchain_community.chat_models.vertexai": ["ChatVertexAI"],
    "langchain_community.llms.vertexai": ["VertexAI", "VertexAIModelGarden"],
    "langchain_community.embeddings.vertexai": ["VertexAIEmbeddings"],
}
_patch_done = False
_patch_applied = False


def apply_compat_patch() -> bool:
    """import ragas 보다 **먼저** 불러야 한다. 패치를 걸었으면 True."""
    global _patch_done, _patch_applied
    if _patch_done:
        return _patch_applied
    for mod, names in _VERTEX_TARGETS.items():
        try:
            __import__(mod)
            continue                      # 멀쩡하면 손대지 않는다
        except Exception:
            pass
        stub = types.ModuleType(mod)
        for n in names:
            setattr(stub, n, type(n, (), {}))
        sys.modules[mod] = stub
        _patch_applied = True
    if _patch_applied:
        logger.info("RAGAS 호환성 패치: vertexai 참조를 스텁으로 대체했습니다.")
    _patch_done = True
    return _patch_applied


def run_ragas(collected: list[dict[str, Any]]) -> list[dict[str, float | None]]:
    """샘플별 4대 지표. 한 샘플이 터져도 전체를 멈추지 않는다.

    RAGAS 쪽에서 나는 오류는 전부 ExternalServiceException 으로 바꿔 올린다.
    그냥 두면 500 '서버 내부 오류' 로만 보여서 무엇이 틀렸는지 알 수 없다.
    """
    try:
        return _run_ragas_inner(collected)
    except ExternalServiceException:
        raise
    except Exception as exc:
        raise ExternalServiceException(f"RAGAS 평가 실패: {type(exc).__name__}: {exc}") from exc


def _run_ragas_inner(collected: list[dict[str, Any]]) -> list[dict[str, float | None]]:
    apply_compat_patch()

    from datasets import Dataset
    from ragas import evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (answer_relevancy, context_precision,
                               context_recall, faithfulness)

    # reasoning 계열 모델(gpt-5/6, o1/o3/o4)은 temperature 를 1 이외로 받지 않는다.
    # RAGAS 는 기본으로 1e-8(단일 생성)이나 0.3(다중 생성)을 넣어 400 이 나고,
    # raise_exceptions=False 때문에 조용히 전 지표가 NaN 이 된다.
    # LangchainLLMWrapper 는 이 버전에서 deprecated 프록시라 상속할 수 없다.
    # 만들어진 인스턴스의 메서드만 덮어쓴다.
    llm_wrapper = LangchainLLMWrapper(get_llm())
    if settings.LLM_MODEL.lower().startswith(("gpt-5", "gpt-6", "o1", "o3", "o4")):
        try:
            llm_wrapper.get_temperature = lambda n: 1.0
            logger.info("reasoning 모델이라 평가용 temperature 를 1 로 고정합니다.")
        except Exception as exc:
            logger.warning("temperature 고정 실패(계속 진행): %s", exc)

    payload = {
        "question": [c["question"] for c in collected],
        "answer": [c["answer"] for c in collected],
        "contexts": [c["contexts"] for c in collected],
        "ground_truth": [c["ground_truth"] for c in collected],
    }
    kwargs = {
        "metrics": [context_precision, context_recall, faithfulness, answer_relevancy],
        "llm": llm_wrapper,
        "embeddings": LangchainEmbeddingsWrapper(get_embeddings()),
        # 한 샘플이 터져도 NaN 으로 두고 나머지를 계속 평가한다.
        "raise_exceptions": False,
    }
    try:
        result = evaluate(Dataset.from_dict(payload), **kwargs)
    except (KeyError, ValueError) as exc:
        # ragas 0.2 계열은 컬럼명이 바뀌었다. 한 번 더 시도한다.
        logger.warning("레거시 컬럼명 실패(%s). 신규 컬럼명으로 재시도합니다.", exc)
        renamed = {
            "user_input": payload["question"], "response": payload["answer"],
            "retrieved_contexts": payload["contexts"], "reference": payload["ground_truth"],
        }
        try:
            result = evaluate(Dataset.from_dict(renamed), **kwargs)
        except Exception as exc2:
            raise ExternalServiceException(f"RAGAS 평가에 실패했습니다: {exc2}") from exc2

    df = result.to_pandas()
    rows: list[dict[str, float | None]] = []
    for _, r in df.iterrows():
        row: dict[str, float | None] = {}
        for m in METRIC_NAMES:
            try:
                v = float(r.get(m))
                row[m] = None if v != v else round(v, 4)   # NaN 은 None 으로
            except (TypeError, ValueError):
                row[m] = None
        rows.append(row)
    return rows


def mean_of(values: list[float | None]) -> float:
    """NaN(None)은 평균에서 뺀다. 0 으로 치면 실패한 샘플이 점수를 끌어내린다."""
    vals = [v for v in values if v is not None]
    return round(sum(vals) / len(vals), 4) if vals else 0.0
