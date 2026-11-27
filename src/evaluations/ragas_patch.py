"""RAGAS import 전에 깔아두는 호환성 패치.

langchain-community 버전에 따라 RAGAS 내부가 ChatVertexAI 를 참조하다
ImportError 로 죽는다. 우리는 Vertex 를 안 쓰므로, 참조만 만족시키는
빈 모듈을 미리 sys.modules 에 꽂아 둔다.

반드시 `import ragas` 보다 **먼저** apply() 를 불러야 한다.
"""
import sys
import types

from shared.core.logger import get_logger

log = get_logger(__name__)

_TARGETS = (
    "langchain_community.chat_models.vertexai",
    "langchain_community.llms.vertexai",
    "langchain_community.embeddings.vertexai",
)
_NAMES = {
    "langchain_community.chat_models.vertexai": ["ChatVertexAI"],
    "langchain_community.llms.vertexai": ["VertexAI", "VertexAIModelGarden"],
    "langchain_community.embeddings.vertexai": ["VertexAIEmbeddings"],
}
_applied = False


def apply() -> bool:
    """패치를 걸었으면 True. 이미 정상 import 되면 건드리지 않는다."""
    global _applied
    if _applied:
        return True
    patched = False
    for mod in _TARGETS:
        try:
            __import__(mod)
            continue                      # 멀쩡하면 손대지 않는다
        except Exception:
            pass
        stub = types.ModuleType(mod)
        for name in _NAMES[mod]:
            setattr(stub, name, type(name, (), {}))
        sys.modules[mod] = stub
        patched = True
    if patched:
        log.info("RAGAS 호환성 패치 적용: vertexai 참조를 스텁으로 대체했습니다.")
    _applied = True
    return patched
