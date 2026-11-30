"""문서 로딩과 청킹, 메타데이터·해시 주입."""
import hashlib
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from chatbot.schemas import PolicyMetadata
from shared.core.exceptions import BadRequestException, NotFoundException
from shared.core.logger import get_logger

logger = get_logger(__name__)

# 계층적 구분자. 문단 -> 줄 -> 문장 순으로 먼저 끊는다.
# 글자 수로만 자르면 조항 본문과 단서 조항이 두 청크로 찢어져 문맥이 왜곡된다.
SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def compute_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_document(file_path: str) -> list[Document]:
    path = Path(file_path)
    if not path.exists():
        raise NotFoundException(f"지정한 문서 파일을 찾을 수 없습니다: {file_path}")
    loader = PyPDFLoader(str(path)) if path.suffix.lower() == ".pdf" else TextLoader(str(path), encoding="utf-8")
    return loader.load()


def _splitter(chunk_size: int, chunk_overlap: int) -> RecursiveCharacterTextSplitter:
    if chunk_overlap >= chunk_size:
        raise BadRequestException("chunk_overlap 은 chunk_size 보다 작아야 합니다.")
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, separators=SEPARATORS
    )


def preview_chunking(file_path: str, small_size: int, large_size: int, overlap: int) -> dict:
    """청킹 사이즈에 따른 분할 품질 차이를 비교한다."""
    raw_docs = load_document(file_path)
    # 작은 청크에 큰 overlap 을 그대로 주면 중복이 과해진다. 작은 쪽은 20 으로 제한한다.
    small = _splitter(small_size, min(20, overlap)).split_documents(raw_docs)
    large = _splitter(large_size, overlap).split_documents(raw_docs)

    def summarize(chunks: list[Document], size: int, ov: int) -> dict:
        lens = [len(c.page_content) for c in chunks] or [0]
        return {
            "chunk_size": size, "chunk_overlap": ov, "count": len(chunks),
            "avg_chars": round(sum(lens) / len(lens), 1),
            "sample": chunks[0].page_content if chunks else "",
        }

    return {
        "small_strategy": summarize(small, small_size, min(20, overlap)),
        "large_strategy": summarize(large, large_size, overlap),
    }


def split_and_enrich(
    file_path: str, doc_id: str, department: str, chunk_size: int, chunk_overlap: int
) -> list[Document]:
    """문서를 재귀적으로 청킹하고 표준 메타데이터를 주입한다."""
    raw_docs = load_document(file_path)
    chunks = _splitter(chunk_size, chunk_overlap).split_documents(raw_docs)

    enriched: list[Document] = []
    for idx, chunk in enumerate(chunks):
        text = chunk.page_content.strip()
        if not text:
            continue
        meta = PolicyMetadata(
            doc_id=doc_id,
            department=department,
            page=chunk.metadata.get("page", 0) + 1,
            chunk_index=idx,
            content_hash=compute_sha256(text),
        )
        enriched.append(Document(page_content=text, metadata=meta.model_dump()))
    logger.info("[%s] 청크 %d건 생성", doc_id, len(enriched))
    return enriched
