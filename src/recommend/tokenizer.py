"""복합 모델코드 토크나이저.

문제: 'GRAM-16Z90S-U7G564' 를 공백으로 자르면 토큰이 하나뿐이라
'16Z90S' 로 검색하면 안 걸린다. 반대로 하이픈으로만 자르면
전체 코드를 정확히 입력한 사용자가 손해를 본다.

그래서 **역색인을 계층적으로 만든다.**
  전체 코드   GRAM-16Z90S-U7G564   <- 완전 매칭용
  구간        GRAM / 16Z90S / U7G564
  베이스 분해 16 / Z / 90 / S       <- 부분 매칭용
질문과 문서에 같은 규칙을 적용해야 한다. 한쪽만 쪼개면 여전히 안 맞는다.
"""
import re

# 1) 하이픈으로 이어진 영숫자 덩어리 전체 (GRAM-16Z90S-U7G564)
# 2) 하이픈 없는 단일 코드 (16Z90S, U7G564)
# 1번이 먼저 와야 전체 코드가 통째로 잡힌다. 순서가 바뀌면 앞 조각만 먹는다.
MODEL_CODE = re.compile(
    r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)+"
    r"|[A-Za-z]+[0-9][A-Za-z0-9]*"
    r"|[0-9]+[A-Za-z][A-Za-z0-9]*"
)
ALNUM_RUN = re.compile(r"[A-Za-z]+|[0-9]+")
WORD = re.compile(r"[가-힣]+|[A-Za-z]+|[0-9]+")
STOP = {"추천", "해줘", "주세요", "있나요", "뭐", "좀", "그리고", "제품", "모델", "노트북용"}


def expand_code(code: str) -> list[str]:
    """모델코드 하나를 검색 가능한 토큰들로 펼친다."""
    c = code.lower()
    out = [c]                                   # 전체 코드
    parts = [p for p in c.split("-") if p]
    if len(parts) > 1:
        out += parts                            # 하이픈 구간
    for p in parts:
        runs = ALNUM_RUN.findall(p)
        if len(runs) > 1:
            out += runs                         # 숫자/문자 경계 분해
    return out


def tokenize(text: str) -> list[str]:
    """BM25 입력 토큰. 문서와 질의에 똑같이 쓴다."""
    if not text:
        return []
    tokens: list[str] = []
    # 모델코드를 먼저 뽑아 펼치고, 원문에서 지운 뒤 나머지를 일반 토큰화한다.
    codes = MODEL_CODE.findall(text)
    for c in codes:
        if any(ch.isdigit() for ch in c) and any(ch.isalpha() for ch in c):
            tokens += expand_code(c)
            text = text.replace(c, " ")
    for w in WORD.findall(text.lower()):
        if len(w) >= 2 and w not in STOP:
            tokens.append(w)
    # 중복 제거. 같은 토큰이 여러 번 들어가면 BM25 가 그 문서를 과대평가한다.
    seen: set[str] = set()
    return [t for t in tokens if not (t in seen or seen.add(t))]
