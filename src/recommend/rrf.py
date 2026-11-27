"""가중 Reciprocal Rank Fusion.

    score(d) = Σ  w_i / (k + rank_i(d))

점수가 아니라 순위를 쓰는 이유: BM25 점수는 상한이 없고 코사인 유사도는 0~1 이라
그냥 더하면 BM25 가 압도한다. RRF 는 정규화 가정 없이 합칠 수 있다.

대신 순위만 쓰면 **검색기의 품질 차이까지 버린다.** 한쪽이 확실히 강하면
가중치로 되돌려 줘야 한다. 그래서 w 를 인자로 뺐다.
"""
from collections.abc import Sequence


def rrf(
    ranked_lists: Sequence[Sequence[str]],
    weights: Sequence[float] | None = None,
    k: int = 60,
    top_n: int = 10,
) -> list[tuple[str, float]]:
    w = list(weights) if weights else [1.0] * len(ranked_lists)
    if len(w) != len(ranked_lists):
        raise ValueError("weights 길이가 ranked_lists 와 다릅니다.")
    scores: dict[str, float] = {}
    for lst, wi in zip(ranked_lists, w):
        for rank, key in enumerate(lst, 1):
            scores[key] = scores.get(key, 0.0) + wi / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_n]
