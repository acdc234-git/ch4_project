# RAG 통합 시스템 구축 및 정량 평가

FastAPI · LangChain · PGVector 기반 RAG 실습 과제.

| 과제 | 내용 | 엔드포인트 |
| --- | --- | --- |
| 공통 | 인프라·애플리케이션 뼈대 | `GET /health` (+ 팩토리 · `APIResponse[T]` · 3단계 예외 처리기 · lifespan) |
| 실습 1 | 사내 규정 챗봇 | `POST /v1/chatbot/chunks/preview` · `/documents/index` · `/ask` |
| 실습 2 | 하이브리드 상품 추천 | `POST /v1/recommend/catalog/sync` · `/search/hybrid` · `/personalized` |
| 실습 3 | RAGAS 평가·회귀 검증 | `GET /v1/evaluations/dataset` · `POST /run` · `/regression` |

---

## 실행 순서

### 1. 설치

```bash
uv venv && uv sync
```

uv 없이 쓰려면:

```bash
python -m venv .venv && .venv\Scripts\activate
pip install fastapi "uvicorn[standard]" pydantic python-dotenv langchain langchain-core \
            langchain-openai langchain-community langchain-text-splitters langchain-postgres \
            "psycopg[binary]" pypdf rank-bm25 ragas datasets pandas
```

### 2. 환경 변수

```bash
cp .env.example .env
```

`OPENAI_API_KEY` 와 `DATABASE_URL` 을 채운다. **`.env` 는 커밋하지 않는다.**

### 3. 데이터베이스

```sql
CREATE EXTENSION IF NOT EXISTS vector;
```

### 4. 서버 기동

```bash
uvicorn main:app --app-dir src --reload
```

> `--app-dir src` 가 필요하다. 패키지 루트가 `src/` 이므로 `shared.core`, `chatbot` 처럼
> 바로 임포트한다. 데이터는 상대경로(`data/...`)로 읽으므로 **프로젝트 루트에서** 실행한다.

문서: http://localhost:8000/docs

### 5. 호출 순서

```bash
# 실습 1
curl -X POST localhost:8000/v1/chatbot/chunks/preview -H "Content-Type: application/json" -d "{}"
curl -X POST localhost:8000/v1/chatbot/documents/index -H "Content-Type: application/json" -d "{}"
curl -X POST localhost:8000/v1/chatbot/documents/index -H "Content-Type: application/json" -d "{}"   # 2회차: skipped_chunks 확인
curl -X POST localhost:8000/v1/chatbot/ask -H "Content-Type: application/json" -d "{}"

# 실습 2
curl -X POST localhost:8000/v1/recommend/catalog/sync -H "Content-Type: application/json" -d "{}"
curl -X POST localhost:8000/v1/recommend/catalog/sync -H "Content-Type: application/json" -d "{}"    # 2회차: 1,000건 스킵
curl -X POST localhost:8000/v1/recommend/search/hybrid -H "Content-Type: application/json" -d "{}"
curl -X POST localhost:8000/v1/recommend/personalized -H "Content-Type: application/json" -d "{}"

# 실습 3
curl localhost:8000/v1/evaluations/dataset
curl -X POST localhost:8000/v1/evaluations/run -H "Content-Type: application/json" -d "{\"mode\":\"vector_only\",\"limit\":3}"
curl -X POST localhost:8000/v1/evaluations/regression -H "Content-Type: application/json" -d "{\"limit\":3}"
```

모든 요청 본문은 비워도 된다. DTO 에 과제 명세의 기본값이 들어 있다.

---

## 공통 — 인프라 뼈대

### 추상 인터페이스 기반 팩토리 (`src/shared/core/vector_store.py`)

반환 타입이 전부 추상 타입이다. 호출부 어디에도 `ChatOpenAI` 나 `PGVector` 가 없다.

| 함수 | 반환 타입 |
| --- | --- |
| `get_llm()` | `BaseChatModel` |
| `get_embeddings()` | `Embeddings` |
| `get_vector_store(name)` | `VectorStore` — 코사인 거리, `use_jsonb=True` |
| `get_raw_db_connection()` | `DBConnection` (Protocol) |

`use_jsonb=True` 가 중요하다. 메타데이터가 JSONB 로 저장돼야 `category $eq`,
`price $lte` Pre-filtering 이 DB 쪽에서 걸린다.

### 제네릭 표준 응답

```json
{ "success": true,  "data": { ... }, "error": null }
{ "success": false, "data": null, "error": { "code": "...", "message": "...", "errors": {...} } }
```

### 3단계 전역 예외 처리기

| 단계 | 대상 | 상태 코드 |
| --- | --- | --- |
| 1 | `SharedException` (비즈니스) | 예외가 정한 값 — 400 / 404 / 502 / 503 |
| 2 | `RequestValidationError` | 422 — `loc` 튜플을 필드 경로로 정제해 `errors` 에 담음 |
| 3 | `Exception` (미처리) | 500 — 내부 메시지는 감추고 스택은 로그에만 |

### lifespan

기동 시 필수 데이터 파일을 확인하고, 컬렉션을 열고, Golden QA 를 준비한다.
DB 가 없어도 기동 자체는 막지 않는다 — `/chunks/preview` 는 DB 없이 동작한다.

**캡처 — 서버 기동 로그 (lifespan 초기화)**

![기동 로그](docs/images/01-lifespan-startup.png)

데이터 파일 확인 → 컬렉션 2개 준비 → Golden QA 8건 생성까지 기동 시점에 끝난다.

**캡처 — 검증 실패(422) 와 `APIResponse.fail` 포맷**

`top_k: 99` 는 `le=10` 제약을 넘는다.

![422 검증 실패](docs/images/02-validation-422.png)

`RequestValidationError` 가 `errors` 안에 **필드 단위**로 정제돼 들어간다
(`"top_k": "Input should be less than or equal to 10"`). 성공 응답과 같은 봉투를 쓴다.

---

## 실습 1 — 사내 규정 챗봇

### 청킹 전략 비교 (`chunker.py`)

계층적 구분자 `["\n\n", "\n", ". ", " ", ""]` 로 문단 → 줄 → 문장 순으로 끊는다.
글자 수로만 자르면 조항 본문과 단서 조항이 두 청크로 찢어져 문맥이 왜곡된다.

`hr_policy.txt` 기준: **100자 → 2청크(평균 56자)**, **500자 → 1청크(평균 114자)**.
너무 작으면 근거가 부족하고 너무 크면 여러 조항이 섞여 임베딩 초점이 흐려진다.
규정 문서는 400~600자가 균형점이다.

### SHA-256 증분 인덱싱 (`indexer.py`)

- 청크 본문의 SHA-256 을 메타데이터에 넣고, 적재 전 `_fetch_existing_hashes(doc_id)` 로
  기저장 해시를 조회해 **변경분만** 임베딩한다.
- 커스텀 ID `{doc_id}_{chunk_index}_{content_hash[:8]}` — 중복 적재 시
  `top_k=4` 가 똑같은 청크로 채워져 실질적으로 1개만 참조하게 되는 문제를 ID 수준에서 막는다.

### 부서 필터링 + 출처 기반 답변 (`retriever.py`, `generator.py`)

- 임베딩은 "인사팀 문서인지 보안팀 문서인지" 같은 범주 구분에 약하다.
  `department` 를 JSONB `$eq` 로 분리해 검색 전에 후보를 제한한다.
- `score_threshold` 미만은 문맥에 넣지 않는다.
- `with_structured_output(CitedAnswerOutput)` 으로 `answer` / `cited_numbers` 를 강제.
- **인용 역매핑**: 검색된 문서를 전부 출처로 내보내지 않는다. LLM 이 실제로 인용한
  번호에 해당하는 문서만 `sources` 에 담는다. 근거가 없으면 고정 문구와 빈 배열.

**캡처 — SHA-256 증분 인덱싱**

1회차: 청크 1건을 새로 적재한다.

![증분 적재 1회차](docs/images/03-index-first.png)

같은 요청을 한 번 더 보내면 해시가 같아 **임베딩을 호출하지 않고 건너뛴다.**

![증분 적재 2회차](docs/images/04-index-second-skipped.png)

`inserted_chunks: 0`, `skipped_chunks: 1` — `_fetch_existing_hashes()` 가 동작한다는 증거다.

**캡처 — 청킹 전략 비교**

![청킹 비교](docs/images/06-chunks-preview.jpg)

같은 문서를 100자로 자르면 2청크(평균 56자), 500자로 자르면 1청크(평균 114자)다.

**캡처 — 부서 필터 + 인용 역매핑**

![챗봇 질의응답](docs/images/09-chatbot-ask.jpg)

`department: "인사팀"` 으로 후보를 좁히고 임계치를 넘은 1건만 문맥에 넣었다.
답변 끝에 `[1]` 이 붙고 `sources` 에는 그 번호에 해당하는 문서만 들어간다.
검색된 문서를 전부 출처로 내보내지 않는다는 뜻이다.

---

## 실습 2 — 하이브리드 상품 추천

### 배치 증분 적재 (`catalog_loader.py`)

1,000건을 100건씩 나눈다. 한 번에 보내면 임베딩 API 요청당 토큰 한도나 타임아웃에 걸린다.
배치로 끊으면 중간에 끊겨도 `_fetch_existing_product_ids()` 로 이어서 적재할 수 있다.

본문(`page_content`)과 메타데이터를 이원화한다. 정형 스펙·설명·리뷰를 한 본문에 묶어야
BM25 는 `16ZD90SP-KR0193`, `RTX4070` 토큰을 때리고 벡터는 "백팩에 넣고 다니기 편한"
맥락을 동시에 잡는다. 반면 임베딩은 "180만원 이하" 같은 대소 비교를 못 하므로
`price` 와 `category` 는 정형 메타데이터로 뺀다.

### 모델코드 토크나이저 (`bm25_retriever.py`)

```
16ZD90SP-KR0193  ->  ['16zd90sp-kr0193', '16zd90sp', 'kr0193']
```

전체 코드와 베이스 모델명을 **둘 다** 토큰으로 넣는다. 통째로만 두면 `16ZD90SP` 검색이
안 걸리고, 조각으로만 두면 전체 코드를 정확히 친 사용자가 손해를 본다.
질의와 문서에 같은 함수를 쓴다 — 한쪽만 쪼개면 여전히 안 맞는다.

### 가중 RRF (`hybrid_rrf.py`)

```
score(d) = Σ  w_i / (k + rank_i(d))        k = 60
```

BM25 점수는 상한이 없고 코사인 유사도는 0~1 이라 단순 합산하면 BM25 가 압도한다.
RRF 는 정규화 가정 없이 합칠 수 있다. 대신 순위만 쓰면 검색기의 품질 차이까지
버리므로 `bm25_weight` / `vector_weight` 로 되돌린다.

Pre-filtering 은 검색 **전에** 건다. 사후로 하면 Top-K 가 예산 초과 상품으로 채워진 뒤
걸러져 결과가 비어 버린다.

### 이원화 Query Rewrite + Re-ranking (`query_rewriter.py`, `reranker.py`)

1. 활동 로그와 현재 요청에서 `keyword_query`(모델코드·스펙 나열) / `semantic_query`
   (용도 서술) / `intent_summary` 를 뽑는다. 한 문장으로 두 검색기를 동시에 만족시킬 수 없다.
2. 하이브리드로 후보를 모으고,
3. 같은 라인업의 파생 모델(`16ZD90SP-KR0193` vs `-KR0361`)을 요구조건과 하나씩 대조해 재정렬한다.
4. `compressed_spec`(홍보 문구 없는 1문장)과 활동 이력에 연결한 `recommend_reason` 을 반환한다.
   범위를 벗어난 `doc_index` 는 버린다 — 엉뚱한 상품이 추천되는 것을 막는다.

**캡처 — 배치 증분 적재 (재호출)**

![카탈로그 증분 적재](docs/images/07-catalog-sync-skipped.jpg)

이미 1,000건이 적재된 상태에서 다시 호출하면 `newly_inserted_count: 0`,
`skipped_existing_count: 1000` 이다. 임베딩 API 를 한 번도 부르지 않는다.

**캡처 — 하이브리드 검색: 모델코드 핀포인트**

![하이브리드 검색](docs/images/08-search-hybrid.jpg)

`16ZD90SP-KR0193` 으로 검색한 결과다. 상위 5개가 모두 같은 그램 프로 16 라인업의
파생 모델인데, **요청한 모델이 정확히 1위**다.

```
1위  16ZD90SP-KR0193   bm25_rank 1   vector_rank 4
2위  16ZD90SP-KR0913   bm25_rank 4   vector_rank 1
```

벡터 단독이었다면 `KR0913` 이 1위였다. 설명이 거의 같은 파생 모델들이라 임베딩으로는
구분이 안 되기 때문이다. BM25 가 모델코드 토큰을 정확히 때려 1위로 끌어올렸고,
가중 RRF(`bm25_weight 0.6`)가 그 순위를 지켰다. 하이브리드를 쓰는 이유가 이 한 줄에 있다.

**캡처 — 활동 로그 기반 개인화 추천**

![개인화 추천](docs/images/10-personalized.jpg)

질의가 둘로 갈린 것이 그대로 보인다.

```
keyword_query   16ZD90SP-KR0193 GU605MV-KR0057 LG전자 그램 프로 16 ... RTX 4070 64GB 램
semantic_query  외부 미팅과 출장이 잦아 백팩에 넣고 다니기 편하면서도 도커 컨테이너
                여러 개와 로컬 LLM을 원활하게 실행할 수 있는 노트북을 ...
```

앞은 BM25 가 때릴 토큰 나열, 뒤는 벡터가 읽을 서술형 문장이다. 하나로는 둘 다 못 만족시킨다.
후보 39건을 재정렬한 1위는 고객이 실제로 조회했던 `16ZD90SP-KR0193` 이고,
추천 사유도 활동 이력(무게·도커·로컬 LLM)과 연결돼 나온다.

---

## 실습 3 — RAGAS 정량 평가 및 회귀 검증

### Golden QA (`dataset_builder.py`)

`korean_products.json` 에 **실제로 있는** 상품에서 정답을 뽑아 만든다.
없는 상품을 물으면 어느 모드도 못 찾아 두 파이프라인의 차이가 안 드러난다.

```
exact_keyword 3건   16ZD90SP-KR0193 / 27UQ850V-KR0002 / TS4-US-AMZ-KR0008
single_hop    3건
multi_hop     2건
```

**왜 `vector_only` 는 실패하고 `hybrid_rerank` 는 높은가**:
데이터셋에는 `16ZD90SP-KR0193`, `-KR0361`, `-KR0393` 처럼 설명이 거의 같은 파생 모델이 있다.
벡터만 쓰면 임베딩 유사도가 모두 비슷해 엉뚱한 파생 모델을 가져오고 Context Recall 이 급락한다.
BM25 가 붙으면 해당 토큰을 정확히 1위로 끌어올린다.

### 4대 지표 (`metrics_runner.py`)

`LangchainLLMWrapper` / `LangchainEmbeddingsWrapper` 로 우리 팩토리의 모델을 꽂는다.
RAGAS 가 자체 기본 모델을 쓰면 비용과 결과가 통제되지 않는다.

- **호환성 패치**: `langchain-community` 버전에 따라 RAGAS 내부가 `ChatVertexAI` 를
  참조하다 죽는다. `import ragas` **전에** 빈 스텁 모듈을 `sys.modules` 에 꽂는다.
- `raise_exceptions=False` — 한 샘플이 터져도 나머지를 계속 평가한다.
- NaN 은 평균에서 **제외**한다. 0 으로 치면 실패 샘플이 점수를 끌어내린다.
- ragas 0.2 의 컬럼명 변경(`question`→`user_input` 등)은 1차 실패 시 재시도로 처리한다.

### 실패 원인 진단 (`failure_analyzer.py`)

점수가 낮다는 것만으로는 고칠 수 없다. 못 가져온 것인지, 가져왔는데 밀린 것인지,
가져온 걸 안 쓰고 지어낸 것인지를 갈라야 손댈 곳이 정해진다.

| 지표 | 임계치 | 실패 유형 | 처방 |
| --- | --- | --- | --- |
| `context_recall` | 0.70 | `RETRIEVAL_FAILURE` | BM25 가중치 상향 + Pre-filtering 으로 후보 축소 |
| `context_precision` | 0.60 | `RANKING_FAILURE` | 2단계 Re-ranking 으로 상위 견인 |
| `faithfulness` | 0.80 | `HALLUCINATION` | 프롬프트 제약 + `with_structured_output` 스키마 강제 |
| `answer_relevancy` | 0.70 | `ANSWER_RELEVANCE_FAILURE` | Query Rewrite + 답변 프롬프트에 질문 재진술 |

### 회귀 검증 (`regression_service.py`)

지표별 `improvement_delta` 와 평균을 내되, **어느 지표도 0.05 이상 떨어지지 않았을 때만**
`regression_passed: true` 로 둔다. 평균만 보면 한 지표를 크게 희생하고 다른 지표로
메운 변경이 통과한다.

**캡처 — Golden QA 평가셋**

![평가셋](docs/images/05-evaluations-dataset.png)

`exact_keyword` 3 / `single_hop` 3 / `multi_hop` 2. 정답(`ground_truth`)을
`korean_products.json` 의 실제 필드에서 뽑으므로 평가셋이 틀릴 수 없다.

**캡처 — 지표 측정과 실패 진단 (`vector_only`)**

![평가 실행](docs/images/11-evaluations-run.jpg)

```
context_precision  0.2500   ->  RANKING_FAILURE
context_recall     0.5000   ->  RETRIEVAL_FAILURE
faithfulness       1.0000       (환각 없음)
answer_relevancy   0.4622   ->  ANSWER_RELEVANCE_FAILURE
```

**faithfulness 만 1.0 인 것이 핵심이다.** 가져온 문맥 안에서만 답했는데도 점수가 낮다 —
생성이 아니라 **검색이 틀린 것**이다. 지표를 네 개로 나눠야 이 구분이 생긴다.
진단마다 처방이 함께 나온다("BM25 가중치를 올리고 Pre-filtering 으로 후보 공간을 좁힐 것").

**캡처 — 회귀 검증**

![회귀 검증 baseline](docs/images/12-regression-baseline.jpg)

![회귀 검증 통과](docs/images/13-regression-passed.jpg)

| 지표 | vector_only | hybrid_rerank | delta |
| --- | --- | --- | --- |
| context_precision | 0.2500 | 0.6000 | **+0.3500** |
| context_recall | 0.5000 | **1.0000** | **+0.5000** |
| faithfulness | 1.0000 | 1.0000 | +0.0000 |
| answer_relevancy | 0.4615 | 0.9301 | **+0.4686** |

```
mean_delta          +0.3296
regression_passed   true
```

**`context_recall` 이 0.5 에서 1.0 으로 올랐다.** 벡터 단독은 설명이 거의 같은 파생 모델
(`27UQ850V-KR0010`, `-KR0586`, `-KR0274` …)을 가져와 정답을 절반만 담았다.
BM25 가 모델코드를 정확히 때리고 재정렬이 상위로 올리자 정답이 전부 문맥에 들어왔다.
`faithfulness` 가 양쪽 다 1.0 인 것도 일관된다 — 처음부터 환각은 없었고 검색만 문제였다.

---

## 프로젝트 구조

```
src/shared/core/   config · logger · vector_store(팩토리) · schemas(APIResponse[T])
                   exceptions · exception_handlers
src/chatbot/       schemas · chunker · indexer · retriever · generator · router
src/recommend/     schemas · catalog_loader · bm25_retriever · hybrid_rrf
                   query_rewriter · reranker · router
src/evaluation/    schemas · dataset_builder · metrics_runner · failure_analyzer
                   regression_service · router
src/main.py        FastAPI 엔트리포인트 + lifespan
data/              hr_policy.txt · security_guide.txt · korean_products.json
                   golden_qa.json (최초 실행 시 생성)
```

## 비용 주의

`/v1/evaluations/run` 과 `/regression` 은 샘플마다 LLM 을 여러 번 호출한다.
`/regression` 은 두 모드를 모두 돌리므로 2배다. 처음에는 `limit` 을 작게 주고 확인할 것.
