# RAG 통합 시스템 구축 및 정량 평가

FastAPI · LangChain · PGVector 로 만든 RAG 과제 4종.

| 과제 | 내용 | 엔드포인트 |
| --- | --- | --- |
| 1 | 공통 인프라 뼈대 | `GET /health` (+ 전역 예외 처리기·lifespan) |
| 2 | 사내 규정 챗봇 | `/v1/chatbot/chunks/preview`, `/documents/index`, `/ask` |
| 3 | 하이브리드 상품 추천 | `/v1/recommend/catalog/sync`, `/search/hybrid`, `/personalized` |
| 4 | RAGAS 평가·회귀 검증 | `/v1/evaluations/dataset`, `/run`, `/regression` |

---

## 1. 설치

```bash
uv venv
uv pip install -r <(uv pip compile pyproject.toml)   # 또는: uv sync
```

`uv` 가 없으면 `pip install -e .` 대신 아래로도 된다.

```bash
python -m venv .venv && .venv\Scripts\activate
pip install fastapi "uvicorn[standard]" pydantic pydantic-settings python-dotenv \
            langchain langchain-core langchain-openai langchain-community \
            langchain-text-splitters langchain-postgres "psycopg[binary]" \
            rank-bm25 ragas datasets numpy
```

## 2. 환경 설정

```bash
cp .env.example .env
```

`.env` 에 `OPENAI_API_KEY` 와 `DATABASE_URL` 을 채운다. **`.env` 는 커밋하지 않는다.**

## 3. 데이터베이스 준비

pgvector 확장이 한 번은 설치돼 있어야 한다.

```sql
CREATE DATABASE rag;
\c rag
CREATE EXTENSION IF NOT EXISTS vector;
```

## 4. 샘플 데이터 생성

```bash
python scripts/generate_data.py
```

| 파일 | 건수 | 설명 |
| --- | --- | --- |
| `data/korean_products.json` | 1,000 | 20개 라인업 × CPU/GPU/RAM 파생 모델. 하이픈 복합 모델코드 |
| `data/company_policies.json` | 10 | 부서별 사내 규정 (인사·재무·개발·법무·총무) |
| `data/golden_qa.json` | 9 | `exact_keyword` 4 / `single_hop` 3 / `multi_hop` 2 |

서버 기동 시 파일이 없으면 lifespan 이 자동으로 만든다.

## 5. 실행

```bash
uvicorn src.main:app --reload
```

문서: http://localhost:8000/docs

---

## 과제 1 — 공통 인프라

### 추상 인터페이스 기반 팩토리 (`shared/core/vector_store.py`)

반환 타입이 전부 추상 타입이다. 호출부 어디에도 `ChatOpenAI` 나 `PGVector` 가 없다.

| 함수 | 반환 타입 |
| --- | --- |
| `get_llm()` | `BaseChatModel` |
| `get_embeddings()` | `Embeddings` |
| `get_vector_store(name)` | `VectorStore` (코사인, `use_jsonb=True`) |
| `get_raw_db_connection()` | `DBConnection` (Protocol) |

`.env` 의 `LLM_MODEL` 만 바꾸면 호출부 수정 없이 모델이 교체된다.

### 표준 응답 봉투 (`shared/core/schemas.py`)

성공과 실패가 같은 형태로 나간다.

```json
{ "success": true,  "data": { ... }, "error": null }
{ "success": false, "data": null, "error": { "code": "...", "message": "...", "field_errors": {...} } }
```

### 3단계 전역 예외 처리기 (`shared/core/handlers.py`)

| 단계 | 대상 | 상태 코드 |
| --- | --- | --- |
| 1 | `SharedException` (비즈니스) | 예외가 정한 값 (400/404/502/503) |
| 2 | `RequestValidationError` | 422 — `loc` 을 필드 경로로 정제해 `field_errors` 로 반환 |
| 3 | `Exception` (미처리) | 500 — 내부 메시지는 감추고 스택은 로그에만 |

### lifespan

기동 시 샘플 데이터 파일을 확인·생성하고 컬렉션을 연다.
DB 가 없어도 기동 자체는 막지 않는다 (`/chunks/preview` 등은 DB 없이 동작).

> **캡처 1** — 서버 기동 로그 (lifespan 초기화)
>
> `(여기에 캡처 이미지)`

> **캡처 2** — 의도적 검증 실패(422)와 `APIResponse.fail` 포맷
>
> ```bash
> curl -X POST localhost:8000/v1/chatbot/ask -H "Content-Type: application/json" -d "{\"question\":\"x\"}"
> ```
> `(여기에 캡처 이미지)`

---

## 과제 2 — 사내 규정 챗봇

### 청킹 전략 비교

```bash
curl -X POST localhost:8000/v1/chatbot/chunks/preview -H "Content-Type: application/json" \
     -d "{\"small_chunk_size\":300,\"large_chunk_size\":1000,\"chunk_overlap\":100,\"sample_count\":2}"
```

문서 10건 기준: **300자 → 26청크(평균 239자)**, **1000자 → 10청크(평균 513자)**.
작게 자르면 정밀도가 오르고 문맥이 짧아지며, 크게 자르면 반대다.
계층적 구분자(`\n\n` → `\n` → `. ` → `다. ` → 어절)로 문장 중간이 끊기지 않게 했다.

### SHA-256 증분 인덱싱

```bash
curl -X POST localhost:8000/v1/chatbot/documents/index -H "Content-Type: application/json" -d "{}"
# 두 번째 호출 -> indexed_chunks: 0, skipped_chunks: 26
```

- 청크 본문의 SHA-256 을 메타데이터에 넣고, 적재 전에 **이미 저장된 해시를 조회**(`_fetch_existing_hashes`)해 변경분만 임베딩한다.
- 커스텀 ID: `{doc_id}_{chunk_index}_{content_hash[:8]}`
  — 같은 청크가 두 번 들어가 Top-K 가 중복으로 채워지는 것을 ID 수준에서 막는다.

### 부서 필터링 + 출처 기반 답변

```bash
curl -X POST localhost:8000/v1/chatbot/ask -H "Content-Type: application/json" \
     -d "{\"question\":\"연차는 며칠까지 쓸 수 있나요?\",\"department\":\"인사팀\",\"score_threshold\":0.3}"
```

- `department` JSONB `$eq` Pre-filtering + `score_threshold` 로 약한 근거는 문맥에서 제외.
- `with_structured_output(CitedAnswerOutput)` 으로 `answer` / `cited_numbers` / `has_answer` 를 강제.
- **인용 역매핑**: 검색된 문서를 전부 출처로 내보내지 않는다. LLM 이 실제로 인용한 번호에 해당하는 문서만 `citations` 에 넣는다.
- 근거가 없으면 추측하지 않고 고정 문구와 빈 리스트를 반환한다.

> **캡처 3** — `chunks/preview` / `documents/index`(재호출 시 `skipped_chunks`) / `ask`
>
> `(여기에 캡처 이미지)`

---

## 과제 3 — 하이브리드 상품 추천

### 배치 증분 적재

```bash
curl -X POST localhost:8000/v1/recommend/catalog/sync
# 1회차: indexed 1000, batches 10 / 2회차: indexed 0, skipped 1000
```

100건씩 10배치로 나눈다. 한 번에 1,000건을 임베딩하면 타임아웃이 난다.
`product_id` 로 중복을 건너뛴다.

### 복합 모델코드 토크나이저 (`src/recommend/tokenizer.py`)

`GRAM-16Z90S-U7G564` 하나를 계층적으로 펼친다.

```
전체 코드   gram-16z90s-u7g564     <- 완전 매칭
하이픈 구간 gram / 16z90s / u7g564  <- 베이스 모델 매칭
경계 분해   16 / z / 90 / s         <- 부분 매칭
```

질의와 문서에 **같은 규칙**을 적용한다. 한쪽만 쪼개면 여전히 안 맞는다.
중복 토큰은 제거한다 — 같은 토큰이 여러 번 들어가면 BM25 가 그 문서를 과대평가한다.

실측: `OMEN-16-WF1-R7G808` 로 질의하면 해당 모델이 1위(28.08), 같은 라인업 파생 모델이 2·3위(16.03, 15.58).

### 가중 RRF (`src/recommend/rrf.py`)

```
score(d) = Σ  w_i / (k + rank_i(d))        k = 60
```

점수가 아니라 순위를 쓰는 이유: BM25 점수는 상한이 없고 코사인 유사도는 0~1 이라
단순 합산하면 BM25 가 압도한다. 대신 순위만 쓰면 검색기의 품질 차이까지 버리므로 `w` 를 뺐다.

```bash
curl -X POST localhost:8000/v1/recommend/search/hybrid -H "Content-Type: application/json" \
     -d "{\"query\":\"GRAM-16Z90S-U7G564\",\"max_price\":5000000,\"w_bm25\":1.0,\"w_vector\":1.0}"
```

`category $eq` 와 `price $lte` 는 **JSONB Pre-filtering** 으로 건다.
사후 필터링이면 Top-K 가 예산 초과 상품으로 채워진 뒤 걸러져 결과가 비어 버린다.
BM25 쪽에도 같은 필터를 적용한다 — 한쪽만 걸면 결합 결과가 오염된다.

### 활동 로그 기반 이원화 Query Rewrite + Re-ranking

```bash
curl -X POST localhost:8000/v1/recommend/personalized -H "Content-Type: application/json" -d "{
  \"activity_log\": {
    \"viewed_model_codes\": [\"GRAM-16Z90S-U7G532\"],
    \"search_keywords\": [\"가벼운 노트북\", \"영상편집\"],
    \"purchased_categories\": [\"노트북\"],
    \"budget\": 3000000,
    \"requirement\": \"영상 편집용으로 RAM 32GB 이상, 1.5kg 이하\"
  }, \"top_k\": 3 }"
```

1. `RewrittenQueryOutput` 으로 질의를 둘로 쪼갠다 — `keyword_query`(BM25용 명사 나열) / `semantic_query`(벡터용 자연어 문장). 하나로는 두 검색기를 동시에 만족시킬 수 없다.
2. 하이브리드로 후보 20개를 뽑는다.
3. `RerankOutput` 으로 재정렬한다. 같은 라인업의 CPU·GPU·RAM 파생 모델을 요구조건과 **하나씩 대조**해 1위를 정한다.
4. `one_line_spec`(홍보 문구 없는 한 줄 하드웨어 요약)과 활동 이력에 연결한 `reason` 을 반환한다.

> **캡처 4** — `catalog/sync`(2차 호출 시 1,000건 스킵) / `search/hybrid`(모델코드 1위 확인) / `personalized`
>
> `(여기에 캡처 또는 시연 영상)`

---

## 과제 4 — RAGAS 정량 평가 및 회귀 검증

### 골든 QA

```bash
curl localhost:8000/v1/evaluations/dataset
```

`exact_keyword` 4건 / `single_hop` 3건 / `multi_hop` 2건.
`exact_keyword` 는 모델코드를 직접 묻는다 — 벡터 단독으로는 약하고 BM25 가 붙어야 잡히므로
두 모드의 차이가 드러난다.

### 4대 지표 측정

```bash
curl -X POST localhost:8000/v1/evaluations/run -H "Content-Type: application/json" \
     -d "{\"mode\":\"vector_only\",\"limit\":5}"
```

`LangchainLLMWrapper` / `LangchainEmbeddingsWrapper` 로 감싸 HuggingFace `Dataset` 을 구성하고
`context_precision`, `context_recall`, `faithfulness`, `answer_relevancy` 를 측정한다.

- **호환성 패치** (`src/evaluations/ragas_patch.py`): `langchain-community` 버전에 따라 RAGAS 내부가
  `ChatVertexAI` 를 참조하다 죽는다. `import ragas` **전에** 빈 스텁 모듈을 `sys.modules` 에 꽂는다.
- `raise_exceptions=False` 로 한 샘플이 터져도 나머지를 계속 평가하고, NaN 은 평균에서 제외한다.
- ragas 0.2 계열의 컬럼명 변경(`question`→`user_input` 등)은 1차 실패 시 재시도로 처리한다.

### 실패 원인 진단과 처방전

| 지표 | 임계치 | 실패 유형 | 처방 |
| --- | --- | --- | --- |
| `context_recall` | 0.70 | `RETRIEVAL_FAILURE` | BM25 가중치 상향 + Pre-filtering 으로 후보 공간 축소 |
| `context_precision` | 0.60 | `RANKING_FAILURE` | 2단계 Re-ranking 으로 상위 견인 |
| `faithfulness` | 0.80 | `HALLUCINATION` | 시스템 프롬프트 제약 + `with_structured_output` 스키마 강제 |
| `answer_relevancy` | 0.70 | `ANSWER_RELEVANCE_FAILURE` | Query Rewrite + 답변 프롬프트에 질문 재진술 |

### 회귀 검증

```bash
curl -X POST localhost:8000/v1/evaluations/regression -H "Content-Type: application/json" \
     -d "{\"baseline_mode\":\"vector_only\",\"improved_mode\":\"hybrid_rerank\",\"limit\":5}"
```

지표별 `improvement_delta` 와 평균을 내고, **어느 지표도 0.05 이상 떨어지지 않았을 때만**
`regression_passed: true` 로 둔다. 평균만 보면 한 지표를 크게 희생하고 다른 지표로 메운 변경이 통과한다.

> **캡처 5** — `dataset` / `run`(`vector_only` 에서 `RETRIEVAL_FAILURE` 진단) / `regression`(`improvement_delta`, `regression_passed: true`)
>
> `(여기에 캡처 이미지)`

---

## 프로젝트 구조

```
shared/core/     config · logger · vector_store(팩토리) · schemas(APIResponse[T]) · exceptions · handlers
src/main.py      FastAPI 엔트리포인트 + lifespan
src/chatbot/     과제 2 — 청킹 · 증분 인덱싱 · 인용 답변
src/recommend/   과제 3 — 토크나이저 · RRF · 하이브리드 검색 · 개인화 추천
src/evaluations/ 과제 4 — RAGAS 러너 · 실패 진단 · 회귀 검증
scripts/         샘플 데이터 생성
data/            생성된 데이터 (커밋 대상)
```

## 비용 주의

`/v1/evaluations/run` 과 `/regression` 은 샘플마다 LLM 을 여러 번 호출한다.
처음에는 `limit` 을 작게 주고 확인한 뒤 전체를 돌리는 편이 안전하다.
