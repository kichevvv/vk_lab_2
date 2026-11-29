-- =============================================================================
--  02_analytics.sql — слой хранения и служебные таблицы пайплайна.
--
--  Здесь живут:
--    dim_document      — SCD Type 2 по справочнику документов;
--    chunk_index       — зеркало метаданных чанков + лексический индекс (FTS);
--    reindex_queue     — очередь переиндексации (event-driven, из CDC);
--    ingest_run/error  — аудит прогонов пайплайна;
--    eval_golden/result— golden set и результаты оценки качества поиска;
--    feedback          — обратная связь пользователей (👍/👎, «не нашёл»).
-- =============================================================================

-- ---------------------------------------------------------------------------
-- SCD TYPE 2: история документа.
--   Одна строка = одна версия содержимого (checksum) в интервале
--   [effective_from; effective_to). is_current = TRUE для актуальной версии.
--   Выбран Type 2, потому что нужен ответ «какой регламент действовал на дату»
--   и трассировка цитаты к конкретной версии. Type 1 потерял бы историю,
--   Type 3 хранит только одно предыдущее значение — для регламентов этого мало.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.dim_document (
    doc_key        BIGSERIAL PRIMARY KEY,
    doc_id         BIGINT      NOT NULL,
    version        INTEGER     NOT NULL,
    title          TEXT        NOT NULL,
    doc_type       TEXT        NOT NULL,
    department     TEXT        NOT NULL,
    acl_group      TEXT        NOT NULL,
    status         TEXT        NOT NULL,
    checksum       TEXT        NOT NULL,
    object_key     TEXT        NOT NULL,
    effective_from TIMESTAMPTZ NOT NULL,           -- event-time (updated_at из СЭД)
    effective_to   TIMESTAMPTZ,                    -- NULL у актуальной версии
    is_current     BOOLEAN     NOT NULL DEFAULT TRUE,
    source_ts      TIMESTAMPTZ NOT NULL,
    loaded_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    -- идемпотентность: повтор одного и того же события не создаёт дубль
    CONSTRAINT dim_document_idem_uq UNIQUE (doc_id, version, checksum)
);

-- Ровно одна актуальная версия на документ
CREATE UNIQUE INDEX IF NOT EXISTS dim_document_current_uq
    ON public.dim_document (doc_id) WHERE is_current;

CREATE INDEX IF NOT EXISTS dim_document_dates_idx
    ON public.dim_document (doc_id, effective_from, effective_to);

-- ---------------------------------------------------------------------------
-- Чанки: метаданные + лексический индекс PostgreSQL (BM25-подобный ts_rank).
-- Денсити-вектора лежат в Qdrant, здесь — «скелет» + текстовый индекс (fallback
-- и второй канал гибридного поиска, когда OpenSearch не поднят).
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.chunk_index (
    chunk_id       TEXT PRIMARY KEY,               -- sha1(doc_id|version|chunk_no)
    doc_id         BIGINT      NOT NULL,
    version        INTEGER     NOT NULL,
    chunk_no       INTEGER     NOT NULL,
    title          TEXT        NOT NULL,
    section        TEXT,
    page           INTEGER,
    acl_group      TEXT        NOT NULL,
    effective_from TIMESTAMPTZ,
    n_tokens       INTEGER,
    checksum       TEXT        NOT NULL,           -- sha256 текста чанка
    content        TEXT        NOT NULL,
    tsv            TSVECTOR,
    indexed_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS chunk_index_tsv_idx ON public.chunk_index USING GIN (tsv);
CREATE INDEX IF NOT EXISTS chunk_index_doc_idx ON public.chunk_index (doc_id, version);

CREATE OR REPLACE FUNCTION public.chunk_index_tsv_update() RETURNS trigger AS $$
BEGIN
    NEW.tsv := to_tsvector('russian', coalesce(NEW.title, '') || ' ' || coalesce(NEW.content, ''));
    RETURN NEW;
END $$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS chunk_index_tsv_trg ON public.chunk_index;
CREATE TRIGGER chunk_index_tsv_trg
    BEFORE INSERT OR UPDATE ON public.chunk_index
    FOR EACH ROW EXECUTE FUNCTION public.chunk_index_tsv_update();

-- ---------------------------------------------------------------------------
-- Очередь переиндексации (speed-слой наполняет, batch-слой разбирает)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.reindex_queue (
    id           BIGSERIAL PRIMARY KEY,
    doc_id       BIGINT      NOT NULL,
    version      INTEGER     NOT NULL,
    reason       TEXT        NOT NULL,   -- created | updated | deleted | model_changed
    payload      JSONB,
    status       TEXT        NOT NULL DEFAULT 'pending',  -- pending | done | failed
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    processed_at TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS reindex_queue_status_idx ON public.reindex_queue (status);

-- ---------------------------------------------------------------------------
-- Аудит прогонов пайплайна
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.ingest_run (
    run_id       BIGSERIAL PRIMARY KEY,
    mode         TEXT        NOT NULL,             -- backfill | incremental | reindex
    started_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at  TIMESTAMPTZ,
    docs_total   INTEGER     NOT NULL DEFAULT 0,
    docs_ok      INTEGER     NOT NULL DEFAULT 0,
    docs_failed  INTEGER     NOT NULL DEFAULT 0,
    docs_skipped INTEGER     NOT NULL DEFAULT 0,   -- не изменились (checksum совпал)
    chunks       INTEGER     NOT NULL DEFAULT 0,
    status       TEXT        NOT NULL DEFAULT 'running',
    notes        TEXT
);

CREATE TABLE IF NOT EXISTS public.ingest_error (
    id         BIGSERIAL PRIMARY KEY,
    run_id     BIGINT,
    doc_id     BIGINT,
    stage      TEXT NOT NULL,                      -- download | parse | ocr | chunk | embed | index
    error      TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ---------------------------------------------------------------------------
-- Метрики пайплайна (свежесть, объёмы, лаг) — их забирает Prometheus
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.pipeline_metric (
    id     BIGSERIAL PRIMARY KEY,
    metric TEXT NOT NULL,
    labels JSONB NOT NULL DEFAULT '{}'::jsonb,
    value  DOUBLE PRECISION NOT NULL,
    ts     TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ---------------------------------------------------------------------------
-- Оценка качества поиска
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.eval_golden (
    id              BIGSERIAL PRIMARY KEY,
    question        TEXT   NOT NULL,
    relevant_docs   BIGINT[] NOT NULL DEFAULT '{}',
    relevant_chunks TEXT[]   NOT NULL DEFAULT '{}',
    source          TEXT,                          -- manual | helpdesk | feedback
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS public.eval_result (
    id         BIGSERIAL PRIMARY KEY,
    run_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    retriever  TEXT NOT NULL,                      -- dense | bm25 | hybrid | hybrid_rerank
    k          INTEGER NOT NULL,
    recall     DOUBLE PRECISION NOT NULL,
    mrr        DOUBLE PRECISION NOT NULL,
    ndcg       DOUBLE PRECISION NOT NULL,
    n_queries  INTEGER NOT NULL,
    notes      TEXT
);

-- ---------------------------------------------------------------------------
-- Обратная связь пользователей (замыкает контур качества)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.feedback (
    id         BIGSERIAL PRIMARY KEY,
    query      TEXT NOT NULL,
    answer     TEXT,
    chunk_ids  TEXT[] NOT NULL DEFAULT '{}',
    rating     SMALLINT,                           -- +1 | -1
    no_answer  BOOLEAN NOT NULL DEFAULT FALSE,     -- пользователь нажал «не нашёл»
    user_id    TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
