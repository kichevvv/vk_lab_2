-- =============================================================================
--  01_source.sql — ИСТОЧНИК 1: СЭД/ECM «Документооборот».
--  Операционная схема: регламенты/инструкции и их версии.
--  Сюда пишет бизнес-система, отсюда Debezium снимает изменения (pgoutput).
-- =============================================================================

SET timezone = 'Europe/Moscow';

-- ---------------------------------------------------------------------------
-- Регламенты / инструкции / политики
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.documents (
    doc_id           BIGSERIAL PRIMARY KEY,
    external_id      TEXT        NOT NULL UNIQUE,      -- номер карточки в СЭД
    title            TEXT        NOT NULL,
    doc_type         TEXT        NOT NULL,             -- регламент | инструкция | политика
    department       TEXT        NOT NULL,
    acl_group        TEXT        NOT NULL,             -- группа доступа (кто видит документ)
    status           TEXT        NOT NULL DEFAULT 'published',  -- draft | published | archived
    current_version  INTEGER     NOT NULL DEFAULT 1,
    effective_from   DATE        NOT NULL DEFAULT CURRENT_DATE,
    effective_to     DATE,
    object_key       TEXT        NOT NULL,             -- ключ файла в объектном хранилище
    checksum         TEXT,
    updated_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_by       TEXT        NOT NULL DEFAULT 'system'
);

CREATE INDEX IF NOT EXISTS documents_updated_at_idx ON public.documents (updated_at);
CREATE INDEX IF NOT EXISTS documents_acl_idx        ON public.documents (acl_group);

-- ---------------------------------------------------------------------------
-- История версий файлов (фактический файл каждой версии)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.document_versions (
    version_id   BIGSERIAL PRIMARY KEY,
    doc_id       BIGINT      NOT NULL REFERENCES public.documents (doc_id) ON DELETE CASCADE,
    version      INTEGER     NOT NULL,
    object_key   TEXT        NOT NULL,
    checksum     TEXT        NOT NULL,
    size_bytes   BIGINT,
    mime_type    TEXT,
    is_current   BOOLEAN     NOT NULL DEFAULT TRUE,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    created_by   TEXT        NOT NULL DEFAULT 'system',
    CONSTRAINT document_versions_uq UNIQUE (doc_id, version)
);

CREATE INDEX IF NOT EXISTS document_versions_doc_idx ON public.document_versions (doc_id);

-- ---------------------------------------------------------------------------
-- Пользователи портала (для ACL-фильтра в поиске)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.portal_users (
    user_id       TEXT PRIMARY KEY,
    full_name     TEXT NOT NULL,
    department    TEXT NOT NULL,
    acl_groups    TEXT[] NOT NULL DEFAULT '{}'
);

-- ---------------------------------------------------------------------------
-- Роль и публикация для Debezium (логическое декодирование)
-- ---------------------------------------------------------------------------
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'debezium') THEN
        CREATE ROLE debezium LOGIN REPLICATION PASSWORD 'dbz';
    END IF;
END $$;

GRANT CONNECT ON DATABASE dms TO debezium;
GRANT USAGE   ON SCHEMA public TO debezium;
GRANT SELECT  ON ALL TABLES IN SCHEMA public TO debezium;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON TABLES TO debezium;

-- REPLICA IDENTITY FULL — чтобы в before/after приходили все колонки:
-- нужно для корректного применения изменений в dim_document (SCD Type 2).
ALTER TABLE public.documents         REPLICA IDENTITY FULL;
ALTER TABLE public.document_versions REPLICA IDENTITY FULL;

DROP PUBLICATION IF EXISTS dbz_pub;
CREATE PUBLICATION dbz_pub FOR TABLE public.documents, public.document_versions;
