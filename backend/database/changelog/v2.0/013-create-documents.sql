--liquibase formatted sql

--changeset foliotext:2.0-013
--comment: Create documents
CREATE TABLE documents (
    id              UUID         NOT NULL,
    created_at      TIMESTAMPTZ  NOT NULL,
    user_id         UUID         NOT NULL,
    batch_id        UUID         NOT NULL,
    file_name       VARCHAR(255) NOT NULL,
    source_link     VARCHAR(2000),
    content_hash    BYTEA,
    media_type      VARCHAR(40),
    size_bytes      BIGINT,
    page_count      INTEGER,
    status          VARCHAR(14)  NOT NULL,
    problem_code    VARCHAR(40),
    problem_message VARCHAR(300),
    delete_after    TIMESTAMPTZ,
    idempotency_key VARCHAR(100),
    CONSTRAINT pk_documents PRIMARY KEY (id),
    CONSTRAINT fk_documents_user_id FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE,
    CONSTRAINT ck_documents_status CHECK (status IN ('fetching', 'waiting', 'inspecting', 'ready', 'failed'))
);
CREATE INDEX ix_documents_user_id ON documents (user_id, id DESC);
CREATE INDEX ix_documents_batch_id ON documents (batch_id);
CREATE INDEX ix_documents_delete_after ON documents (delete_after) WHERE delete_after IS NOT NULL;
CREATE INDEX ix_documents_idempotency_key ON documents (user_id, idempotency_key) WHERE idempotency_key IS NOT NULL;
COMMENT ON COLUMN documents.media_type IS 'Decided from the content of the file, never from its name.';

--rollback DROP TABLE documents;
