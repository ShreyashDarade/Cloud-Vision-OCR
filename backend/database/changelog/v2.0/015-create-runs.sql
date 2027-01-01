--liquibase formatted sql

--changeset foliotext:2.0-015
--comment: Create runs
CREATE TABLE runs (
    id              UUID        NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL,
    user_id         UUID        NOT NULL,
    document_id     UUID        NOT NULL,
    engine_id       VARCHAR(60) NOT NULL,
    engine_version  VARCHAR(60),
    connection_id   UUID,
    options         JSONB       NOT NULL,
    status          VARCHAR(12) NOT NULL,
    problem_code    VARCHAR(40),
    problem_message VARCHAR(300),
    finished_at     TIMESTAMPTZ,
    CONSTRAINT pk_runs PRIMARY KEY (id),
    CONSTRAINT fk_runs_user_id FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE,
    CONSTRAINT fk_runs_document_id FOREIGN KEY (document_id) REFERENCES documents (id) ON DELETE CASCADE,
    CONSTRAINT ck_runs_status CHECK (status IN ('waiting', 'reading', 'ready', 'partly_ready', 'failed', 'cancelled'))
);
CREATE INDEX ix_runs_user_id ON runs (user_id);
CREATE INDEX ix_runs_document_id ON runs (document_id, id DESC);
COMMENT ON TABLE runs IS 'One reading of one document by one engine with one set of options.';

--rollback DROP TABLE runs;
