--liquibase formatted sql

--changeset foliotext:2.0-016
--comment: Create page_results
CREATE TABLE page_results (
    id              UUID             NOT NULL,
    created_at      TIMESTAMPTZ      NOT NULL,
    user_id         UUID             NOT NULL,
    run_id          UUID             NOT NULL,
    page_id         UUID             NOT NULL,
    number          INTEGER          NOT NULL,
    text            TEXT             NOT NULL,
    search          TSVECTOR         GENERATED ALWAYS AS (to_tsvector('simple', left(text, 400000))) STORED,
    confidence      DOUBLE PRECISION,
    language        VARCHAR(20),
    source          VARCHAR(12)      NOT NULL,
    corrections     JSONB            NOT NULL,
    dpi             INTEGER,
    flags           JSONB            NOT NULL,
    provider_usage  JSONB            NOT NULL,
    milliseconds    INTEGER          NOT NULL,
    problem_code    VARCHAR(40),
    problem_message VARCHAR(300),
    CONSTRAINT pk_page_results PRIMARY KEY (id),
    CONSTRAINT uq_page_results_run_id_number UNIQUE (run_id, number),
    CONSTRAINT fk_page_results_user_id FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE,
    CONSTRAINT fk_page_results_run_id FOREIGN KEY (run_id) REFERENCES runs (id) ON DELETE CASCADE,
    CONSTRAINT fk_page_results_page_id FOREIGN KEY (page_id) REFERENCES pages (id) ON DELETE CASCADE,
    CONSTRAINT ck_page_results_source CHECK (source IN ('file_text', 'engine', 'both', 'blank', 'problem')),
    CONSTRAINT ck_page_results_confidence CHECK (confidence BETWEEN 0 AND 1)
);
CREATE INDEX ix_page_results_user_id ON page_results (user_id);
CREATE INDEX ix_page_results_page_id ON page_results (page_id);
CREATE INDEX ix_page_results_search ON page_results USING GIN (search);
COMMENT ON COLUMN page_results.confidence IS 'Empty when the engine does not report one. Never estimated.';
COMMENT ON COLUMN page_results.source IS 'Whether the text came from the file itself, an engine, or both.';

--rollback DROP TABLE page_results;
