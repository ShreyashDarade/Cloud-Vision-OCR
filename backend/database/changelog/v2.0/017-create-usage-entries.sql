--liquibase formatted sql

--changeset foliotext:2.0-017
--comment: Create usage_entries
CREATE TABLE usage_entries (
    id            UUID        NOT NULL,
    created_at    TIMESTAMPTZ NOT NULL,
    user_id       UUID        NOT NULL,
    run_id        UUID        NOT NULL,
    page_number   INTEGER     NOT NULL,
    engine_id     VARCHAR(60) NOT NULL,
    connection_id UUID,
    CONSTRAINT pk_usage_entries PRIMARY KEY (id),
    CONSTRAINT uq_usage_entries_run_id_page_number UNIQUE (run_id, page_number),
    CONSTRAINT fk_usage_entries_user_id FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
);
CREATE INDEX ix_usage_entries_user_id ON usage_entries (user_id, created_at);
CREATE INDEX ix_usage_entries_connection_id ON usage_entries (connection_id, created_at) WHERE connection_id IS NOT NULL;
COMMENT ON TABLE usage_entries IS 'One row for each page that was read. Kept when the document is deleted.';

--rollback DROP TABLE usage_entries;
