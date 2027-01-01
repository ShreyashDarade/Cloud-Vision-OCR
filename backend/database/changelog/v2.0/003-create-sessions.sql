--liquibase formatted sql

--changeset foliotext:2.0-003
--comment: Create sessions
CREATE TABLE sessions (
    id           UUID         NOT NULL,
    created_at   TIMESTAMPTZ  NOT NULL,
    user_id      UUID         NOT NULL,
    token_hash   BYTEA        NOT NULL,
    last_seen_at TIMESTAMPTZ  NOT NULL,
    expires_at   TIMESTAMPTZ  NOT NULL,
    device       VARCHAR(120) NOT NULL,
    ip           VARCHAR(45)  NOT NULL,
    CONSTRAINT pk_sessions PRIMARY KEY (id),
    CONSTRAINT uq_sessions_token_hash UNIQUE (token_hash),
    CONSTRAINT fk_sessions_user_id FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
);
CREATE INDEX ix_sessions_user_id ON sessions (user_id);
COMMENT ON COLUMN sessions.token_hash IS 'SHA-256 of the cookie. The cookie itself is never stored.';

--rollback DROP TABLE sessions;
