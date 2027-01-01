--liquibase formatted sql

--changeset foliotext:2.0-004
--comment: Create email_tokens
CREATE TABLE email_tokens (
    id         UUID        NOT NULL,
    created_at TIMESTAMPTZ NOT NULL,
    user_id    UUID        NOT NULL,
    purpose    VARCHAR(20) NOT NULL,
    token_hash BYTEA       NOT NULL,
    new_email  VARCHAR(254),
    expires_at TIMESTAMPTZ NOT NULL,
    used_at    TIMESTAMPTZ,
    CONSTRAINT pk_email_tokens PRIMARY KEY (id),
    CONSTRAINT uq_email_tokens_token_hash UNIQUE (token_hash),
    CONSTRAINT fk_email_tokens_user_id FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE,
    CONSTRAINT ck_email_tokens_purpose CHECK (purpose IN ('confirm', 'email', 'reset'))
);
CREATE INDEX ix_email_tokens_user_id ON email_tokens (user_id);
COMMENT ON TABLE email_tokens IS 'Single-use links sent by email. Only the SHA-256 of each link is stored.';

--rollback DROP TABLE email_tokens;
