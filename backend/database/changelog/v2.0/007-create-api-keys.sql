--liquibase formatted sql

--changeset foliotext:2.0-007
--comment: Create api_keys
CREATE TABLE api_keys (
    id             UUID         NOT NULL,
    created_at     TIMESTAMPTZ  NOT NULL,
    user_id        UUID         NOT NULL,
    name           VARCHAR(100) NOT NULL,
    prefix         VARCHAR(16)  NOT NULL,
    key_hash       BYTEA        NOT NULL,
    connection_ids UUID[]       NOT NULL,
    last_used_at   TIMESTAMPTZ,
    revoked_at     TIMESTAMPTZ,
    CONSTRAINT pk_api_keys PRIMARY KEY (id),
    CONSTRAINT uq_api_keys_key_hash UNIQUE (key_hash),
    CONSTRAINT fk_api_keys_user_id FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
);
CREATE INDEX ix_api_keys_user_id ON api_keys (user_id);
COMMENT ON COLUMN api_keys.key_hash IS 'SHA-256. The key is shown once and never stored.';
COMMENT ON COLUMN api_keys.connection_ids IS 'Paid connections this key may use. Empty means free engines only.';

--rollback DROP TABLE api_keys;
