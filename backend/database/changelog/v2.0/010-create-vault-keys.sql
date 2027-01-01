--liquibase formatted sql

--changeset foliotext:2.0-010
--comment: Create vault_keys
CREATE TABLE vault_keys (
    id         UUID        NOT NULL,
    created_at TIMESTAMPTZ NOT NULL,
    public_key BYTEA       NOT NULL,
    retired_at TIMESTAMPTZ,
    CONSTRAINT pk_vault_keys PRIMARY KEY (id),
    CONSTRAINT ck_vault_keys_public_key CHECK (octet_length(public_key) = 32)
);
CREATE UNIQUE INDEX uq_vault_keys_active ON vault_keys ((retired_at IS NULL)) WHERE retired_at IS NULL;
COMMENT ON TABLE vault_keys IS 'Public halves of the keys that seal credentials. Private halves are never in the database.';

--rollback DROP TABLE vault_keys;
