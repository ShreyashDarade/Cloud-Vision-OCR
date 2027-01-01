--liquibase formatted sql

--changeset foliotext:2.0-011
--comment: Create connections
CREATE TABLE connections (
    id               UUID         NOT NULL,
    created_at       TIMESTAMPTZ  NOT NULL,
    user_id          UUID         NOT NULL,
    provider         VARCHAR(40)  NOT NULL,
    label            VARCHAR(100) NOT NULL,
    address          VARCHAR(300) NOT NULL,
    sign_in_method   VARCHAR(30)  NOT NULL,
    last_four        VARCHAR(4)   NOT NULL,
    sealed_secret    BYTEA        NOT NULL,
    sealed_data_key  BYTEA        NOT NULL,
    vault_key_id     UUID         NOT NULL,
    status           VARCHAR(12)  NOT NULL,
    status_reason    VARCHAR(300),
    checked_at       TIMESTAMPTZ,
    monthly_page_cap INTEGER,
    CONSTRAINT pk_connections PRIMARY KEY (id),
    CONSTRAINT fk_connections_user_id FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE,
    CONSTRAINT fk_connections_vault_key_id FOREIGN KEY (vault_key_id) REFERENCES vault_keys (id),
    CONSTRAINT ck_connections_status CHECK (status IN ('checking', 'working', 'refused', 'turned_off')),
    CONSTRAINT ck_connections_monthly_page_cap CHECK (monthly_page_cap > 0)
);
CREATE INDEX ix_connections_user_id ON connections (user_id);
CREATE INDEX ix_connections_vault_key_id ON connections (vault_key_id);
COMMENT ON COLUMN connections.sealed_secret IS 'AES-256-GCM. Bound to account, connection, provider, address and sign-in method.';
COMMENT ON COLUMN connections.sealed_data_key IS 'The key of sealed_secret, sealed to the public key in vault_keys.';

--rollback DROP TABLE connections;
