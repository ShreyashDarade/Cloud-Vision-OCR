--liquibase formatted sql

--changeset foliotext:2.0-021
--comment: Create connectors and the codes that pair them
CREATE TABLE connectors (
    id           UUID         NOT NULL,
    created_at   TIMESTAMPTZ  NOT NULL,
    user_id      UUID         NOT NULL,
    name         VARCHAR(100) NOT NULL,
    token_hash   BYTEA        NOT NULL,
    version      VARCHAR(20)  NOT NULL,
    last_seen_at TIMESTAMPTZ,
    CONSTRAINT pk_connectors PRIMARY KEY (id),
    CONSTRAINT uq_connectors_token_hash UNIQUE (token_hash),
    CONSTRAINT fk_connectors_user_id FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
);
CREATE INDEX ix_connectors_user_id ON connectors (user_id);
COMMENT ON TABLE connectors IS 'Computers that read pages for their owner.';
COMMENT ON COLUMN connectors.token_hash IS 'SHA-256. The token itself is kept only on that computer.';

CREATE TABLE pairing_codes (
    code_hash  BYTEA       NOT NULL,
    created_at TIMESTAMPTZ NOT NULL,
    user_id    UUID        NOT NULL,
    expires_at TIMESTAMPTZ NOT NULL,
    CONSTRAINT pk_pairing_codes PRIMARY KEY (code_hash),
    CONSTRAINT uq_pairing_codes_user_id UNIQUE (user_id),
    CONSTRAINT fk_pairing_codes_user_id FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
);
COMMENT ON TABLE pairing_codes IS 'One short-lived code for each account. Used once.';

--rollback DROP TABLE pairing_codes;
--rollback DROP TABLE connectors;
