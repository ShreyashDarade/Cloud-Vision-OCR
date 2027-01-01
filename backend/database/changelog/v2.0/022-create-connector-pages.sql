--liquibase formatted sql

--changeset foliotext:2.0-022
--comment: Let connections run on a paired computer, and keep the pages waiting for it
ALTER TABLE connections ADD COLUMN connector_id UUID;
ALTER TABLE connections ADD CONSTRAINT fk_connections_connector_id
    FOREIGN KEY (connector_id) REFERENCES connectors (id) ON DELETE CASCADE;
CREATE UNIQUE INDEX uq_connections_connector_id_provider ON connections (connector_id, provider);
COMMENT ON COLUMN connections.connector_id IS 'The computer this engine runs on. Empty for providers.';

CREATE TABLE connector_pages (
    id           UUID         NOT NULL,
    created_at   TIMESTAMPTZ  NOT NULL,
    connector_id UUID         NOT NULL,
    engine_id    VARCHAR(40)  NOT NULL,
    model        VARCHAR(200) NOT NULL,
    media_type   VARCHAR(40)  NOT NULL,
    image        BYTEA        NOT NULL,
    taken_at     TIMESTAMPTZ,
    answered_at  TIMESTAMPTZ,
    answer       JSONB,
    problem      VARCHAR(40),
    CONSTRAINT pk_connector_pages PRIMARY KEY (id),
    CONSTRAINT fk_connector_pages_connector_id
        FOREIGN KEY (connector_id) REFERENCES connectors (id) ON DELETE CASCADE
);
CREATE INDEX ix_connector_pages_waiting ON connector_pages (connector_id, created_at) WHERE taken_at IS NULL;
COMMENT ON TABLE connector_pages IS 'One row for each page a computer is reading. Deleted once the answer is used.';

--rollback DROP TABLE connector_pages;
--rollback ALTER TABLE connections DROP COLUMN connector_id;
