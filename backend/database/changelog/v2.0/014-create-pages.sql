--liquibase formatted sql

--changeset foliotext:2.0-014
--comment: Create pages
CREATE TABLE pages (
    id          UUID             NOT NULL,
    created_at  TIMESTAMPTZ      NOT NULL,
    user_id     UUID             NOT NULL,
    document_id UUID             NOT NULL,
    number      INTEGER          NOT NULL,
    kind        VARCHAR(14)      NOT NULL,
    reason      VARCHAR(300)     NOT NULL,
    source_dpi  DOUBLE PRECISION,
    width_pt    DOUBLE PRECISION NOT NULL,
    height_pt   DOUBLE PRECISION NOT NULL,
    hidden_text BOOLEAN          NOT NULL,
    CONSTRAINT pk_pages PRIMARY KEY (id),
    CONSTRAINT uq_pages_document_id_number UNIQUE (document_id, number),
    CONSTRAINT fk_pages_user_id FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE,
    CONSTRAINT fk_pages_document_id FOREIGN KEY (document_id) REFERENCES documents (id) ON DELETE CASCADE,
    CONSTRAINT ck_pages_kind CHECK (kind IN ('blank', 'damaged_text', 'scanned_ocr', 'scanned', 'photographed', 'mixed', 'outlined', 'digital', 'unsure'))
);
CREATE INDEX ix_pages_user_id ON pages (user_id);
COMMENT ON COLUMN pages.reason IS 'Why the page was given this kind, shown to the person.';

--rollback DROP TABLE pages;
