--liquibase formatted sql

--changeset foliotext:2.0-019
--comment: Create enabled_engines
CREATE TABLE enabled_engines (
    user_id            UUID        NOT NULL,
    engine_id          VARCHAR(60) NOT NULL,
    created_at         TIMESTAMPTZ NOT NULL,
    licence_accepted   VARCHAR(80) NOT NULL,
    CONSTRAINT pk_enabled_engines PRIMARY KEY (user_id, engine_id),
    CONSTRAINT fk_enabled_engines_user_id FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
);
COMMENT ON COLUMN enabled_engines.licence_accepted IS 'The licence text version this person accepted.';

--rollback DROP TABLE enabled_engines;
