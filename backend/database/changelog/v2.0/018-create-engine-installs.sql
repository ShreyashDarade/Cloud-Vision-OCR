--liquibase formatted sql

--changeset foliotext:2.0-018
--comment: Create engine_installs
CREATE TABLE engine_installs (
    engine_id       VARCHAR(60) NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL,
    status          VARCHAR(12) NOT NULL,
    version         VARCHAR(60),
    step            VARCHAR(200),
    problem_message VARCHAR(300),
    installed_at    TIMESTAMPTZ,
    CONSTRAINT pk_engine_installs PRIMARY KEY (engine_id),
    CONSTRAINT ck_engine_installs_status CHECK (status IN ('waiting', 'installing', 'ready', 'failed', 'removing'))
);
COMMENT ON TABLE engine_installs IS 'Engines downloaded to this instance, shared by its accounts.';

--rollback DROP TABLE engine_installs;
