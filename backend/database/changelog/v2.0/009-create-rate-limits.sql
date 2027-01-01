--liquibase formatted sql

--changeset foliotext:2.0-009
--comment: Create rate_limits
CREATE TABLE rate_limits (
    key          VARCHAR(64) NOT NULL,
    window_start TIMESTAMPTZ NOT NULL,
    count        INTEGER     NOT NULL,
    CONSTRAINT pk_rate_limits PRIMARY KEY (key)
);
COMMENT ON COLUMN rate_limits.key IS 'SHA-256 of the action and who tried it, so no addresses are kept.';

--rollback DROP TABLE rate_limits;
