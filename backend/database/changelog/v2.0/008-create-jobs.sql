--liquibase formatted sql

--changeset foliotext:2.0-008
--comment: Create jobs
CREATE TABLE jobs (
    id           UUID        NOT NULL,
    created_at   TIMESTAMPTZ NOT NULL,
    kind         VARCHAR(40) NOT NULL,
    payload      JSONB       NOT NULL,
    user_id      UUID,
    status       VARCHAR(12) NOT NULL,
    attempts     INTEGER     NOT NULL,
    run_after    TIMESTAMPTZ NOT NULL,
    locked_until TIMESTAMPTZ,
    lock_id      UUID,
    last_error   TEXT,
    CONSTRAINT pk_jobs PRIMARY KEY (id),
    CONSTRAINT ck_jobs_status CHECK (status IN ('waiting', 'running', 'failed'))
);
CREATE INDEX ix_jobs_user_id ON jobs (user_id);
CREATE INDEX ix_jobs_waiting ON jobs (run_after) WHERE status <> 'failed';
COMMENT ON TABLE jobs IS 'The work queue. Finished jobs are deleted.';
COMMENT ON COLUMN jobs.payload IS 'Ids and options only. Never a credential, a link or document text.';

--rollback DROP TABLE jobs;
