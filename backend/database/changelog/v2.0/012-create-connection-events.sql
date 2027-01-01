--liquibase formatted sql

--changeset foliotext:2.0-012
--comment: Create connection_events
CREATE TABLE connection_events (
    id            UUID        NOT NULL,
    created_at    TIMESTAMPTZ NOT NULL,
    user_id       UUID        NOT NULL,
    connection_id UUID        NOT NULL,
    action        VARCHAR(20) NOT NULL,
    job_id        UUID,
    CONSTRAINT pk_connection_events PRIMARY KEY (id),
    CONSTRAINT fk_connection_events_user_id FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE,
    CONSTRAINT ck_connection_events_action CHECK (action IN ('created', 'opened', 'refused', 'rewrapped', 'removed'))
);
CREATE INDEX ix_connection_events_user_id ON connection_events (user_id, created_at);
COMMENT ON TABLE connection_events IS 'Every time a stored credential was created, opened or removed. Kept after the connection is gone.';

--rollback DROP TABLE connection_events;
