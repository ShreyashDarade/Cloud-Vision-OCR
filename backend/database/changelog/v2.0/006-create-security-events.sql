--liquibase formatted sql

--changeset foliotext:2.0-006
--comment: Create security_events
CREATE TABLE security_events (
    id         UUID        NOT NULL,
    created_at TIMESTAMPTZ NOT NULL,
    user_id    UUID        NOT NULL,
    kind       VARCHAR(40) NOT NULL,
    ip         VARCHAR(45),
    CONSTRAINT pk_security_events PRIMARY KEY (id),
    CONSTRAINT fk_security_events_user_id FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
);
CREATE INDEX ix_security_events_user_id ON security_events (user_id, created_at);

--rollback DROP TABLE security_events;
