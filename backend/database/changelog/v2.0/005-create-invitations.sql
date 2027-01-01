--liquibase formatted sql

--changeset foliotext:2.0-005
--comment: Create invitations
CREATE TABLE invitations (
    id         UUID        NOT NULL,
    created_at TIMESTAMPTZ NOT NULL,
    created_by UUID        NOT NULL,
    email      VARCHAR(254),
    token_hash BYTEA       NOT NULL,
    expires_at TIMESTAMPTZ NOT NULL,
    used_at    TIMESTAMPTZ,
    CONSTRAINT pk_invitations PRIMARY KEY (id),
    CONSTRAINT uq_invitations_token_hash UNIQUE (token_hash),
    CONSTRAINT fk_invitations_created_by FOREIGN KEY (created_by) REFERENCES users (id) ON DELETE CASCADE
);
COMMENT ON COLUMN invitations.email IS 'When set, only this address can use the invitation.';

--rollback DROP TABLE invitations;
