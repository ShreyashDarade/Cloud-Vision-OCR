--liquibase formatted sql

--changeset foliotext:2.0-002
--comment: Create users
CREATE TABLE users (
    id                 UUID         NOT NULL,
    created_at         TIMESTAMPTZ  NOT NULL,
    email              VARCHAR(254) NOT NULL,
    email_key          VARCHAR(254) NOT NULL,
    name               VARCHAR(100) NOT NULL,
    password_hash      VARCHAR(200) NOT NULL,
    role               VARCHAR(10)  NOT NULL,
    email_confirmed_at TIMESTAMPTZ,
    auto_delete_days   INTEGER,
    default_engine     VARCHAR(60),
    CONSTRAINT pk_users PRIMARY KEY (id),
    CONSTRAINT uq_users_email_key UNIQUE (email_key),
    CONSTRAINT ck_users_role CHECK (role IN ('owner', 'member')),
    CONSTRAINT ck_users_auto_delete_days CHECK (auto_delete_days > 0)
);
COMMENT ON COLUMN users.email_key IS 'Address in lower case, so one address cannot have two accounts.';
COMMENT ON COLUMN users.password_hash IS 'Argon2id.';

--rollback DROP TABLE users;
