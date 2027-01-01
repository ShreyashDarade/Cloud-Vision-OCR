--liquibase formatted sql

--changeset foliotext:2.0-020
--comment: Keep the models each connection can use
ALTER TABLE connections ADD COLUMN models JSONB NOT NULL DEFAULT '[]';
COMMENT ON COLUMN connections.models IS 'Ids and names the provider listed when the connection was last checked.';

--rollback ALTER TABLE connections DROP COLUMN models;
