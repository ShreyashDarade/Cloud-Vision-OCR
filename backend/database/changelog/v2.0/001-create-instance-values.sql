--liquibase formatted sql

--changeset foliotext:2.0-001
--comment: Create instance_values
CREATE TABLE instance_values (
    name  VARCHAR(40)  NOT NULL,
    value VARCHAR(200) NOT NULL,
    CONSTRAINT pk_instance_values PRIMARY KEY (name)
);
COMMENT ON TABLE instance_values IS 'Facts about this installation, such as the fingerprint of its setup code.';

--rollback DROP TABLE instance_values;
