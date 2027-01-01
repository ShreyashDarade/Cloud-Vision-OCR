--liquibase formatted sql

--changeset foliotext:2.0-023
--comment: Create the tables used only when payments are on
CREATE TABLE subscriptions (
    user_id     UUID        NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL,
    provider_id VARCHAR(60) NOT NULL,
    customer_id VARCHAR(60) NOT NULL,
    plan        VARCHAR(40) NOT NULL,
    status      VARCHAR(12) NOT NULL,
    period_end  TIMESTAMPTZ,
    ends        BOOLEAN     NOT NULL,
    next_plan   VARCHAR(40),
    as_of       TIMESTAMPTZ NOT NULL,
    CONSTRAINT pk_subscriptions PRIMARY KEY (user_id),
    CONSTRAINT uq_subscriptions_provider_id UNIQUE (provider_id),
    CONSTRAINT fk_subscriptions_user_id FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE,
    CONSTRAINT ck_subscriptions_status CHECK (status IN ('active', 'trialing', 'past_due', 'paused', 'canceled', 'refunded'))
);
COMMENT ON COLUMN subscriptions.ends IS 'The person cancelled, and it stops at period_end.';
COMMENT ON COLUMN subscriptions.next_plan IS 'A smaller plan chosen for the next period.';
COMMENT ON COLUMN subscriptions.as_of IS 'When the newest event used here happened. Older events are ignored.';

CREATE TABLE billing_events (
    event_id    VARCHAR(60) NOT NULL,
    event_type  VARCHAR(60) NOT NULL,
    occurred_at TIMESTAMPTZ NOT NULL,
    received_at TIMESTAMPTZ NOT NULL,
    CONSTRAINT pk_billing_events PRIMARY KEY (event_id)
);
COMMENT ON TABLE billing_events IS 'Events already handled, because Paddle may send one more than once.';

CREATE TABLE billing_catalog (
    name       VARCHAR(80)  NOT NULL,
    value      VARCHAR(300) NOT NULL,
    updated_at TIMESTAMPTZ  NOT NULL,
    CONSTRAINT pk_billing_catalog PRIMARY KEY (name)
);
COMMENT ON TABLE billing_catalog IS 'What was set up at Paddle: price ids, the public checkout token and the webhook id. No secrets.';

--rollback DROP TABLE billing_catalog;
--rollback DROP TABLE billing_events;
--rollback DROP TABLE subscriptions;
