-- 01_raw_tables.sql
-- Six operational source tables per project spec v1.0 (pp. 2-3).
-- Contains NO hidden generator variables (those live strictly in sim_hidden.*).

CREATE TABLE IF NOT EXISTS raw.accounts (
    account_id    VARCHAR(36)  PRIMARY KEY,
    industry      VARCHAR(64),                       -- Nullable: realistic defect (~5% missing)
    company_size  VARCHAR(32)  NOT NULL
                  CHECK (company_size IN ('startup', 'smb', 'mid_market', 'enterprise')),
    signup_date   DATE         NOT NULL
);

CREATE TABLE IF NOT EXISTS raw.users (
    user_id        VARCHAR(36) PRIMARY KEY,
    account_id     VARCHAR(36) NOT NULL REFERENCES raw.accounts(account_id),
    created_at     DATE        NOT NULL,
    deactivated_at DATE,
    CHECK (deactivated_at IS NULL OR deactivated_at >= created_at)
);

CREATE INDEX IF NOT EXISTS idx_raw_users_account_id ON raw.users(account_id);

CREATE TABLE IF NOT EXISTS raw.subscriptions (
    subscription_id VARCHAR(36)    PRIMARY KEY,
    account_id      VARCHAR(36)    NOT NULL REFERENCES raw.accounts(account_id),
    plan            VARCHAR(32)    NOT NULL
                    CHECK (plan IN ('starter', 'growth', 'pro', 'enterprise')),
    seats           INTEGER        NOT NULL CHECK (seats > 0),
    mrr             NUMERIC(12, 2) NOT NULL CHECK (mrr >= 0),
    start_date      DATE           NOT NULL,
    end_date        DATE,                            -- When this subscription row stopped applying
    renewal_date    DATE           NOT NULL,         -- Scheduled renewal date known in advance
    cancelled_at    DATE,                            -- Account departure date (label/filter ONLY)
    CHECK (end_date IS NULL OR end_date >= start_date),
    CHECK (cancelled_at IS NULL OR cancelled_at >= start_date)
);

CREATE INDEX IF NOT EXISTS idx_raw_subscriptions_account_dates
    ON raw.subscriptions(account_id, start_date, end_date);

CREATE TABLE IF NOT EXISTS raw.billing (
    invoice_id  VARCHAR(36)    PRIMARY KEY,
    account_id  VARCHAR(36)    NOT NULL REFERENCES raw.accounts(account_id),
    due_date    DATE           NOT NULL,
    paid_date   DATE,                                -- NULL = still unpaid
    amount      NUMERIC(12, 2) NOT NULL CHECK (amount >= 0)
);

CREATE INDEX IF NOT EXISTS idx_raw_billing_account_due
    ON raw.billing(account_id, due_date);

CREATE TABLE IF NOT EXISTS raw.usage_weekly (
    user_id     VARCHAR(36) NOT NULL REFERENCES raw.users(user_id),
    week_start  DATE        NOT NULL,                -- Always Monday
    events      INTEGER     NOT NULL CHECK (events >= 0),
    PRIMARY KEY (user_id, week_start),
    CHECK (EXTRACT(ISODOW FROM week_start) = 1)
);

CREATE INDEX IF NOT EXISTS idx_raw_usage_weekly_week_start
    ON raw.usage_weekly(week_start);

CREATE TABLE IF NOT EXISTS raw.support_tickets (
    ticket_id    VARCHAR(36) PRIMARY KEY,
    account_id   VARCHAR(36) NOT NULL REFERENCES raw.accounts(account_id),
    opened_at    DATE        NOT NULL,
    resolved_at  DATE,                               -- NULL = still open; late closure allowed
    priority     VARCHAR(16) NOT NULL
                 CHECK (priority IN ('low', 'medium', 'high', 'urgent')),
    CHECK (resolved_at IS NULL OR resolved_at >= opened_at)
);

CREATE INDEX IF NOT EXISTS idx_raw_support_tickets_account_opened
    ON raw.support_tickets(account_id, opened_at);
