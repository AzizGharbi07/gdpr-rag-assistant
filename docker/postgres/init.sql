-- Initialize pgvector extension and least-privilege application role.
-- Migrations run as POSTGRES_USER (rag_admin); runtime API connects as rag_app.
-- Password matches .env.example default (change_me_app); override for production deployments.

CREATE EXTENSION IF NOT EXISTS vector;

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'rag_app') THEN
        CREATE ROLE rag_app WITH LOGIN PASSWORD 'change_me_app';
    END IF;
END
$$;

GRANT CONNECT ON DATABASE gdpr_rag TO rag_app;
GRANT USAGE ON SCHEMA public TO rag_app;

-- Default privileges for tables and sequences created by rag_admin migrations.
ALTER DEFAULT PRIVILEGES IN SCHEMA public
    GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO rag_app;
ALTER DEFAULT PRIVILEGES IN SCHEMA public
    GRANT USAGE, SELECT ON SEQUENCES TO rag_app;
