# PostgreSQL cutover boundary

This directory is the production database contract. It contains no billing,
subscription, plan, entitlement, payment, or usage-event tables.

Before a cutover:

1. Create a PostgreSQL database with `pgvector` available and a dedicated
   non-superuser application role without `BYPASSRLS`.
2. Generate and permanently store `TENANT_NAMESPACE_UUID`; changing it breaks
   the deterministic mapping from a verified LINE source to its tenant scope.
3. Back up the existing SQLite database and Telegram attachment references.
   Use `python scripts/sqlite_backup.py <source.db> <new-backup.db>` and, before
   any import, run the optional `--restore-drill-target <new-restore.db>`.
4. Run `python scripts/postgres_migrate.py` against an empty PostgreSQL
   database, then run `python scripts/postgres_migrate.py --check`.
5. Verify every `app.rls_status` row is enabled and forced before importing
   data or starting an application process with `APP_ENVIRONMENT=production`.
   The check also requires safe non-superuser SECURITY DEFINER owners and
   explicit runtime `EXECUTE` grants for the worker control-plane functions.

Use the dedicated importer only against a verified SQLite backup and a new,
empty PostgreSQL target:

```text
python scripts/sqlite_to_postgres_import.py <verified-backup.db> --apply --json
```

It rejects unresolved tenant ownership and non-quiescent worker state, then
copies each record through an RLS tenant transaction. Do not switch the
application process until the JSON import result and per-scope reconciliation
cover notes, attachments, chunks, reminders, conversations, memories, jobs,
retrieval audit, tool audit, and temporary references.
