# Database changes

Liquibase owns every table. `uv run foliotext migrate` applies what is missing.

- One folder per release, one file per table or change: `NNN-verb-thing.sql`.
- Each changeset id is `release-NNN` and has a rollback.
- A changeset that has been released is never edited. Add a new one.
- Every table and every column that is not obvious has a comment.
- A change must work with the previous release still running: add first, remove one release later.

To undo the last change on a development database: `uv run foliotext migrate --undo 1`.
