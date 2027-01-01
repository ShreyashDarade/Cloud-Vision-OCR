# Running Foliotext

## Private or public

A server is private unless you set `FOLIOTEXT_MODE=public`. A private one needs an invitation to join.
A public one lets anyone sign up, and refuses to start without mail, operator details and limits on
pages and storage. OpenAI keys cannot be stored on a public server, because OpenAI's agreement does
not allow passing keys to a third party.

## Back up

Back up all three together:

- the database, for example `pg_dump --format=custom foliotext`
- the `files` folder inside the data folder (the `data` volume with Docker)
- the vault folder (the `vault` volume). **Without it, stored keys cannot be opened.** Keep it apart
  from the database backup, because together they open every stored key.

Engines and work folders need no backup. Missing engines are downloaded again.

## Update

```
git pull
docker compose -f deploy/compose.yaml --env-file .env up -d --build
```

Database changes run first and work with the version before. To go back, check out the earlier
version and run the same command.

## Watch

- `GET /health/live` and `/health/ready`, on the API itself
- Metrics for Prometheus on `FOLIOTEXT_METRICS_PORT`, on the same machine only
- Logs are JSON and carry a request id. They never contain document text, file names, email addresses
  or keys.

One server is a single point of failure. For more, run two or more of each program, a managed
PostgreSQL with a standby, and shared storage.

## If a key may have leaked

1. Revoke it at the provider.
2. Remove the connection in Foliotext.
3. If the vault folder itself may have leaked, run `uv run foliotext vault new-key`.
