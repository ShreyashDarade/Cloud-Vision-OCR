# Running Foliotext

## Private or public

A server is private unless you set `FOLIOTEXT_MODE=public`. A private one needs an invitation to join.
A public one lets anyone sign up, and refuses to start without mail, operator details and limits on
pages and storage. These stay off a public server, and are checked at every use:

- OpenAI keys, because OpenAI's agreement does not allow passing keys to a third party
- Amazon access keys, because one key opens many services
- engines whose models have a restricted licence or none
- model servers on the server's own network

## Back up

Back up all three together:

- the database, for example `pg_dump --format=custom foliotext`
- the `files` folder inside the data folder (the `data` volume with Docker)
- the vault folder (the `vault` volume). **Without it, stored keys cannot be opened.** Keep it apart
  from the database backup, because together they open every stored key.

Engines and work folders need no backup. Missing engines are downloaded again.

## Several servers

Run the API, worker and website as often as you need against one PostgreSQL. Every one must see the same
files, so give them a bucket: set `FOLIOTEXT_BUCKET_ADDRESS` to `https://host/bucket`, with its region
and keys. Amazon S3 works, and so does anything that speaks its language.

## Payments

Copy `plans.example.yaml` to `plans.yaml`, write your plans, and set `FOLIOTEXT_PADDLE_API_KEY`. With
Docker, add `-f deploy/payments.yaml` to the command. Then run `foliotext payments`. It creates the
products, prices, webhook and checkout address, and lists what Paddle lets only a person do. The same
check runs every day. A key that starts
with `pdl_sdbx_` uses test money.

A changed price applies to new customers. People who already pay keep theirs.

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
