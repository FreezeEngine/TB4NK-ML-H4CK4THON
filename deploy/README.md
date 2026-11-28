# Retraining on s0

The dashboard remains on CapRover and deploys from GitHub `main`. Its Nginx resolves `backend-api:8000` on `captain-overlay-network`. Run `compose.s0.yml` from a release checkout on s0 as a separate `tbank-retrain` project. Only the API joins the CapRover network; the worker, RabbitMQ and ClickHouse are on the private Compose network. No ports are published.

Set `RETRAIN_RELEASE` to the release commit and `RETRAIN_TRANSACTIONS` to the absolute path of the synthetic `transactions.csv` extracted from the hackathon archive. The file is intentionally not in Git. In a root-only env file set `RABBITMQ_PASSWORD` and `CLICKHOUSE_PASSWORD` to independently generated hex passwords and `RETRAIN_OPERATOR_TOKEN` to the demo operator credential. Keep the database credentials stable across releases; they initialize persistent services. The dashboard and version history are public; dataset upload, retraining and activation require the operator token in the Dataset Manager.

Before starting Compose, put a hard link to the CSV in the release checkout with `ln "$RETRAIN_TRANSACTIONS" hackathon_cashback/transactions.csv` (or copy it if the paths are on different filesystems). The nested read-only bind needs an existing mount target.

```sh
docker compose --env-file /opt/tbank-retrain/retrain.env -f deploy/compose.s0.yml config --quiet
docker compose --env-file /opt/tbank-retrain/retrain.env -f deploy/compose.s0.yml up -d --build --wait
curl --fail https://tbank-demo.s0.cc-data.ru/api/health
curl --fail https://tbank-demo.s0.cc-data.ru/api/versions
```

The Compose volumes `state`, `rabbitmq` and `clickhouse` persist across updates. The dashboard uses the active version from the backend and falls back to its bundled baseline when that backend is unavailable. To stop the retraining stack, run `down` without `-v`; the dashboard stays online. For a backend rollback, reuse the previous release directory and `RETRAIN_RELEASE` with the existing env and volumes.
