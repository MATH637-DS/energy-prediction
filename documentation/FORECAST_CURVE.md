# Forecast curve (1 h – 1 week) for the dashboard

## Where it is
Every hour at **:08 UTC**, the Droplet writes a fresh curve for all five buildings to:

```
/opt/energy/energy-prediction/data/curves/latest.json
```

- The file is overwritten every hour; no history is kept.
- `data/` is git-ignored, so the file exists **only on the Droplet**, not in the repo.
- To grab a copy for testing:
  `scp root@<SERVER_IP>:/opt/energy/energy-prediction/data/curves/latest.json .`

## Format
```json
{
  "origin": "2026-12-13T00:00:00Z",
  "generated_at": "2026-12-13T00:12:41Z",
  "model_version": "ridge-20261213-0011",
  "forecasts": [
    {"building": "classroom", "horizon_hours": 1, "target_time": "2026-12-13T01:00:00Z", "demand_kw": 111.51}
  ]
}
```

- `forecasts` has **840 rows**: 5 buildings × horizons 1–168 h.
- `building` uses the API ids: `classroom`, `residence`, `laboratory`, `recreation`, `library`.
- All times are UTC.
- `demand_kw` can be `null` if an input was missing. Show a gap, not a zero.

## GitHub Pages publishing
The Pages workflow cannot read files directly from the Droplet. When
`GITHUB_TOKEN` and `GITHUB_REPOSITORY` are configured in the Droplet's private
`.env`, the hourly curve job publishes the latest curve to
`docs/data/model-curve.json`. It also publishes accepted 6 h and 24 h
submission bundles as monthly snapshots under `docs/data/submission-history/`,
so the dashboard can show older scored forecasts than the API's recent list.

The dashboard already has a 1 h–168 h horizon control and labels the Ridge
curve separately from API-accepted forecasts. It also reads historical
accepted submissions from the checked-in `data/receipts/` files, independently
of the curve publishing token.

## Server status
The same commit also updates `docs/data/server-status.json`, a short health
summary from `src/energy_prediction/status.py`: the latest reading and weather
forecast, the latest accepted round and model version, counts of accepted,
failed and skipped submissions, each timer job's last run and result, and the
last 10 problems (failed runs, retries or backup predictions). If the summary
can't be built, it contains an `error` field instead and the curve still
publishes.

## Good to know
- The model is trained at fixed horizons (1, 6, 12, 18, 24, then every 24 h up to 168 h). The hours in
  between are linearly interpolated.
- Weather forecasts only reach about 153 h ahead. For the last ~15 h of the curve, the temperature
  input is the same hour one day earlier.
- The dashboard displays `generated_at` and flags curves more than 2 h old as stale.
- Code: `src/energy_prediction/curve.py` (writer) and `deploy/energy-curve.{service,timer}` (schedule).
