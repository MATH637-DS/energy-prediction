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

## What's left to build
1. **Get the file to GitHub Pages.** The dashboard bundle (`docs/data/forecasts.json`) is built by
   GitHub Actions from the API only; it can't see the Droplet. Pick one:
   - the Droplet pushes `latest.json` to the repo, or
   - the Actions job fetches it from the Droplet.

   The file contains no secrets, but keep the API key and the SSH key out of anything public.
2. **A horizon control from 1 h to 1 week**, per building, plotted against `target_time`.
3. **Label it separately from the accepted API forecasts.** The accepted 6 h and 24 h forecasts come
   from the submission receipts the dashboard already uses. The brief says accepted forecasts must
   be clearly labelled, so don't merge the two.

## Good to know
- The model is trained at fixed horizons (1, 6, 12, 18, 24, then every 24 h up to 168 h). The hours in
  between are linearly interpolated.
- Weather forecasts only reach about 153 h ahead. For the last ~15 h of the curve, the temperature
  input is the same hour one day earlier.
- `generated_at` shows how fresh the curve is. If it's more than about 2 h old, the hourly job has
  probably stopped. Worth showing on the status panel.
- Code: `src/energy_prediction/curve.py` (writer) and `deploy/energy-curve.{service,timer}` (schedule).
