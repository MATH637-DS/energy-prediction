# Server timer files

Reference copies of the systemd units running on the collection server
(see documentation/SERVER.md). The live copies are in /etc/systemd/system/.

| Unit | Runs | When (UTC) |
|---|---|---|
| energy-collect | `collect-demand` | :01, :16, :31, :46 |
| energy-submit | `submit-forecast` | :51 every hour |
| energy-curve | `forecast-curve` (1 h - 1 week curve for the dashboard, `data/curves/latest.json` and `docs/data/model-curve.json` when GitHub publishing is configured) | :08 every hour |

All three share `/opt/energy/api.lock` so they never call the API at the same time or read half-written data.

Install or update (as root on the server):

```bash
cp /opt/energy/energy-prediction/deploy/energy-*.{service,timer} /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now energy-collect.timer energy-submit.timer energy-curve.timer
systemctl list-timers 'energy-*' --no-pager
```
