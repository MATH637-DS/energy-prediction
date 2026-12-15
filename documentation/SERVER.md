# Collection Server

## Server info

- **What:** DigitalOcean Droplet (Ubuntu 24.04, 1 GB RAM, $6/month)
- **IP:** in the team chat (kept out of this public repo)
- **Jobs:** `collect-demand` every 15 minutes (:01, :16, :31, :46 UTC) and `submit-forecast` every hour at :51, even when nobody is logged in and after reboots
- **Model:** the active model in `modeling.py` (`ACTIVE_MODEL`), trained by hand with `train-models`
- **Code:** `/opt/energy/energy-prediction`, run as the `energy` user
- **API key:** `/opt/energy/energy-prediction/.env`
- **Server status:** each hourly curve commit also updates `docs/data/server-status.json` (latest reading, latest accepted round, accepted/failed/skipped counts, each job's last result and recent problems), built by `src/energy_prediction/status.py`
- **Dashboard curve publishing:** add `GITHUB_TOKEN` (fine-grained token with Contents read/write permission for this repository) and `GITHUB_REPOSITORY=MATH637-DS/energy-prediction` to the server's private `.env`; `GITHUB_BRANCH=main` is optional. Historical accepted forecasts are read from the checked-in receipt files by the Pages workflow.
- **Data:** `data/observations.jsonl`, `data/weather_forecasts.jsonl`, `data/collection_state.json`
- **Submissions:** `data/submissions/` (sent bundles), `data/receipts/` (API receipts), `data/submission_log.jsonl`
- **Trained models:** `artifacts/models/` (`current.json` points at the one in use)
- **Timer files:** reference copies in `deploy/`

---

## Everyday commands

Log in with `ssh root@<SERVER_IP>`. Type `exit` to leave; logging out doesn't stop anything.

### Is collection running?
```bash
systemctl list-timers energy-collect.timer --no-pager
```
- **LAST**: when it last ran (should be within the last 15 min)
- **NEXT**: when it runs next

### What happened in recent runs?
```bash
journalctl -u energy-collect.service -n 30 --no-pager
```
A healthy run looks like:
```
observations: +1 rows, cursor=3342
weather forecasts: +0 snapshots
Finished energy-collect.service - MATH637 energy data collection.
```
Only errors from today:
```bash
journalctl -u energy-collect.service --since today -p err --no-pager
```

### Run a collection right now
```bash
systemctl start energy-collect.service
```

### Look at the latest data
```bash
cd /opt/energy/energy-prediction
tail -n 1 data/observations.jsonl          # newest reading
cat data/collection_state.json             # cursor and last forecast hour
wc -l data/observations.jsonl              # number of readings (should equal the cursor)
```

### Did the last submission go through?
```bash
systemctl list-timers energy-submit.timer --no-pager
journalctl -u energy-submit.service -n 20 --no-pager
tail -n 3 /opt/energy/energy-prediction/data/submission_log.jsonl
ls /opt/energy/energy-prediction/data/receipts | tail -n 3
```
Each log line has an `outcome`: `accepted`, `skipped` (window closed or already submitted), `failed`, or `error`. `sources` shows any prediction that used the fallback (last week's value) instead of the model.

### Preview a bundle without sending it
```bash
sudo -u energy bash -c 'cd /opt/energy/energy-prediction && ~/.local/bin/uv run --frozen submit-forecast --dry-run'
```
Safe any time. Saved to `data/submissions/dry_run/` and never sent or reused.

### Retrain the model
After changing the model, or about once a week:
```bash
sudo -u energy bash -c 'cd /opt/energy/energy-prediction && ~/.local/bin/uv run --frozen train-models'
```
The next submission uses the new version automatically. To switch models, change `ACTIVE_MODEL` in `src/energy_prediction/modeling.py` on GitHub, update the server, then retrain.

### Copy data to your laptop
Run **on your laptop**:
```bash
scp root@<SERVER_IP>:/opt/energy/energy-prediction/data/observations.jsonl .
scp root@<SERVER_IP>:/opt/energy/energy-prediction/data/weather_forecasts.jsonl .
```

### Pause / resume
```bash
systemctl stop energy-collect.timer energy-submit.timer energy-curve.timer     # pause all three
systemctl start energy-collect.timer energy-submit.timer energy-curve.timer    # resume all three
```

### Server health
```bash
df -h /      # disk space
free -h      # memory
uptime       # how long since last reboot
```

### Update the code from GitHub
Saves the server's data, pulls, then puts the data back. Avoid running it between :45 and :00, when a submission may be in progress:
```bash
systemctl stop energy-collect.timer energy-submit.timer energy-curve.timer
sudo -u energy bash -c 'set -e; cd /opt/energy/energy-prediction; B=/opt/energy/data-backup-$(date +%Y%m%d-%H%M); cp -a data "$B"; git checkout -- data; git pull; cp -a "$B"/. data/; ~/.local/bin/uv sync --frozen; echo "UPDATE OK"'
systemctl start energy-collect.timer energy-submit.timer energy-curve.timer
```

---

## Getting access

**1. Make an SSH key**:
```bash
ssh-keygen -t ed25519 -C "your-name"
```
Press Enter to accept the default location, then set a passphrase.

**2. Send your public key** to whoever manages the server:
```bash
cat ~/.ssh/id_ed25519.pub
```
Copy the whole line and send it. Only send the `.pub` file.

**3. Log in:** `ssh root@<SERVER_IP>`. The first time, type `yes`, then enter your passphrase.

### Adding a person (admin)
On the server, paste their key in place of the example:
```bash
echo 'ssh-ed25519 AAAA...their key... their-name' >> /root/.ssh/authorized_keys
```

To remove someone, run `nano /root/.ssh/authorized_keys`, delete their line, then save (Ctrl+O, Enter, Ctrl+X).

---

## Don'ts

- **Don't run a plain `git pull`.** Use the update command above, or the server's newer data can be lost.
- **Don't run collection from laptops.** Everything shares the team's API limit (30/min, 5,000/day). Copy data from the server instead.
- **Don't submit from laptops.** Only the server submits. The first accepted bundle for a round is locked, so a laptop submission would block the server's for that hour.
- **Don't run `submit-forecast` without `--dry-run` by hand** unless you mean to send a real forecast for the current round.
- **Don't run `do-release-upgrade`**, even though the login message suggests it.

---

## Still to do

- [x] **Dashboard:** GitHub Pages refreshes demand from the API, backfills readings after the repository's saved cursor, and caches the updated history between hourly deployments.
- [ ] **Dashboard forecast curve:** configure the server `.env` with the GitHub publishing token and repository so the hourly `energy-curve` job updates `docs/data/model-curve.json` and triggers a Pages deployment.
- [ ] **Monitoring:** nothing alerts anyone if collection stops.
- [ ] **Backups:** the latest data exists only on the server.
- [ ] **Data to GitHub:** raw server data remains on the Droplet; the dashboard history uses the accepted receipts committed in this repository.
