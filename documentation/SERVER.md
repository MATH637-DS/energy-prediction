# Collection Server

## Server info

- **What:** DigitalOcean Droplet (Ubuntu 24.04, 1 GB RAM, $6/month)
- **IP:** in the team chat (kept out of this public repo)
- **Job:** runs `collect-demand` every 15 minutes (:01, :16, :31, :46 UTC), even when nobody is logged in and after reboots
- **Code:** `/opt/energy/energy-prediction`, run as the `energy` user
- **API key:** `/opt/energy/energy-prediction/.env`
- **Data:** `data/observations.jsonl`, `data/weather_forecasts.jsonl`, `data/collection_state.json`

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

### Copy data to your laptop
Run **on your laptop**:
```bash
scp root@<SERVER_IP>:/opt/energy/energy-prediction/data/observations.jsonl .
scp root@<SERVER_IP>:/opt/energy/energy-prediction/data/weather_forecasts.jsonl .
```

### Pause / resume collection
```bash
systemctl stop energy-collect.timer     # pause
systemctl start energy-collect.timer    # resume
```

### Server health
```bash
df -h /      # disk space
free -h      # memory
uptime       # how long since last reboot
```

### Update the code from GitHub
Saves the server's data, pulls, then puts the data back:
```bash
systemctl stop energy-collect.timer
sudo -u energy bash -c 'set -e; cd /opt/energy/energy-prediction; B=/opt/energy/data-backup-$(date +%Y%m%d-%H%M); cp -a data "$B"; git checkout -- data; git pull; cp -a "$B"/. data/; ~/.local/bin/uv sync --frozen; echo "UPDATE OK"'
systemctl start energy-collect.timer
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
- **Don't run `do-release-upgrade`**, even though the login message suggests it.

---

## Still to do

- [ ] **Submission script:** `src/energy_prediction/submission/` is empty. Once it exists, add a second timer at :50 that uses the same `flock /opt/energy/api.lock`.
- [ ] **Dashboard:** GitHub Pages still builds from the repo's data, not the server's, so it doesn't show new readings.
- [ ] **Monitoring:** nothing alerts anyone if collection stops.
- [ ] **Backups:** the latest data exists only on the server.
- [ ] **Duplicates:** remove duplicate readings by `timestamp` when loading data (the script can repeat a reading if it crashes mid-run).
