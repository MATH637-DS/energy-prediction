# energy-prediction

## Project Description
This project focuses on predicting energy demand of five University of Delaware Buildings

| Building   | API ID     | Type               |
|------------|------------|--------------------|
| Gore Hall  | classroom  | Classroom building |
| Brown Hall | residence  | Residence hall     |
| Building X | laboratory | Research laboratory|
| Lil Bob Gym| recreation | Recreation center |
| Morris Library| library | Library |

To do so, we rely on historical data from the provided API:
<https://math637-energy-api.dominique637.workers.dev/>

We use a collection of different learning methods to make our predicitons

## Project Setup
This project uses Python >=3.12
1. **Clone the repository**
```bash
git clone https://github.com/jhcooper/energy-prediction.git

```
2. **Install uv**

- macOS: `brew install uv`
- macOS/Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`
- Windows: `powershell -c "irm https://astral.sh/uv/install.ps1 | iex"`
- Any OS (fallback): `pip install uv`

3. **Sync Project**
```bash
cd energy-prediction 
uv sync
```

### Notes on UV

UV is a useful all-in-one tool that's used to manage python projects. It provides package installation, dependency version control, and virtual environment managemnet in a single package thats very quick and easy to use. 

#### 1. Adding Dependencies
To install a new library(s) in the project, you use `uv add`, i.e.
 ```bash
 uv add pandas numpy scikit-learn
```
uv will automatically resolve version conflicts and add all dependencies to [uv.lock](uv.lock) to make sure that all team members have exactly the same versions.
#### 2. Syncing After A Pull
uv does this automatically when using `uv run`, but it doesnt hurt to do at the beginning of a session since it only takes seconds. running `uv sync` after pulling, i.e.
```bash
git pull origin main
uv sync
```
makes sure that any dependencies added by someone else are downloaded in your environment

#### 3. Running A Script
Pretty Simple, just use
```bash
uv run path-to-file.py
```

## Connecting to the API
To connect to the API you need to create a .env file and add the API key from email. You can do so by copying .env.example
```bash
cp .env.example .env
nano .env
```
or just create the file yourself, and add/replace
```text
API_KEY=YOUR_API_KEY
```

## Collection Server
An always-on server collects API data every 15 minutes, so you don't need to run
`collect-demand` yourself. Please don't run it from your laptop, since every run counts
against the team's shared API limit. For access, everyday commands, and updating the
server's code, see [documentation/SERVER.md](documentation/SERVER.md).
The server's IP is in the team chat.

## Forecast dashboard
The static website in [`docs/`](docs/) is deployed to GitHub Pages by the
workflow in [`.github/workflows/pages.yml`](.github/workflows/pages.yml). In
the repository settings, set **Pages → Build and deployment → Source** to
**GitHub Actions**. The first deployment runs after a push to `main` that
changes the website, trained artifacts, observations, or dashboard generator;
it can also be started manually from the Actions tab.

The Pages workflow refreshes its public, static data bundle from the API every
hour and when manually dispatched. It retrieves your recent accepted
submissions, actual demand readings, current status, and scoreboard metrics,
then publishes them in [`docs/data/forecasts.json`](docs/data/forecasts.json).
It backfills observations after the latest saved API cursor, and caches the
updated observation history between workflow runs so the initial gap is not
downloaded repeatedly. Each run also merges in the checked-in observation
snapshot so a restored cache cannot hide newer repository data.

The collection server also publishes its 1–168-hour Ridge forecast curve to
[`docs/data/model-curve.json`](docs/data/model-curve.json) and its job results
to `docs/data/server-status.json`. The dashboard counts failed runs,
recoveries and runs using backup forecasts during the 24 hours ending at
the status snapshot. It lists up to ten recent errors from that period.
The **Error history** table at the bottom searches all retained collection
failures and submission errors, including submissions accepted after retries.
Each row represents one run. Missing or stale reports are flagged separately.
The hourly curve job needs a fine-grained GitHub token with **Contents: read and write**
for this repository, configured privately on the server as `GITHUB_TOKEN`, plus
`GITHUB_REPOSITORY=MATH637-DS/energy-prediction` (and optionally
`GITHUB_BRANCH=main`).
Because GitHub Pages is public, the team's accepted predictions and matched
actuals included in the bundle will be public too. API keys are used only by
the workflow and are never included in the published site.

Before the first run, add the team key in **Settings → Secrets and variables →
Actions → New repository secret** with the name `API_KEY`. If needed, set
`API_BASE_URL` as a repository variable to override the default API URL, and
`API_TEAM_ID` as a repository variable if the workflow cannot match the team
listed in the API status response to its scoreboard entry. Do not put the API
key in a repository variable, a data file, or browser code.

Each refresh normally uses three authenticated reads plus one per page of
new observations. Pages merges the checked-in `data/receipts/` with the ten
latest API submissions. The existing Pages cache file
(`.dashboard-cache/observations.jsonl`) holds readings, accepted forecasts
and confirmed empty rounds. The collector's raw observation file remains
unchanged. The exporter looks up missing rounds between
accepted submissions by origin, newest first, at most 90 per run and three
seconds apart. Confirmed empty rounds are remembered. Interrupted lookups
resume on later deployments. The cache stays outside the public site.
To generate the bundle locally, set `API_KEY` in your environment and run:

```bash
DASHBOARD_HISTORY_FILE=.dashboard-cache/observations.jsonl \
  uv run --frozen python -m energy_prediction.dashboard
```

The accepted table lists the newest targets first. Filter by matched,
pending or excluded readings and use **Show more** to inspect older rounds.
The API scoreboard supplies the seven-day period, coverage, and aggregate
results. For each building and horizon, the exporter matches receipts to
scorable readings by building and target time. It computes MAE, RMSE and
sample size over the same origin window. The dashboard flags any difference
between the matched count and the official scored count. The page
reloads the deployed data bundle every five minutes; newly fetched API data
appears after the next workflow deployment.

## Repository Structutre
  1. **/artifacts:** for saved models once we start training
  2. **/backend:** for any API interaction scripts, **/collection** for pulling **/submission** for result submision
  3. **/docs:** static forecast dashboard and GitHub Pages data
  4. **/data:** route data pulled from the api here. going to create subdirectories for weather/power/forecast
  5. **/documentation:** api guide, project description, etc.
  6. **/logs:** route error logs etc.
  7. **/report:** stuff for the final report.
