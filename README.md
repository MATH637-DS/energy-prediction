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
[`docs/data/model-curve.json`](docs/data/model-curve.json). The hourly curve
job needs a fine-grained GitHub token with **Contents: read and write** for
this repository, configured privately on the server as `GITHUB_TOKEN`, plus
`GITHUB_REPOSITORY=MATH637-DS/energy-prediction` (and optionally
`GITHUB_BRANCH=main`). The resulting commit triggers a Pages deployment. The
dashboard slider controls how far ahead of the model's current origin the
forecast line is shown. These curve forecasts are separate from API-accepted
submissions, which remain limited to the API's 6- and 24-hour targets.
Because GitHub Pages is public, the team's accepted predictions and matched
actuals included in the bundle will be public too. API keys are used only by
the workflow and are never included in the published site.

Before the first run, add the team key in **Settings → Secrets and variables →
Actions → New repository secret** with the name `API_KEY`. If needed, set
`API_BASE_URL` as a repository variable to override the default API URL, and
`API_TEAM_ID` as a repository variable if the workflow cannot match the team
listed in the API status response to its scoreboard entry. Do not put the API
key in a repository variable, a data file, or browser code.

Each refresh uses three fixed authenticated read requests plus one request per
page of new observations; a one-time backfill may need several pages. The
history cache keeps subsequent hourly refreshes to the new observations only.
This uses the team's shared API quota; the hourly schedule is about 96 requests
per day once caught up.
To generate the bundle locally, set `API_KEY` in your environment and run:

```bash
API_KEY=... uv run --frozen python -m energy_prediction.dashboard
```

The dashboard overlays API-accepted forecast markers on observed demand when
the target reading is available, and lists accepted predictions with matched
actuals. The accuracy and coverage section uses the API scoreboard's rolling
seven-day results, including its published coverage ratios and horizon-specific
summaries. The horizon cards show overall results; the building table reports
both horizons combined, matching the breakdown the API provides. The page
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
