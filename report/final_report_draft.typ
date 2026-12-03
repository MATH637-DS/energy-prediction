#set document(title: "Forecasting campus electricity demand")
#set page(paper: "us-letter", margin: (x: 0.95in, y: 0.85in), numbering: "1")
#set text(size: 11pt)
#set par(leading: 0.65em)
#set heading(numbering: none)

#text(size: 19pt, weight: "bold")[Forecasting campus electricity demand]

MATH 637 · University of Delaware · December 1, 2026 \
John Henry Cooper, Connor Vitz, Gabriel Dokus, Hayden Taylor, and Om Patel

= Forecast design

Each hour, we forecast instantaneous demand in kilowatts for five simulated campus buildings exactly 6 and 24 hours ahead. The simulation uses real Delaware weather. On a chronological holdout, linear regression reduced mean absolute error from 26.9 to 18.8 kW at 6 hours compared with repeating the previous week's demand. At 24 hours, its advantage narrowed to 0.3 kW, and the weekly baseline made smaller errors at Gore Hall and Lil Bob Gym.

== What the model could know

We sorted the observations in UTC and checked for duplicate timestamps and alignment to the 15-minute grid. For a noon forecast round, we set the decision time to 11:55 and the last possible input reading to 11:45. A reading qualified only if its demand had been published and its weather had been observed and received by 11:55. The two targets were demand at 18:00 that day and noon the next day. We scored only live, scorable targets with finite demand for all five buildings.

Each quarter-hour contributed seven inputs: five demand readings, observed outdoor temperature, and a flag identifying stale observations. A full day supplied 672 inputs. The demand history captures daily routines and changes shared across buildings. Temperature gives context for heating demand, and the flag identifies carried-forward readings. Training retained flagged history but dropped windows with missing, late, or nonfinite inputs. One absent quarter-hour can therefore remove a full day of overlapping forecast windows.

== Model choices and updates

We prepared 6- and 24-hour histories for the 6-hour target and a 24-hour history for the day-ahead target. We evaluated the four saved models with a common 24-hour history. For each horizon, ordinary least squares estimated a separate linear combination of inputs for each building. A second model shared a hidden layer of 32 rectified linear units across five outputs, allowing nonlinear responses. We standardized inputs on the training set and trained the network with Adam for 1,000 epochs to minimize mean squared error. Both models predicted their target directly.

The team extended the initial 6-hour fits to 24 hours and saved a model and scaler for each fit. The weights stayed fixed throughout the holdout. A subsequent ridge-regression experiment fitted separate building and horizon models using local hour, weekday or weekend, forecast temperature, and demand lags. It selected the penalty within each training fold and refitted as the training window expanded. That experiment is on a development branch. The dashboard uses the four original fits, and the project records no scheduled retraining.

#pagebreak()
= Accuracy on future hourly rounds

For each horizon, the first 80% of eligible hourly origins determined the training period. We fitted on all eligible quarter-hour windows before the test boundary whose target had already been published by the first test cutoff. This left 1,643 training windows at 6 hours and 1,515 at 24 hours. We evaluated the remaining hourly origins in order. The 6-hour holdout ran from November 15 at 15:00 through November 20 at 01:00 UTC. The 24-hour holdout ran from November 15 at 01:00 through November 19 at 07:00 UTC.

For each target, the weekly baseline used the same building's live reading exactly 168 hours earlier, provided it had been published by the decision time. We compared all three methods on the same targets within each horizon. This retained 100 of 105 hourly origins at 6 hours (500 predictions per method) and 98 of 101 at 24 hours (490 predictions per method).

#figure(
  table(
    columns: (1.65fr,) + (1fr,) * 6,
    align: (left,) + (right,) * 6,
    stroke: none, inset: (x: 4pt, y: 4pt),
    table.header([], table.cell(colspan: 3, align: center)[*6 hours ahead*], table.cell(colspan: 3, align: center)[*24 hours ahead*],
      [*Building*], [Weekly], [Linear], [Network], [Weekly], [Linear], [Network]),
    table.hline(),
    [Gore Hall], [22.8], [26.4], [24.1], [22.7], [37.8], [41.7],
    [Brown Hall], [45.0], [21.9], [22.5], [44.5], [29.7], [41.2],
    [Building X], [12.4], [10.6], [20.9], [12.2], [11.8], [49.4],
    [Lil Bob Gym], [30.6], [23.0], [22.0], [30.4], [35.1], [29.9],
    [Morris Library], [23.5], [12.4], [15.3], [23.3], [17.1], [33.7],
    table.hline(),
    [*Pooled MAE*], [26.9], [18.8], [21.0], [26.6], [26.3], [39.2],
    [*Pooled RMSE*], [32.9], [24.5], [28.5], [32.6], [35.3], [48.4],
  ),
  caption: [Held-out errors in kW. Building rows show mean absolute error (MAE). Pooled scores weight each building and scored hour equally. Root mean squared error (RMSE) gives more weight to large misses.],
)

Brown Hall contributed the largest 6-hour gain over the weekly baseline, about 23 kW per forecast with linear regression. Gore Hall favored the weekly baseline at both horizons, consistent with its strong weekly schedule. The gym favored the network at both horizons, although its day-ahead advantage over the baseline was only 0.5 kW. Building X had the smallest linear errors and the largest day-ahead network error. These results support linear regression as a 6-hour default. At 24 hours, model choice depends on the cost of large errors: the weekly baseline had the lowest pooled RMSE.

The 90th percentile of absolute linear-model error across buildings rose from 38.0 kW at 6 hours to 60.3 kW at 24 hours. These empirical values describe the test period. Adjacent forecasts share most of their input history, the holdouts cover only a few days, and the two horizons cover slightly different hours. A longer evaluation across whole weeks would be needed to calibrate prediction intervals or verify a building-specific model choice on fresh data.

#pagebreak()
= Weather, schedules, and missing readings

Across 23 days in the exploratory analysis, a 1 °C lower daily mean temperature was associated with 9.0 kW higher mean demand at Brown Hall and 6.6 kW higher at the gym. Repeating a warmer week's demand can therefore miss a colder week's load. The four evaluated models used historical temperature. Adding a forecast for the target hour could help anticipate a front, but it introduces weather error: archived temperature forecasts had MAE of about 1.3 °C at both horizons. Any evaluation of this feature must use a forecast received by the decision time.

Gore Hall averaged 138 kW on weekdays and 95 kW on weekends. Its morning rise and the library's shifted from 12:00 to 13:00 UTC when daylight saving time ended. Local time can preserve this schedule across clock changes. A holiday closure or a new operating schedule could still invalidate historical patterns. The October–November record gives little evidence about breaks or summer cooling. Missing and stale data also limit the comparison: excluding an outage from scoring can make accuracy on the remaining hours look better than the service users experience.

= Collection, submission, and reliability

A systemd timer on an Ubuntu server runs the authenticated collector every 15 minutes, one minute after each quarter-hour. It pages through observations in batches of up to 96, appends them to a JSON Lines archive, and saves the cursor after each page. It also requests weather forecasts as of each UTC hour. Requests are spaced 2.1 seconds apart. The collector allows five attempts for temporary failures and honors the API's retry delay for rate limits. After an interruption it resumes from the saved cursor. A crash between append and checkpoint can repeat a page.

The archived period from October 27 at 20:15 to November 20 at 17:00 UTC contained 2,291 unique readings out of 2,292 expected. Of these, 2,244 were live and scorable and 47 were stale. Backfilling can close a gap after a missed poll, so this measures archive completeness. Timer history and the system journal support manual monitoring. The dashboard can interpolate one missing input quarter-hour and flag it as stale. The holdout used complete windows, so its errors do not measure that fallback.

The hourly submission worker is still pending. The API requires the worker to read the open round from `GET /v1/status`, save one versioned bundle with all ten predictions, and post it to `/v1/predictions` during the 15 minutes before the origin. The first accepted bundle locks the round. An identical retry recovers its receipt if the reply is lost. The published dashboard reads a static bundle regenerated from repository data. Its saved bundle contains no accepted forecasts or scoreboard results, so live submission coverage and on-time acceptance cannot yet be estimated.

== Team contributions

John Henry Cooper implemented demand collection, analyzed building schedules and weather, and developed the ridge experiment. Gabriel Dokus built the training windows, chronological splits, and linear and neural models. Connor Vitz set up and documented the collection server. Hayden Taylor implemented the forecast dashboard. Om Patel prepared the project reports. AI assisted with drafting and recomputing the holdout comparison from the saved models, test windows, and timestamped observations.
