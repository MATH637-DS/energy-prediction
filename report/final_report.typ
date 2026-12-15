#set document(
  title: "Forecasting Campus Electricity Demand",
  author: ("John Henry Cooper", "Connor Vitz", "Gabriel Dokus", "Hayden Taylor", "Om Patel"),
)
#set page(paper: "us-letter", margin: (x: 0.9in, y: 0.85in), numbering: "1")
#set text(size: 12pt)
#set par(leading: 0.66em)
#set heading(numbering: none)
#let ink = rgb("#18485a")
#show heading.where(level: 1): set text(fill: ink)
#show heading.where(level: 2): set text(size: 14pt)
#show figure.caption: set text(size: 10.5pt, fill: rgb("#374b55"))
#show link: underline
#show raw: set text(size: 10pt)
#let tab(cols, heads, ..cells) = {
  set text(size: 11pt)
  table(
    columns: cols,
    align: (x, y) => if x == 0 or cols.len() == 2 { left } else { right },
    inset: (x: 6pt, y: 5pt),
    stroke: none,
    fill: (x, y) => if y == 0 { rgb("#e6eff1") },
    table.header(..heads.map(h => strong(h))),
    table.hline(stroke: 0.6pt + ink),
    ..cells,
    table.hline(stroke: 0.6pt + ink),
  )
}

// Enlarge the panels discussed in the text. The frame is in source-image pixels.
#let chart(path, dimensions, frame, caption) = figure(
  layout(size => {
    let (source-width, source-height) = dimensions
    let (x, y, w, h) = frame
    let unit = size.width / w
    block(width: size.width, height: unit * h, clip: true,
      place(top + left, dx: -x * unit, dy: -y * unit,
        image(path, width: source-width * unit, height: source-height * unit)))
  }),
  caption: caption,
)

#text(size: 25pt, weight: "bold")[Forecasting Campus Electricity Demand]

MATH 637 · University of Delaware · Team 5 · December 11, 2026

John Henry Cooper, Connor Vitz, Gabriel Dokus, Hayden Taylor, and Om Patel

= Findings

Each hour, we predicted how much electrical power five campus buildings would draw exactly 6 and 24 hours later. The project API simulated demand using real Delaware weather. For example, before noon, we were required to submit ten predictions: five forecasting demand at 6 p.m. that day and five forecasting demand at noon the following day, one for each building at each forecasting horizon.

For the week ending December 11, we achieved 100% coverage by submitting all 1,500 eligible predictions. Our forecasts had an average MAE of 9.02 kW, approximately 42% lower than the scoreboard’s weekly baseline of 15.65 kW. The weekly baseline typically uses each building’s observed electricity demand from the corresponding time one week earlier as its prediction.
#figure(tab((2fr, 1fr, 1fr), ([Evaluation and method], [6-hour MAE], [24-hour MAE]),
  [Backtest · Weekly baseline], [33.57~kW], [33.57~kW],
  [Backtest · Ridge regression], [9.63~kW], [10.82~kW],
  [Live · API baseline], [16.18~kW], [15.06~kW],
  [Live · Our submissions], [9.34~kW], [8.67~kW]),
  caption: [Mean absolute error (MAE) across the five buildings. Each pair of rows compares forecasts for the same targets within that evaluation. The backtest and live results cover different weeks.],
)

== What helped us predict demand

Gore Hall followed a regular weekday schedule, while Brown Hall’s demand changed considerably with temperature. Although the weekly baseline captured recurring patterns in electricity demand, it was less reliable when weather conditions differed significantly from those of the previous week. We used ridge regression to estimate the relative influence of building schedules, forecasted temperatures, and recent electricity demand for each building and forecasting horizon.

Our ridge regression model beat the weekly baseline in all five backtest periods, for every building, and at both the 6-hour and 24-hour horizons. In live use, Brown Hall still had the largest average error at 12.83~kW. Gore Hall had the smallest at 7.22~kW. These differences highlight the importance of evaluating forecasting performance at the building level, as the overall MAE of 9.02~kW masks considerable variation in prediction accuracy.

#pagebreak()
= Data Preparation

The API provided a reading every 15 minutes for Gore Hall, Brown Hall, Building~X, Lil Bob Gym and Morris Library. Each record included the demand for all five buildings, observed weather, a timestamp, a publication time, and a flag indicating whether the API could score that reading. Our target was instantaneous demand in kilowatts (kW) at the specified horizon. 

#figure(tab((1.55fr, 1.25fr, 1fr, 1fr), ([Building], [Building use], [Mean (kW)], [SD (kW)]),
  [Gore Hall], [Classroom], [127.12], [62.25],
  [Brown Hall], [Residence], [214.34], [54.18],
  [Building~X], [Laboratory], [267.98], [13.28],
  [Lil Bob Gym], [Recreation], [163.96], [41.77],
  [Morris Library], [Library], [157.63], [48.57]),
  caption: [Mean and standard deviation of demand across the 2,291 readings in our initial analysis, October 27 through November 20.],
)

== Preparing the readings

We standardized the observed timestamps, sorted the records chronologically, and verified that observations aligned with the 15-minute sampling grid. The ridge pipeline removed identical copies of a record and stopped with an error if two records for the same timestamp disagreed; none did. The scripts used for the initial models rejected any repeated timestamp. Historical input windows were constructed using exact timestamps rather than row positions to preserve temporal consistency despite missing observations. Incomplete training windows were excluded. For later models, we also derived calendar features, including the hour of the day, day of the week, and weekend indicators, using local Eastern Time.

From October 27 through December 1, we had 3,366 of the 3,367 expected timestamps. The only missing reading was at 9~p.m. on November 19, campus time. An additional 60 records had weather observations more than 90 minutes old. Although these records still contained demand values that we could use as historical inputs, the API marked them as stale and excluded them from scoring. This left 3,306 eligible target timestamps.

== How we measured accuracy

We compared each prediction with the actual demand at the target time. Mean absolute error (MAE) tells us how far off we were on average. Root mean squared error (RMSE) gives more weight to large misses. Both are measured in kW.

We first tested linear regression and a neural network on targets from November 15–20. We then tested ridge regression on later targets beginning November 21. In each comparison, we scored the weekly baseline on the same targets as the models. The final results come from the API’s seven-day evaluation of our live submissions.

#pagebreak()
= How Demand Changed Throughout the Week

We grouped the readings by campus hour and separated weekdays from weekends. Gore Hall and Brown Hall showed why we needed to account for both the time of day and the type of building.

#chart("eda/figures/02_hourly_profile.png", (1609, 777), (0, 119, 1082, 325),
  [Average demand at Gore Hall (left) and Brown Hall (right) by hour. Blue shows weekdays and orange shows weekends. The vertical scales differ.])

At Gore Hall, weekday demand more than doubled around 8~a.m. and fell sharply around 6~p.m. We saw little of that morning rise on weekends. Morris Library had a similar increase around 8~a.m., but its demand stayed high until about 10~p.m. The readings suggest different operating schedules.

#figure(tab((1.45fr, 1fr, 1fr, 1fr, 1fr),
  ([Building], [Weekday kW], [Weekend kW], [Daily corr.], [Weekly corr.]),
  [Gore Hall], [138.0], [95.0], [0.73], [0.88],
  [Brown Hall], [209.7], [227.9], [0.81], [0.66],
  [Building~X], [268.4], [266.7], [0.36], [0.24],
  [Lil Bob Gym], [158.2], [180.8], [0.66], [0.71],
  [Morris Library], [159.0], [153.7], [0.92], [0.81]),
  caption: [Weekday and weekend means from the initial analysis. The last two columns show the correlation between demand and the same building’s demand 24 or 168 hours earlier.],
)

On weekends, Brown Hall and the gym had an average demand approximately 18 and 23~kW higher, respectively, than on weekdays. Building~X exhibited the smallest difference in average demand between weekdays and weekends. Although Building~X had the highest average demand, its standard deviation was the lowest of the five buildings.

For Gore Hall, electricity demand was more strongly correlated with demand at the same time one week earlier. We included both historical demand features in our final ridge regression models, allowing each model to estimate their relative importance.

#pagebreak()
= Temperature and Forecast Accuracy

We compared each building’s daily average demand with the daily average outdoor temperature. We included the 23 days in our initial analysis that had at least 90% of their expected readings.

#chart("eda/figures/05_temperature_response.png", (1605, 774), (0, 116, 1066, 326),
  [Daily demand and observed temperature at Gore Hall (left) and Brown Hall (right). Each point represents one day. The lines show the fitted relationship for each building.])

A 1~°C drop in average temperature was associated with 9.02~kW more demand at Brown Hall, a 6.62~kW increase at Lil Bob Gym, a 4.43~kW at Morris Library, a 2.60~kW at Gore Hall, and a 1.84~kW at Building~X. Temperature alone explained about 98% of the variation in Brown Hall’s daily averages, while it explained only 14% of the variation for Gore Hall.

The relationship between temperature and electricity demand at Brown Hall is illustrated by observations from two consecutive Sundays, November 15 and November 22. As the average daily temperature increased from 6.7 °C to 14.6 °C, average electricity demand decreased from 251 kW to 181 kW. Despite both observations occurring on the same day of the week, the weekly baseline would have overestimated demand on November 22 by approximately 70 kW on average. This example, drawn from the extended dataset through December 1, demonstrates the importance of incorporating temperature into our forecasting models.
== How accurate were the weather forecasts?

Since the actual temperature at the target hour was unknown at the time of prediction, our final ridge regression models relied on temperature forecasts. To assess their accuracy, we compared the archived 6-hour and 24-hour temperature forecasts with the corresponding observed temperatures.

#figure(tab((1.15fr, 0.9fr, 1fr, 1fr, 1fr),
  ([Lead time], [Matches], [Bias (°C)], [MAE (°C)], [RMSE (°C)]),
  [6 hours], [566], [−0.39], [1.28], [1.61],
  [24 hours], [548], [−0.28], [1.27], [1.61]),
  caption: [Weather forecasts through November 20. Negative bias means the forecasts were too cold on average.],
)

Temperature forecast errors were similar across both forecasting horizons. However, given Brown Hall’s greater sensitivity to temperature, an error in the temperature forecast could have a larger impact on its demand predictions than on those for Building~X. To quantify the impact of temperature forecast errors on demand prediction accuracy, we would need to generate predictions using observed temperatures in place of forecasted temperatures and compare the resulting errors.

#pagebreak()
= Training and Testing the Initial Models

We first tested whether a full day of recent observations could improve upon the weekly baseline. We prepared both 6-hour and 24-hour historical input windows for the 6-hour forecasting horizon. All four models compared here used 24 hours of history. Each of the 96 quarter-hour observations contributed five demand readings, the observed temperature, and a binary indicator for stale data, giving us 672 input features.

We retained stale observations as inputs but excluded windows containing missing observations or readings unavailable at the submission deadline. A single missing quarter-hour observation could invalidate up to 96 overlapping input windows. We standardized the inputs using statistics derived exclusively from the training data. For each forecasting horizon, we trained a linear regression model and a neural network to predict demand for all five buildings. The neural network consisted of a single hidden layer of 32 neurons with ReLU activation and an output layer of five neurons. We trained it for 1,000 epochs using the Adam optimizer with a fixed learning rate of 0.01 to minimize mean squared error.

We established a chronological train-test boundary at the 80% mark of the eligible hourly prediction rounds. Training examples were generated at 15-minute intervals, provided that their target observations had been published before the first test submission deadline. This resulted in 1,643 training examples for the 6-hour horizon and 1,515 for the 24-hour horizon. We evaluated all three forecasting methods on a common subset of hourly test rounds: 100 of the 105 rounds for the 6-hour horizon and 98 of the 101 rounds for the 24-hour horizon.

#figure({
  set text(size: 10.5pt)
  table(
    columns: (1.55fr,) + (1fr,) * 6,
    align: (left,) + (right,) * 6,
    stroke: none, inset: (x: 3pt, y: 4pt),
    fill: (x, y) => if y < 2 { rgb("#e6eff1") },
    table.header([], table.cell(colspan: 3, align: center)[*6 hours ahead*], table.cell(colspan: 3, align: center)[*24 hours ahead*],
      [*Building*], [Weekly], [Linear], [Network], [Weekly], [Linear], [Network]),
    table.hline(stroke: 0.6pt + ink),
    [Gore Hall], [22.81], [26.38], [24.10], [22.65], [37.83], [41.68],
    [Brown Hall], [45.01], [21.89], [22.49], [44.48], [29.67], [41.20],
    [Building~X], [12.45], [10.65], [20.93], [12.15], [11.79], [49.40],
    [Lil Bob Gym], [30.64], [22.95], [21.98], [30.36], [35.05], [29.86],
    [Morris Library], [23.45], [12.37], [15.34], [23.28], [17.08], [33.70],
    table.hline(stroke: 0.6pt + ink),
    [*Pooled MAE*], [26.87], [18.85], [20.97], [26.58], [26.29], [39.17],
    [*Pooled RMSE*], [32.88], [24.54], [28.48], [32.59], [35.29], [48.40],
    table.hline(stroke: 0.6pt + ink),
  )
}, caption: [Errors in kW on targets from November 15–20. Building rows show MAE. The pooled scores use all 500 predictions at 6 hours and 490 at 24 hours for each method.])

Linear regression reduced MAE by about 30% at 6 hours and only 1% at 24 hours. The 24-hour horizon RMSE was higher than the weekly baseline’s, so the small improvement in average absolute error came with some large misses.

The network’s 6-hour MAE rose from 4.77~kW in training to 20.97~kW in testing. At the 24-hour horizon, it rose from 5.32 to 39.17~kW. Building~X had the largest day-ahead gap, from 5.51 to 49.40~kW. These gaps suggest model overfitting, so we then tested whether a smaller set of inputs tied to each building’s schedule and weather could predict demand more consistently.

#pagebreak()
= Inputs for the Ridge Models

For the initial models, we used the data available five minutes before the forecast deadline. For our final ridge regression models, we moved the cutoff to ten minutes before the deadline to give us more time to submit and retry. We used the same rule when preparing historical examples and making live predictions. For example, our 12:00~p.m. submission had a data cutoff of 11:50~a.m.

#figure(tab((1.25fr, 3fr), ([Input], [Description]),
  [Calendar features], [One indicator for each combination of day type (weekday or weekend) and local hour of the target time, 48 in all, so each building has its own weekday and weekend daily profile.],
  [Outdoor temperature], [The forecasted temperature at the target hour and the mean forecasted temperature over the two preceding hours, obtained from the latest weather forecast available by the submission cutoff.],
  [Demand one day earlier], [The observed demand 24 hours before the target time, provided the reading was available by the submission cutoff. If this time had not yet occurred, we used the latest published demand reading.],
  [Demand one week earlier], [The building's observed demand exactly 168 hours before the target time, provided it had been published by the submission cutoff.],
  [Average demand], [The mean demand over the 24 hours preceding the submission cutoff, requiring at least 72 of the 96 expected quarter-hour observations.]),
  caption: [Input features for each building's 6-hour and 24-hour ridge regression forecasts.],
)

== Availability of historical demand readings

Consider the noon forecasting round, for which the data cutoff was 11:50~a.m. For the 6-hour forecast targeting 6~p.m. that day, the demand reading from 24 hours earlier was already available. However, for the 24-hour forecast targeting noon the following day, the corresponding historical reading would be that day's noon demand, which was not yet available at the submission cutoff. In this case, we used the most recently published demand reading and recorded its age.

== Why we included two temperature inputs

A building may still be responding to a cold morning even after the temperature starts to rise. The two-hour average gave the model some information about those earlier conditions. We let the relationship between temperature and demand vary by time of day, using periods read from the hourly temperature slopes in our exploratory analysis. Gore Hall had a night period, an 8–10~a.m. warm-up and a 10~a.m.–6~p.m. day period. Morris Library had the same periods, with the day period ending at 6~p.m., an evening period until 10~p.m., and night after that. Brown Hall had night, morning (6–10~a.m.), midday (10~a.m.–5~p.m.) and evening periods. Lil Bob Gym used the same periods with the evening starting at 3~p.m. For Building~X, we used a common temperature effect across all hours.

We left an example out of training if the target was unscorable or any required input was missing. During live submissions we could still use a backup prediction.

#pagebreak()
= Training and Testing the Ridge Models

We trained two models for each building, one for each horizon. This let each model learn how much weight to give the weekend schedule, temperature and previous demand. The daily reading also had a different meaning at each horizon. The 6-hour model usually had yesterday’s exact reading, while the day-ahead model used the most recent reading available.

Yesterday’s demand, the recent average and temperature often changed together. With only a few weeks of data, the model could give too much weight to one of these inputs. We used ridge regression to limit large coefficients and standardized the inputs so their units would have less influence on the penalty.

For each fit, we used `RidgeCV` to compare 25 penalties spaced on a logarithmic scale from 0.01 to 10,000. We chose the one with the lowest average squared error under leave-one-out validation within the training data.

== Testing on later hours

We evaluated the models over five consecutive test periods. Each period included 48 eligible hourly forecasts per building at each horizon. We trained on earlier observations, predicted the next 48 eligible hours, then expanded the training set before the next test. Across the five periods, the training set grew from 413 to 605 examples at 6 hours and from 396 to 589 at 24 hours.

We checked availability at two points. First, the model could use a demand reading only after publication and a weather forecast only after receipt. For example, a reading taken at 11:45 and published at 11:55 would miss the 11:50 cutoff. Second, we removed training examples whose target time came after the first cutoff of a test period. This second check used the target time. When we checked publication times separately, we found no late hourly training targets at any of the ten cutoffs.

We chose the temperature periods after looking at data through December 1. That included the backtest dates, so the design of those inputs benefited from seeing some test data. The later live results give us another check on how well those choices held up.

== Updating the models

The server made forecasts automatically every hour. We retrained the models by hand, about once a week or after a model change. Running `train-models` saved all ten models in one version and recorded the training time, the latest reading and each model’s sample size and ridge penalty. The hourly job kept using the previous version until all ten new models were saved. We kept each version in a separate folder on the server.

All 236 hourly submissions in the December 12 snapshot used the models we trained on December 3. We then retrained with data through December 12. Each building had 919 training examples at 6 hours and 920 at 24 hours. The new version took effect after the period covered by the receipts.

#pagebreak()
= Comparing Ridge with the Weekly Baseline

Ridge had a lower MAE than the weekly baseline in *all 50 comparisons* across five buildings, two horizons and five test periods. For each horizon, we evaluated 240 target hours per building, giving us 1,200 predictions per method.

#figure(tab((1.55fr, 1fr, 1fr, 1fr, 1.1fr, 1.1fr),
  ([Building], [Weekly MAE], [Ridge MAE 6 h], [Ridge MAE 24 h], [Ridge RMSE 6 h], [Ridge RMSE 24 h]),
  [Gore Hall], [28.70], [8.02], [8.19], [10.24], [10.12],
  [Brown Hall], [53.25], [13.58], [15.95], [17.04], [19.86],
  [Building~X], [16.24], [8.38], [8.69], [10.49], [10.79],
  [Lil Bob Gym], [39.24], [9.66], [11.98], [12.30], [15.04],
  [Morris Library], [30.42], [8.50], [9.30], [10.89], [11.85],
  [*Mean*], [*33.57*], [*9.63*], [*10.82*], [*12.19*], [*13.53*]),
  caption: [Mean of five test-period scores in kW. Both horizons used the same target hours, so the weekly baseline made identical predictions for each.],
)

#chart("modeling/figures/03_ridge_accuracy.png", (1613, 507), (0, 113, 831, 394),
  [MAE in kW for ridge at 6 hours (blue, left) and 24 hours (orange, right). The whiskers span the five period averages. Black dashes mark the weekly baseline.])

Ridge reduced MAE by 71% at the 6-hour horizon and 68% at the 24-hour horizon. Mean RMSE fell from 38.48~kW to 12.19 and 13.53~kW, respectively. Brown Hall gained the most at the 6-hour horizon, with a 39.67~kW drop in MAE. The longer horizon made the least difference at Gore Hall and Building~X. Gore Hall followed a predictable schedule, while Building~X drew fairly steady power all day.

We chose ridge because it consistently improved on the weekly baseline and could use forecast weather and each building’s schedule. The initial models used earlier dates and a different cutoff, so their scores cannot tell us how all three models would rank on the same hours.

#pagebreak()
= Forecast Uncertainty and Error Patterns

Brown Hall's mean MAE across the day-ahead test periods was 15.95~kW. However, forecasting accuracy varied considerably across individual test periods. In the period beginning November 23, the model had an MAE of 20.13~kW, compared to 9.47~kW in the period beginning November 29. These differences highlight the importance of evaluating forecasting performance across individual test periods rather than relying solely on aggregate error metrics.

#chart("modeling/figures/04_ridge_accuracy_by_fold.png", (1611, 777), (541, 116, 1070, 328),
  [MAE by test period for Brown Hall (left) and Building~X (right). Each point represents 48 forecasts at 6 hours (blue) or 24 hours (orange). The vertical scales differ.])

Building~X's day-ahead MAE exhibited less variation, ranging from 6.62 to 9.84~kW. Even at the shorter 6-hour forecasting horizon, Brown Hall's MAE ranged from 7.09 to 16.59~kW. These ranges reflect variation in forecasting performance across the five test periods rather than the magnitude of individual prediction errors, which could exceed the highest reported MAE.

== Did we predict too much or too little?

For Gore Hall, our 6-hour forecasts underestimated actual demand by an average of 7.52~kW during the period beginning November 25 and overestimated it by an average of 5.88~kW during the following period. Although positive and negative prediction errors can partially cancel when calculating mean signed error, both contribute to MAE and RMSE regardless of their direction.

== How certain are these estimates?

Forecasts generated at nearby time intervals share much of the same historical demand data and are often subject to similar weather conditions. Consequently, prediction errors may be temporally correlated. Treating these errors as independent observations could underestimate the uncertainty associated with our performance estimates. Furthermore, evaluating the model across only five short test periods provides limited evidence of its ability to generalize to different seasons.

Our forecasts give one value for each hour. To estimate a prediction interval, we would collect errors on later weeks for each building and horizon using the weather forecasts available at the time. We could then use the middle 90% of those signed errors to form a range around each prediction and check how often the actual demand fell inside that range in another set of weeks.

#pagebreak()
= Clock Changes and Thanksgiving Break

Gore Hall and Morris Library had their largest weekday increase in demand around 8~a.m. on campus, both before and after the clocks changed on November 1. In the API’s timestamps, that increase moved from 12:00 to 13:00. At first glance, it looked as though both buildings had changed their schedules.

#chart("eda/figures/04_dst_ramp.png", (1613, 387), (0, 113, 1076, 274),
  [Weekday demand at Gore Hall and Morris Library before (orange) and after (blue) the clock change. The horizontal axis uses the API’s clock, which runs year-round without a daylight saving adjustment.])

For the week after the change, going back exactly 168 hours from 8~a.m. brought us to 9~a.m. on campus the week before. Using the local hour as a separate input let the model recognize the usual morning rise even when the weekly reading was an hour out of step.

== Did demand change over Thanksgiving?

#figure(tab((1.65fr, 1fr, 1fr, 1fr),
  ([Campus date], [Gore Hall (kW)], [Library (kW)], [Air temp. (°C)]),
  [Wed., Nov. 25], [181.6], [205.0], [4.4],
  [Thu., Nov. 26], [160.0], [178.5], [8.8],
  [Fri., Nov. 27], [144.4], [166.1], [10.3],
  [Sat., Nov. 28], [95.5], [154.8], [9.3]),
  caption: [Daily averages from the 96 quarter-hour readings on each date.],
)

Gore Hall’s demand fell from Wednesday through Friday. The temperature also rose by nearly 6~°C, so we could not tell how much of the decrease came from the break. Both Thursday and Friday were still well above Saturday’s 95.5~kW. We kept those days as weekdays in the model.

A lasting change in opening hours would affect our forecasts differently. If a building started opening an hour later, we would expect repeated overpredictions around its previous opening time. Checking the direction of the errors at that hour over several weeks could help us distinguish a schedule change from a few unusually warm days.

#pagebreak()
= Collection and Missing Data

We automated data collection on our Ubuntu server using a systemd timer that ran one minute after each 15-minute interval. The collector retrieved up to 96 timestamps per API request. After storing each batch of observations in a JSON Lines file, it saved the API's pagination cursor, allowing subsequent requests to resume from where the previous request ended. The collector also retrieved the weather forecasts issued at each hour since the previous weather forecast collection.

#figure(tab((1.2fr, 2.8fr), ([Problem], [How we handled it]),
  [Missed collection], [When the collector restarted, it used the saved cursor to request the readings it had missed.],
  [Interrupted save], [If we saved a page of readings but lost the cursor update, the next request could return the same page. The loader removed identical copies.],
  [Request failure], [We spaced requests 2.1 seconds apart and allowed up to five attempts. We followed the API’s wait time for rate limits and increased the delay after network or server errors.],
[Missing weather forecast], [If the API had no forecast for a particular hour, the collector skipped that hour and continued collecting subsequent forecasts. For demand prediction, an earlier weather forecast could still provide the target temperature, provided it had been received by the submission cutoff.]),  caption: [How the collector recovered from interruptions and gaps in the data.],
)

== What did we lose when data were missing?

By December 12 at 4:00~p.m. EST, we had collected 4,419 of the 4,420 expected observations (99.98%). The only missing observation was at 9:00~p.m. EST on November 19. The API marked 81 observations as stale, leaving 4,338 (98.17% of those collected) eligible for scoring. Although stale observations were excluded as target values, they could still be used as historical inputs.

Since the collector could recover missed observations in subsequent runs, we examined the service logs to evaluate its scheduling reliability. From December 1 at 10:38~a.m. EST through December 12 at 4:01~p.m. EST, all 1,078 scheduled runs and one manually initiated run completed successfully. Each scheduled run began within four seconds of its designated start time, and the longest interval between consecutive runs was 15 minutes and 4 seconds. No API rate limit violations were recorded.

In our initial model comparison, requiring a live reading from the previous week ruled out five of 105 test rounds at 6 hours and three of 101 at 24 hours. We repeated the comparison allowing stale inputs for the weekly baseline while keeping the same scoring rules.

With the extra rounds, the baseline’s MAE rose from 26.87 to 27.22~kW at the 6-hour horizon, and from 26.58 to 26.78~kW at the 24-hour horizon. Those rounds covered different hours and weather conditions, so we cannot attribute the entire increase to stale data.

#pagebreak()
= Forecasting and Submitting Predictions

For a noon deadline, the submission window opened at 11:45~a.m. The collector ran at 11:46, we cut off the model inputs at 11:50, and the submission job started at 11:51. This normally left about nine minutes for sending the forecasts and retrying if needed. The two jobs shared a file lock so only one could call the API at a time. The submission job could wait up to three minutes for the collector to finish.

+ *Check the round.* We used `GET /v1/status` to find the forecast time and deadline. If we already had a receipt or the window was closed, we skipped the round and recorded why.
+ *Make ten predictions.* We tried the current model for each building and horizon. If it failed to give a finite value between 0 and 100,000~kW, we tried the demand from the same time last week. Our next option was the daily demand input. For the 24-hour forecast this was the latest published reading. We recorded which method supplied each value.
+ *Save and submit.* We needed one valid prediction for each building and horizon. We rounded each value to two decimal places and saved the ten predictions with their model version before sending them to `/v1/predictions`. The API locked the round after the first accepted submission. If we lost the response, we could resend the identical file and recover the receipt.
+ *Check the result.* We saved the receipt after acceptance. For network errors, rate limits and server errors, we retried while there was time. We stopped scheduling retries within 30 seconds of the deadline and logged failed or skipped submissions.

== Did we meet the hourly deadlines?

We used dry runs to preview prediction submissions before sending them to the API. To verify the reliability of live submissions, we matched each hourly prediction round with its corresponding API receipt. From December 2 at 9:00~p.m. EST through December 12 at 4:00~p.m. EST, the API accepted all 236 submissions on the first attempt, with each submission accepted between 8 minutes and 43 seconds and 8 minutes and 52 seconds before the deadline.

We checked the timers and service logs manually, so a failed job could go unnoticed until someone checked. Once a deadline passed, we could still recover the observations, but we could no longer submit for that round.

The scoreboard counts an accepted backup just like a model prediction. For example, if we lacked a temperature forecast for one building, we could still submit last week’s demand for that building. The submission log showed that the ridge models supplied all 2,360 predictions. We never needed a backup during this period.

#pagebreak()
= Accuracy and Coverage of Our Live Forecasts

For the week ending December 11 at 11~p.m. EST, we achieved 100% coverage by submitting all 1,500 predictions eligible for scoring. The API excluded 30 predictions because their corresponding target observations did not meet its data quality requirements. Predictions whose target observations had not yet been published were also excluded from the evaluation.

#figure(tab((1.1fr, 0.95fr, 1fr, 1.4fr, 1fr), ([Horizon], [MAE (kW)], [RMSE (kW)], [Scored / eligible], [Coverage]),
  [6 hours], [9.339], [12.266], [795 / 795], [100%],
  [24 hours], [8.668], [11.148], [705 / 705], [100%],
  [Overall], [9.023], [11.754], [1,500 / 1,500], [100%]),
  caption: [Team 5’s results from the #link("https://math637-scoreboard.dominique637.workers.dev/")[public scoreboard] for the week ending December 11. The scoreboard updates throughout the day.],
)

Coverage is defined as the proportion of eligible predictions successfully submitted. The December 7 dashboard export reported 810 of 1,505 eligible predictions (53.8% coverage), with an MAE of 10.135~kW. The corresponding evaluation week began on November 30. All 695 missing predictions were attributable to the first 70 hourly prediction rounds, before we began submitting forecasts on December 2 at 9:00~p.m. EST. The API receipts confirm successful submissions for all 98 remaining rounds. By December 11, the entire seven-day evaluation window fell within our period of uninterrupted submissions, resulting in 100% coverage.

== Comparing the two horizons

Our 6-hour forecasts achieved a lower MAE in the backtesting analysis, whereas the 24-hour forecasts achieved a lower MAE during the live evaluation week. However, the two horizons were evaluated over different sets of prediction rounds due to the difference in target observation availability. For example, by 11~p.m. EST on December 11, the 6-hour forecasts submitted for that day's noon round could already be evaluated, while the corresponding 24-hour forecasts could not be evaluated until noon the following day. This 18-hour difference in target times across five buildings accounts for the 90 fewer day-ahead predictions evaluated by the API. Therefore, a direct comparison of the two MAE values may not accurately reflect their relative forecasting performance.

#figure(tab((1.65fr, 1fr, 1fr, 1.3fr), ([Building], [MAE (kW)], [RMSE (kW)], [Scored / eligible]),
  [Gore Hall], [7.215], [9.449], [300 / 300],
  [Brown Hall], [12.826], [16.254], [300 / 300],
  [Building~X], [8.311], [10.645], [300 / 300],
  [Lil Bob Gym], [8.908], [11.158], [300 / 300],
  [Morris Library], [7.858], [9.973], [300 / 300]),
  caption: [The scoreboard combines the 6-hour and 24-hour predictions for each building.],
)

Brown Hall again had the largest MAE, while Gore Hall had the smallest. Across the same 1,500 predictions, the API’s baseline averaged 15.65~kW in absolute error compared with our 9.02~kW. The API uses last week’s reading when available and otherwise uses the latest reading published before the round.

#pagebreak()
= The Server and Dashboard

We used Python to collect readings, prepare the inputs, train the models and make predictions. We used pandas to line up readings by time, scikit-learn for linear and ridge regression, and PyTorch for the neural network. The uv lockfile kept the package versions consistent across our computers, the server and the dashboard workflow.

== Why we used a server

We needed a computer that could reliably run scheduled tasks every 15 minutes. Using a laptop risked missed deadlines due to sleep mode or connection issues, while using multiple laptops risked duplicate submissions.

We chose a DigitalOcean Droplet running Ubuntu 24.04. The 1 GB server listed in our setup guide cost \$6 per month and could run all ten ridge models. A hosted job that started from scratch every hour would have to retrieve the current models, saved requests and collection position each time. The Droplet kept those files and receipts together between runs. We were responsible for monitoring the server and backing up its data.

== Why we used GitHub Pages

The dashboard let us select a building and time range, compare accepted predictions with actual readings, and view accuracy and coverage for both horizons. It also showed the most recent reading, the last accepted submission and the next deadline.

We could have hosted the dashboard on the Droplet, but we wanted the public site to run independently of the server making submissions. Having each visitor request the data directly from the API would have exposed the team key and used more of our shared request allowance. We used GitHub Actions to retrieve the results and GitHub Pages to publish a static copy.

We scheduled the workflow to run at 17 minutes past each hour, after relevant changes to the main branch, or upon manual execution. Using an API key stored securely as a repository secret, the workflow retrieved the current API status, recent observations, accepted predictions, and scoreboard results. It merged new observations with the historical data and matched each prediction to its corresponding observed demand by building and target timestamp.

The browser checked the published file every five minutes, but it could only show the last successful update. When we checked the site, it still showed the December 7 export. We used the public scoreboard directly for the December 11 results.

#pagebreak()
= Conclusion

Our best reason for using a separate model for each building came from comparing Gore Hall and Brown Hall. At Gore Hall, knowing the hour and whether it was a weekday helped us predict a large morning increase. At Brown Hall, two Sundays a week apart differed by about 70~kW in average demand as the weather warmed. The same weekly schedule could lead to very different demand.

The initial linear model improved on the weekly baseline at 6 hours, but its day-ahead advantage was small. The neural network fit the training data closely and made much larger errors on later hours. We chose ridge because it could combine the local schedule, forecast weather and recent demand, and because it improved on the weekly baseline across all five test periods at both horizons for all five buildings.

== What we learned from live forecasting

For the week ending December 11, the system covered all 1,500 eligible predictions. The average absolute error was 9.02~kW compared with 15.65~kW for the API baseline, a reduction of about 42%. The baseline itself did much better that week than during our backtest. Comparing each method against the same hours helped us see how much we gained under each set of conditions.

The biggest remaining challenge was Brown Hall. Its live MAE was 12.83~kW, and its day-ahead backtest MAE more than doubled from its best period to its worst. The relationship with temperature gives us a reason to check whether errors increase when the weather changes quickly. We would need more weeks of forecasts to test that explanation.

== What we would change

We would keep the model settings fixed for a longer evaluation that included summer cooling and extended breaks. We would compare the two horizons on the same target hours and check how often actual demand fell within a prediction interval for each building.

We would also add an alert for a missed submission or an overdue dashboard update. A person looking at an older dashboard could reasonably think the forecasting job had stopped. Checking the time of the latest receipt alongside the latest dashboard update would help us identify which part of the system needed attention.

#pagebreak()
= Team Contributions and Use of AI

*John Henry Cooper* wrote the code to collect data from the API. He analyzed how demand changed with time and temperature and helped develop and test the ridge models.

*Gabriel Dokus* developed the data preprocessing pipeline and implemented chronological training and test splits. He trained and evaluated linear regression and neural network models for both horizons and conducted further experiments with feature engineering, historical lookback periods, and hyperparameter tuning.
*Connor Vitz* set up and documented the server. He implemented model versioning, automated submissions, backup forecasts and receipt storage. He also configured the timers for collection and submission.

*Hayden Taylor* built the dashboard and added the accepted forecasts alongside actual demand. He updated the site to handle changes in the API responses and display the scoreboard results.

*Om Patel* prepared the progress and final reports, helped correct the dashboard display and brought together the initial model comparisons, ridge backtests and live results.

We met throughout the project to discuss the data, model choices and results. We reviewed each other’s work and all contributed to the final report and presentation.

== How we used AI

We used Claude and ChatGPT to help write and revise the training and submission code, handle duplicate readings, select backup predictions, document the server and summarize its logs. We used Codex and ChatGPT to help analyze the saved forecasts, check the comparisons, draft and edit the report, and prepare the tables and figures.

== How we checked the results

We checked the observation counts against the 15-minute timeline and compared the API’s scoring flags with the age of the weather readings. We loaded the saved models and compared their predictions with the actual readings in the test sets. For the neural network, we also compared training and test errors to see how well the fit carried over to later hours.

We checked all 50 ridge comparisons against the individual test periods and verified the December 11 totals against Team 5’s scoreboard results. The project tests use simulated API responses to check rejected submissions and retries. We checked reliability against the receipts, service logs and API coverage figures.

== Where we saved the results

The training and test splits are in `data/training/` and the baseline models in `artifacts/baseline/`. We saved our exploratory figures and tables in `report/eda/` and the 100 backtest records in `report/modeling/backtest_folds.csv`. The December 7 dashboard export is in `docs/data/forecasts.json`.

The December 12 snapshot in `data/` includes readings, weather forecasts, both service logs and the `submissions/` and `receipts/` folders. The file `submission_log.jsonl` records each prediction’s source. The trained ridge models remain on the server.
