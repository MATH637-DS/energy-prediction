#set document(
  title: "Forecasting Campus Electricity Demand",
  author: ("John Henry Cooper", "Connor Vitz", "Gabriel Dokus", "Hayden Taylor", "Om Patel"),
)
#set page(paper: "us-letter", margin: (x: 0.9in, y: 0.85in), numbering: "1")
#set text(size: 12pt)
#set par(leading: 0.66em)
#set heading(numbering: "1.1")
#let ink = rgb("#18485a")
#show heading.where(level: 1): set text(fill: ink, size: 18pt)
#show heading.where(level: 1): set block(above: 2.2em, below: 1em)
#show heading.where(level: 1, numbering: none): set text(size: 16pt)
#show heading.where(level: 1, numbering: none): set block(above: 1.2em, below: 0.8em)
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
#let chart(path, dimensions, frame, caption, width: 100%) = figure(
  box(width: width, layout(size => {
    let (source-width, source-height) = dimensions
    let (x, y, w, h) = frame
    let unit = size.width / w
    block(width: size.width, height: unit * h, clip: true,
      place(top + left, dx: -x * unit, dy: -y * unit,
        image(path, width: source-width * unit, height: source-height * unit)))
  })),
  caption: caption,
)

#text(size: 25pt, weight: "bold")[Forecasting Campus Electricity Demand]

MATH 637 · University of Delaware · Team 5 · December 11, 2026

John Henry Cooper, Connor Vitz, Gabriel Dokus, Hayden Taylor, and Om Patel

#heading(numbering: none)[Executive Summary]

Each hour, we predicted how much electrical power five campus buildings would draw exactly 6 and 24 hours later. The project API simulated demand using real Delaware weather. For example, before noon, we were required to submit ten predictions: five forecasting demand at 6 p.m. that day and five forecasting demand at noon the following day, one for each building at each forecasting horizon.

For the week ending December 11, we achieved 100% coverage by submitting all 1,500 eligible predictions. Our forecasts had an average MAE of 9.02 kW, approximately 42% lower than the scoreboard’s weekly baseline of 15.65 kW. The weekly baseline typically uses each building’s observed electricity demand from the corresponding time one week earlier as its prediction.
#figure(tab((2fr, 1fr, 1fr), ([Evaluation and method], [6-hour MAE], [24-hour MAE]),
  [Backtest · Weekly baseline], [33.57~kW], [33.57~kW],
  [Backtest · Ridge regression], [9.63~kW], [10.82~kW],
  [Live · API baseline], [16.18~kW], [15.06~kW],
  [Live · Our submissions], [9.34~kW], [8.67~kW]),
  caption: [Mean absolute error (MAE) across the five buildings. Each pair of rows compares forecasts for the same targets within that evaluation. The backtest and live results cover different weeks.],
) <tab-summary>

#heading(level: 2, numbering: none)[What helped us predict demand]

Gore Hall followed a regular weekday schedule, while Brown Hall’s demand changed considerably with temperature. Although the weekly baseline captured recurring patterns in electricity demand, it was less reliable when weather conditions differed significantly from those of the previous week. We used ridge regression to estimate the relative influence of building schedules, forecasted temperatures, and recent electricity demand for each building and forecasting horizon. Most of the accuracy came from two inputs our exploratory analysis pointed to: each building's weekday and weekend schedule, and the forecast temperature. After the project we found that ordinary least squares and lasso, given the same inputs, did almost exactly as well as ridge.

Our ridge regression model beat the weekly baseline in all five backtest periods, for every building, and at both the 6-hour and 24-hour horizons. In live use, Brown Hall still had the largest average error at 12.83~kW. Gore Hall had the smallest at 7.22~kW. These differences highlight the importance of evaluating forecasting performance at the building level, as the overall MAE of 9.02~kW masks considerable variation in prediction accuracy.

#pagebreak()
#counter(heading).update(0)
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

The API excluded a record from scoring as stale when its weather observation was more than 90 minutes old. We used stale records as historical inputs but never as targets. @tab-data gives the counts through December 1, the data our models were built on, and through December 12. The only missing reading was at 9~p.m. on November 19, campus time.

#figure(tab((1.9fr, 1fr, 1fr, 0.8fr, 1.2fr), ([Window], [Expected], [Collected], [Stale], [Eligible targets]),
  [Oct 27 – Dec 1], [3,367], [3,366], [60], [3,306],
  [Oct 27 – Dec 12, 4~p.m.], [4,420], [4,419], [81], [4,338]),
  caption: [Quarter-hour readings. Eligible targets are the collected readings the API could score.],
) <tab-data>

== How we measured accuracy

We compared each prediction with the actual demand at the target time. Mean absolute error (MAE) tells us how far off we were on average. Root mean squared error (RMSE) gives more weight to large misses. Both are measured in kW.

We first tested linear regression and a neural network on targets from November 15–20. We then tested ridge regression on later targets beginning November 21. In each comparison, we scored the weekly baseline on the same targets as the models. The final results come from the API’s seven-day evaluation of our live submissions.

= Baseline Models <sec-baselines>

We first tested whether a full day of recent observations could improve upon the weekly baseline. We prepared both 6-hour and 24-hour historical input windows for the 6-hour forecasting horizon. All four models compared here used 24 hours of history. Each of the 96 quarter-hour observations contributed five demand readings, the observed temperature, and a binary indicator for stale data, giving us 672 input features.

We retained stale observations as inputs but excluded windows containing missing observations or readings unavailable at the submission deadline. A single missing quarter-hour observation could invalidate up to 96 overlapping input windows. We standardized the inputs using statistics derived exclusively from the training data. For each forecasting horizon, we trained a linear regression model and a neural network to predict demand for all five buildings. The neural network consisted of a single hidden layer of 32 neurons with ReLU activation and an output layer of five neurons. We trained it for 1,000 epochs using the Adam optimizer with a fixed learning rate of 0.01 to minimize mean squared error.

We established a chronological train-test boundary at the 80% mark of the eligible hourly prediction rounds. Training examples were generated at 15-minute intervals, provided that their target observations had been published before the first test submission deadline. This resulted in 1,643 training examples for the 6-hour horizon and 1,515 for the 24-hour horizon. We evaluated all three forecasting methods on a common subset of hourly test rounds, those in which the weekly baseline had a live reading from the previous week: 100 of the 105 rounds for the 6-hour horizon and 98 of the 101 rounds for the 24-hour horizon.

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

= Feature Selection

The baseline results suggested that improving the input features might be better than increasing model complexity. We went back to the exploratory analysis and asked which patterns in the data a forecast should be built on. Each subsection below covers one pattern and the input it led to.

== Each building follows its own daily schedule

We grouped the readings by campus hour and separated weekdays from weekends.

#chart("eda/figures/02_hourly_profile.png", (1609, 777), (0, 112, 1609, 665),
  [Average demand by local hour on weekdays (blue) and weekends (orange). The vertical scales differ.]) <fig-profile>

At Gore Hall, weekday demand more than doubled around 8~a.m. and fell sharply around 6~p.m., with little of that rise on weekends. Morris Library had a similar increase around 8~a.m. but stayed high until about 10~p.m. The weekend curve was not always a shifted copy of the weekday curve. At Lil Bob Gym, weekday demand dipped at midday while weekend demand peaked.

#figure(tab((1.45fr, 1fr, 1fr, 1fr, 1fr),
  ([Building], [Weekday kW], [Weekend kW], [Daily corr.], [Weekly corr.]),
  [Gore Hall], [138.0], [95.0], [0.73], [0.88],
  [Brown Hall], [209.7], [227.9], [0.81], [0.66],
  [Building~X], [268.4], [266.7], [0.36], [0.24],
  [Lil Bob Gym], [158.2], [180.8], [0.66], [0.71],
  [Morris Library], [159.0], [153.7], [0.92], [0.81]),
  caption: [Weekday and weekend means from the initial analysis. The last two columns show the correlation between demand and the same building's demand 24 or 168 hours earlier.],
) <tab-weekday>

Since daily demand patterns differed between weekdays and weekends in both shape and magnitude, we modeled them separately. We used 24 hourly indicators for weekdays and 24 for weekends, resulting in 48 schedule inputs per building.

We used campus time rather than the API's clock. The API's timestamps do not shift for daylight saving time, so after the clocks changed on November 1 the 8~a.m. rise at Gore Hall and the library appeared an hour later in the raw data. Using the local hour kept the morning rise in the same schedule input before and after the change.

== Demand repeats daily and weekly, not over six hours

#chart("eda/figures/03_autocorrelation.png", (1613, 774), (0, 112, 1613, 662),
  [Autocorrelation of demand by lag. The labels give the values at 6, 24 and 168 hours.]) <fig-acf>

Demand six hours earlier said almost nothing about demand now: the correlation was 0.13 or less for every building except Building~X (0.27). The strong peaks were at 24 and 168 hours, which is what a repeating schedule produces. This told us to forecast from the time of day and the day type rather than from the most recent reading.

The two peaks also separated the buildings. Gore Hall's weekly correlation (0.88) was higher than its daily one (0.73), so its demand depended mainly on the calendar. Brown Hall was the reverse (0.81 daily, 0.66 weekly): yesterday, with similar weather, was a better guide than the same day last week. Building~X had no strong peak at all, which matched its small and noisy daily variation.

== Temperature explains much, but not all, of remaining variation

We compared each building's daily average demand with the daily average outdoor temperature over the 23 days in our initial analysis that had at least 90% of their expected readings.

#chart("eda/figures/05_temperature_response.png", (1605, 774), (0, 112, 1605, 662),
  [Daily mean demand against daily mean temperature, one point per day, with the least-squares line.]) <fig-temp>

Colder days meant more demand at every building, but the strength of the effect varied about fivefold, from 1.8~kW per °C at Building~X to 9.0~kW per °C at Brown Hall. Temperature alone explained 98% of the variation in Brown Hall's daily averages and 97% at Lil Bob Gym, but only 14% at Gore Hall. Gore Hall's points fall into two groups, weekdays above and weekends below, so its schedule mattered more than the weather. Building~X fit reasonably (77%) but its slope was small. Because the size of the temperature effect differed this much, we fit a separate model for each building rather than one shared model.

Brown Hall shows why a weekly copy is not enough. @tab-sundays compares two consecutive Sundays from our data through December 1, after the window in @fig-temp.

#figure(tab((1.4fr, 1.2fr, 1.4fr, 1.6fr),
  ([Sunday], [Mean temp. (°C)], [Brown Hall mean (kW)], [Weekly baseline error (kW)]),
  [November 15], [6.7], [250.9], [—],
  [November 22], [14.6], [181.3], [+69.7]),
  caption: [Daily means from the 96 quarter-hour readings on each date. The baseline error is the average of last week's reading minus the actual reading over the day's 96 readings.],
) <tab-sundays>

The second Sunday was 8~°C warmer and Brown Hall used about 70~kW less. A forecast copied from the previous week would have been about 70~kW too high on average across the day.

== Temperature sensitivity changes throughout the day

We checked whether one temperature slope per building was enough by estimating the slope separately for each local hour.

#chart("eda/figures/08_temperature_slope_by_hour.png", (1613, 777), (0, 112, 1613, 665),
  [Slope of hourly demand on temperature at each local hour with 95% intervals. Dashed lines show the time-of-day periods we used.]) <fig-slopes>

The slopes varied through the day. At Gore Hall and the library, demand was most sensitive to temperature during the 8–10~a.m. warm-up, and Brown Hall was most sensitive in the morning and evening. Building~X showed no clear pattern. We grouped the hours into a few periods per building, shown by the dashed lines, and let the temperature effect differ between them. We read these periods from data through December 1, which overlaps our test periods.

== Forecast temperature as an input

The actual temperature at the target hour is unknown when the forecast is made, so the model had to use weather forecasts. We compared the archived forecasts with the temperatures later observed.

#figure(tab((1.15fr, 0.9fr, 1fr, 1fr, 1fr),
  ([Lead time], [Matches], [Bias (°C)], [MAE (°C)], [RMSE (°C)]),
  [6 hours], [566], [−0.39], [1.28], [1.61],
  [24 hours], [548], [−0.28], [1.27], [1.61]),
  caption: [Weather forecasts through November 20. Negative bias means the forecasts were too cold on average.],
)

The forecasts missed by about 1.3~°C on average at both horizons. At Brown Hall's daily slope, that is roughly 12~kW, so forecast error matters most for the most temperature-sensitive buildings. We did not separately measure how much of our demand error came from the weather forecasts; that would require refitting with observed temperatures in place of forecasts.

A building may still be responding to a cold morning after the temperature starts to rise, so we also included the mean forecast temperature over the two hours before the target.

== What schedule and temperature leave out

To see whether these two inputs were enough, we fit each building's hourly demand on its weekday and weekend profile plus a linear temperature term and examined the residuals.

#chart("eda/figures/07_residuals.png", (1485, 467), (735, 112, 750, 355),
  [Autocorrelation of the residuals after fitting each building's daily profile and a linear temperature term.]) <fig-resid>

The residuals were still correlated 0.58–0.70 at a 24-hour lag for every building except Building~X (0.23). Errors on one day tended to repeat the next, which suggested that recent demand carried information that the schedule and temperature data did not. We therefore added three demand inputs: the reading one day earlier, the reading one week earlier and the mean over the previous 24 hours.

== The full feature set

#figure(tab((1.25fr, 3fr), ([Input], [Description]),
  [Schedule (48)], [One indicator for each combination of day type (weekday or weekend) and local hour of the target time.],
  [Forecast temperature], [The forecast temperature at the target hour and the mean forecast over the two preceding hours, from the latest forecast received by the data cutoff. Each is multiplied by an indicator for the building's time-of-day period, giving one temperature effect per period (2 to 8 inputs).],
  [Demand one day earlier], [The demand 24 hours before the target. For the 24-hour horizon this time has not happened yet, so we used the latest published reading instead.],
  [Demand one week earlier], [The demand exactly 168 hours before the target, if published by the cutoff.],
  [Average demand], [The mean demand over the 24 hours before the cutoff, requiring at least 72 of the 96 expected readings.]),
  caption: [Inputs for each building's 6-hour and 24-hour models: 53 inputs at Building~X and 57 to 59 at the other buildings.],
) <tab-features>

Every input used only data available ten minutes before the forecast deadline. For our 12:00~p.m. submission, for example, the data cutoff was 11:50~a.m. A demand reading counted only once it had been published, and a weather forecast only once we had received it. We used the same rule when building the training examples and when forecasting live. We left an example out of training if its target was unscorable or any input was missing.
= Model Selection: Why Ridge?

The exploratory analysis pointed to a linear model. Within the range of weather we observed, daily demand fell along a roughly straight line as temperature rose (@fig-temp), and the schedule effect is naturally additive: each hour and day type shifts demand up or down. The baseline comparison pointed the same way, since the neural network's extra flexibility produced overfitting rather than accuracy. We therefore stayed with linear regression and chose an estimator that would stay stable on the data we had.

== Fewer inputs, but still a small training set

#figure(tab((1.6fr, 1fr, 1.3fr, 1fr),
  ([Model], [Inputs], [Training examples], [Examples per input]),
  [Initial linear model and network], [672], [1,515–1,643], [about 2.3],
  [Ridge, backtest], [53–59], [396–605], [about 7–11],
  [Ridge, December 12 retrain], [53–59], [919–920], [about 16]),
  caption: [Model size against training data. The initial models used 24 hours of raw readings; the ridge models use the inputs in @tab-features, with one model per building and horizon.],
)

Engineering the inputs cut their number by more than a factor of ten, but each ridge model still had only a few hundred examples, because each building and horizon got its own model and our data covered only a few weeks.

== Some inputs move together

Over the 24-hour training examples, the two temperature inputs were almost interchangeable, with a correlation of 0.95, because the two-hour mean is built from the same forecast. The demand inputs were moderately related to each other (for example 0.57 between the latest reading and the 24-hour mean at Brown Hall), and at Brown Hall they were also tied to temperature (−0.47 to −0.54). When inputs overlap like this, ordinary least squares can trade large positive and negative coefficients between them, and with a few hundred examples those coefficients can change a lot from one retraining to the next.

== Ridge regression

Ridge regression adds a penalty on the squared size of the coefficients, which keeps correlated inputs from taking extreme opposite values. We standardized every input using the training data alone, so the penalty treated inputs measured in kW and °C on the same scale. For each of the ten models (five buildings, two horizons) we used `RidgeCV` to compare 25 penalties spaced on a logarithmic scale from 0.01 to 10,000 and kept the one with the lowest leave-one-out squared error on the training data.
= Training and Testing

We trained two models for each building, one per horizon. Besides letting each model weigh schedule, temperature and recent demand differently, this mattered for the demand inputs: the 6-hour model usually had yesterday's exact reading, while the day-ahead model had to use the latest available one.

== Testing on later hours

We tested the models the way they would be used: trained only on the past and evaluated on the hours that followed. We used five consecutive test periods of 48 eligible hourly forecasts per building and horizon. Before each period we retrained on all earlier examples, so the training set grew from 413 to 605 examples at 6 hours and from 396 to 589 at 24 hours.

#chart("modeling/figures/06_cv_splits.png", (1613, 484), (0, 112, 1613, 372),
  [Training and test spans of the five backtest periods on forecast time. Each label gives the number of training examples.]) <fig-splits>

A plain chronological split is not quite enough for forecasting. A training example made at 6~a.m. for a noon target is labelled with noon's demand, which is not known at 6~a.m. If the test period began at 8~a.m., that example's label would come from inside the test period. We therefore removed every training example whose target time fell after the first data cutoff of the test period. This leaves the gap of one horizon visible in @fig-splits, 6 hours or 24 hours, between the last training example and the first test forecast. We also confirmed that no training target had been published after any of the ten cutoffs.

We scored the weekly baseline on exactly the same targets, so every comparison below is between two methods on the same hours.

One choice was not fully independent of the test data. We read the time-of-day temperature periods from data through December 1, which includes the test periods. Replacing these periods with a single temperature slope changed the average backtest MAE by 0.02~kW or less (@tab-temp-variants), so this choice did not drive the results.

== Updating the models

The server made forecasts automatically every hour. We retrained the models by hand, about once a week or after a model change. Running `train-models` saved all ten models in one version and recorded the training time, the latest reading and each model's sample size and ridge penalty. The hourly job kept using the previous version until all ten new models were saved. We kept each version in a separate folder on the server.

All 236 hourly submissions in the December 12 snapshot used the models we trained on December 3. We then retrained with data through December 12. Each building had 919 training examples at 6 hours and 920 at 24 hours. The new version took effect after the period covered by the receipts.
= Model Performance

Ridge had a lower MAE than the weekly baseline in *all 50 comparisons* across five buildings, two horizons and five test periods. For each horizon, we evaluated 240 target hours per building, giving 1,200 predictions per method.

#chart("modeling/figures/03_ridge_accuracy.png", (1613, 507), (0, 113, 831, 394),
  [Backtest MAE in kW for ridge at 6 hours (blue, left) and 24 hours (orange, right). The whiskers span the five period averages. Black dashes mark the weekly baseline.]) <fig-accuracy>

#figure(tab((1.6fr, 1.2fr, 1fr, 1fr, 1fr, 1fr),
  ([Building], [Weekly baseline], [Ridge, 6~h], [Ridge, 24~h], [MAE cut, 6~h], [MAE cut, 24~h]),
  [Gore Hall], [28.70], [8.02], [8.19], [72%], [71%],
  [Brown Hall], [53.25], [13.58], [15.95], [75%], [70%],
  [Building~X], [16.24], [8.38], [8.69], [48%], [46%],
  [Lil Bob Gym], [39.24], [9.66], [11.98], [75%], [69%],
  [Morris Library], [30.42], [8.50], [9.30], [72%], [69%],
  [*Average*], [*33.57*], [*9.63*], [*10.82*], [*71%*], [*68%*]),
  caption: [Backtest MAE in kW, the mean of the five test-period scores. Both horizons used the same target hours, so the weekly baseline made identical predictions at each. MAE cut is the reduction in MAE relative to the baseline.],
) <tab-accuracy>

Averaged over buildings, ridge reduced MAE from 33.57~kW to 9.63~kW at the 6-hour horizon (71%) and to 10.82~kW at 24 hours (68%) (@tab-summary). Brown Hall had the greatest reduction in error, with MAE falling by about 40~kW at 6 hours. Building~X had the least reduction in error (46–48%), because its demand varied so little that the baseline was already close. The longer horizon had a lesser error increase at Gore Hall and Building~X: Gore Hall followed a predictable schedule, and Building~X had a relatively steady energy demand.

== Why the baseline's error varied so much

The weekly baseline's MAE was 33.57~kW in the backtest, 26.87~kW on November 15–20 (@sec-baselines) and 15.65~kW in the live week. A copy of last week's demand is accurate only when this week's weather resembles last week's. @tab-periods measures that for each backtest period as the mean absolute difference between the temperature at each target time and the temperature exactly one week earlier.

#figure(tab((0.7fr, 1.5fr, 1.3fr, 1.2fr, 1.2fr, 1fr),
  ([Period], [Target dates], [Temp. change (°C)], [Baseline MAE], [Baseline bias], [Ridge MAE]),
  [1], [Nov 21–23], [8.4], [48.5], [+48.3], [10.4],
  [2], [Nov 23–25], [4.4], [29.0], [+9.2], [11.4],
  [3], [Nov 25–27], [6.8], [38.2], [−4.5], [13.1],
  [4], [Nov 27–29], [4.3], [27.0], [−19.8], [9.8],
  [5], [Nov 29–Dec 1], [4.0], [25.2], [−23.7], [6.3]),
  caption: [Errors in kW, averaged over the five buildings and both horizons. Temperature change is the mean absolute difference from the same time one week earlier. Positive bias means the forecasts were too high.],
) <tab-periods>

The baseline's error tracked the temperature change. Period 1 began with the warm weekend in @tab-sundays, about 8~°C warmer than the week before, and the baseline overpredicted by 48~kW on average. By periods 4 and 5 the week being copied had been the warmer one, so the baseline underpredicted. Ridge's error stayed between 6 and 13~kW in every period because it used the forecast temperature rather than last week's demand. The same pattern held outside the backtest: the temperature changed by about 4.8~°C from the previous week on average during November 15–20 and by about 2.5~°C in the live week. The 70% reduction in the backtest therefore partly reflects a stretch of unusually large week-to-week swings.

== Variation between test periods

Brown Hall's mean day-ahead MAE was 15.95~kW, but it ranged from 9.47~kW in the period beginning November 29 to 20.13~kW in the period beginning November 23.

#chart("modeling/figures/04_ridge_accuracy_by_fold.png", (1611, 777), (541, 116, 1070, 328),
  [MAE by test period for Brown Hall (left) and Building~X (right). Each point represents 48 forecasts at 6 hours (blue) or 24 hours (orange). The vertical scales differ.])

Building~X's day-ahead MAE varied much less, from 6.62 to 9.84~kW. Even at 6 hours, Brown Hall's MAE ranged from 7.09 to 16.59~kW. These ranges describe variation between periods; therefore, individual forecasts could miss by more than the highest period average.

== Did we overestimate or underestimate? <sec-bias>

Errors in one direction can cancel errors in the other within a period, so we analyzed both error direction and magnitude. At Gore Hall, the 6-hour forecasts were too low on average in the period beginning November 25 and too high in the following period. The Thanksgiving break fell across these two periods: Gore Hall's daily mean demand dipped from 182~kW on Wednesday to 160~kW on Thursday and 144~kW on Friday while the weather also changed, so we could not separate the effect of the break from the effect of the temperature. We kept those days as weekdays in the model.

== How certain are these estimates?

Forecasts made at nearby times share most of their inputs, so their errors are correlated. Treating the 240 test hours per building as independent would overstate the MAE precision. Five short test periods in one season also say little about how the models would do during the rest of the year.

Our forecasts give one value for each hour. To estimate a prediction interval, we would collect signed errors from later weeks for each building and horizon, use their middle 90% to form a range around each forecast, and check how often actual demand fell inside that range in a separate set of weeks.

= The Server

We used Python to collect readings, prepare the inputs, train the models and make predictions. We used pandas to line up readings by time, scikit-learn for linear and ridge regression, and PyTorch for the neural network. The uv lockfile kept the package versions consistent across our computers, the server and the dashboard workflow.

== Why we used a server

We needed a computer that could reliably run scheduled tasks every 15 minutes. Using a laptop risked missed deadlines due to sleep mode or connection issues, while using multiple laptops risked duplicate submissions.

We chose a DigitalOcean Droplet running Ubuntu 24.04. The 1 GB server listed in our setup guide cost \$6 per month and could run all ten ridge models. A hosted job that started from scratch every hour would have to retrieve the current models, saved requests and collection position each time. The Droplet kept those files and receipts together between runs. We were responsible for monitoring the server and backing up its data.

= Data Collection

We automated data collection on our Ubuntu server using a systemd timer that ran one minute after each 15-minute interval. The collector retrieved up to 96 timestamps per API request. After storing each batch of observations in a JSON Lines file, it saved the API's pagination cursor, allowing subsequent requests to resume from where the previous request ended. The collector also retrieved the weather forecasts issued at each hour since the previous weather forecast collection.

#figure(tab((1.2fr, 2.8fr), ([Problem], [How we handled it]),
  [Missed collection], [When the collector restarted, it used the saved cursor to request the readings it had missed.],
  [Interrupted save], [If we saved a page of readings but lost the cursor update, the next request could return the same page. The loader removed identical copies.],
  [Request failure], [We spaced requests 2.1 seconds apart and allowed up to five attempts. We followed the API’s wait time for rate limits and increased the delay after network or server errors.],
[Missing weather forecast], [If the API had no forecast for a particular hour, the collector skipped that hour and continued collecting subsequent forecasts. For demand prediction, an earlier weather forecast could still provide the target temperature, provided it had been received by the submission cutoff.]),  caption: [How the collector recovered from interruptions and gaps in the data.],
)

== Did the collector run on schedule?

By December 12 at 4:00~p.m. EST, the collector had missed only one of the 4,420 expected readings (@tab-data). Since the collector could recover missed observations in subsequent runs, we examined the service logs to evaluate its scheduling reliability. From December 1 at 10:38~a.m. EST through December 12 at 4:01~p.m. EST, all 1,078 scheduled runs and one manually initiated run completed successfully. Each scheduled run began within four seconds of its designated start time, and the longest interval between consecutive runs was 15 minutes and 4 seconds. No API rate limit violations were recorded.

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

= The Dashboard

The dashboard lets us select a building and time range, compare accepted predictions with actual readings, and view accuracy and coverage for both horizons. It also shows the most recent reading, the last accepted submission and the next deadline.

== Why we used GitHub Pages

We could have hosted the dashboard on the Droplet, but we wanted the public site to run independently of the server making submissions. Having each visitor request the data directly from the API would have exposed the team key and used more of our shared request allowance. We used GitHub Actions to retrieve the results and GitHub Pages to publish a static copy.

We scheduled the workflow to run at 17 minutes past each hour, after relevant changes to the main branch, or upon manual execution. Using an API key stored securely as a repository secret, the workflow retrieved the current API status, recent observations, accepted predictions, and scoreboard results. It merged newly retrieved observations with the historical data and matched each prediction with its corresponding observed demand using the building and target timestamp.

The browser checked the published file every five minutes, but it could only show the last successful update. When we checked the site, it still showed the December 7 export. We used the public scoreboard directly for the December 11 results.

== Accessing the dashboard

Our dashboard is publicly available at
#link("https://math637-ds.github.io/energy-prediction/").

Users can select a building and time range, compare predicted
and observed electricity demand, and view forecasting accuracy
and submission coverage for both horizons. The dashboard can
be accessed directly through a web browser without installing
any software or requiring an API key.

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

== Why the live week scored better than the backtest

Our live MAE (9.34~kW at 6 hours, 8.67~kW at 24 hours) was lower than our backtest MAE (9.63 and 10.82~kW). We did not test the cause directly, but three differences are likely to have contributed.

- *The live week was easier to forecast.* The temperature at each target time differed from the week before by about 2.5~°C on average, against 4 to 8~°C in the backtest periods (@tab-periods). The baseline benefited most: its MAE fell from 33.57 to 15.65~kW, while ours fell by about 1~kW. Our advantage over the baseline therefore narrowed from about 70% to 42%.
- *The live models had more training data.* The models we trained on December 3 used 686 or 687 examples each, compared with 396 to 605 examples in the backtest.
- *The scores cover different targets.* The live week contained no holiday, and the scoreboard scored the two horizons on different target hours.

= Post-Project Analysis, Challenges, and Next Steps

After the live period, we re-analyzed the backtest to ask which parts of the model actually produced its accuracy. Every comparison below used the same buildings, horizons, test periods and target hours as the ridge backtest, so differences between variants are paired.

== Schedule and temperature explain most of the variation

To analyze how our model made accurate predictions, we rebuilt our model one group of inputs at a time: first using the 48 schedule indicators alone, then adding one temperature slope per building, then the time-of-day temperature periods, and then the three demand inputs.

#figure(tab((2fr, 1fr, 1fr),
  ([Inputs], [6-hour MAE], [24-hour MAE]),
  [Weekly baseline], [33.57], [33.57],
  [Schedule only], [23.76], [23.87],
  [\+ one temperature slope], [9.81], [10.80],
  [\+ time-of-day periods], [9.87], [10.72],
  [\+ demand inputs (final model)], [9.63], [10.82]),
  caption: [Backtest MAE in kW, averaged over the five buildings.],
) <tab-ablation>

The schedule alone already beat the weekly baseline (33.57~kW). Adding a single temperature slope per building cut the error by more than half again, to within 0.2~kW of the final model. The time-of-day periods and the three demand inputs together changed the average MAE by less than 0.25~kW, and at the 24-hour horizon the demand inputs made it very slightly worse. The residual pattern in @fig-resid suggested recent demand would help, but out of sample it added almost nothing once the schedule and temperature were in the model.

We also tried other ways of using temperature (@tab-temp-variants).

#figure(tab((2.2fr, 1fr, 1fr, 1fr, 1fr),
  ([Temperature inputs], [All, 6~h], [All, 24~h], [Brown, 6~h], [Brown, 24~h]),
  [Time-of-day periods (final model)], [9.63], [10.82], [13.58], [15.95],
  [One slope per building], [9.61], [10.82], [13.32], [15.40],
  [One slope per hour], [9.83], [11.18], [13.93], [16.64],
  [Periods + 12-hour forecast mean], [9.56], [10.66], [13.25], [15.31]),
  caption: [Backtest MAE in kW for alternative temperature inputs, averaged over the five buildings and for Brown Hall. All variants include the demand inputs and use the same test periods.],
) <tab-temp-variants>

Splitting temperature further did not help. One slope per building did as well as the time-of-day periods, and a separate slope for every hour made the forecasts worse. The hourly differences in @fig-slopes are too small to estimate reliably from a few weeks of data. Adding a 12-hour mean of the forecast temperature as an extra input lowered the average MAE by about 0.1~kW, most of it at Brown Hall, and the change was mixed at the other buildings. The gain was too small to justify changing the live models.

== OLS and lasso perform as well as ridge

We refit the final inputs with ordinary least squares and with lasso, choosing lasso's penalty by time-ordered cross-validation within each training set.

#figure(tab((2fr, 1fr, 1fr),
  ([Model], [6-hour MAE], [24-hour MAE]),
  [Weekly baseline], [33.57], [33.57],
  [OLS], [9.59], [10.82],
  [Ridge (final model)], [9.63], [10.82],
  [Lasso], [9.84], [10.91]),
  caption: [Backtest MAE in kW averaged over the five buildings, all with the final inputs.],
) <tab-models>

The three linear models are nearly indistinguishable (@tab-models). Lasso was slightly worse. It dropped few inputs except at Building~X (@tab-penalties), and the inputs it dropped cost it a little accuracy.

#figure(tab((1.5fr, 1.2fr, 1.2fr, 1.5fr, 1.5fr),
  ([Building], [Ridge penalty], [Lasso inputs kept], [Largest coef. SD, OLS], [Largest coef. SD, ridge]),
  [Gore Hall], [0.18 / 0.32], [50 of 57], [4.84 / 3.96], [4.71 / 3.74],
  [Brown Hall], [0.10 / 0.10], [56 of 59], [16.50 / 14.24], [16.73 / 13.28],
  [Building~X], [17.8 / 17.8], [36 of 53], [1.42 / 1.90], [0.33 / 0.46],
  [Lil Bob Gym], [0.10 / 0.06], [55 of 59], [13.82 / 13.93], [14.40 / 12.72],
  [Morris Library], [0.10 / 0.10], [55 of 59], [5.09 / 5.79], [4.75 / 5.05]),
  caption: [Values are 6-hour / 24-hour. Ridge penalty: median over the five test periods (searched range 0.01 to 10,000). Lasso inputs: mean over periods and horizons. Coefficient SD: the largest standard deviation of any standardized coefficient across the five test periods.],
) <tab-penalties>

The penalties ridge chose explain the result. Except at Building~X, the median penalty was between 0.06 and 0.32, near the bottom of the range we searched, so ridge was nearly identical to OLS, and its coefficients varied across test periods about as much as OLS's did. Once the inputs were reduced to schedule, temperature and a few demand readings, the few hundred training examples were enough to estimate them without much help.

Building~X was the exception. It had the weakest daily and weekly patterns, leading ridge to choose a penalty of 17.8. That penalty did not change accuracy, but it made the coefficients much more stable: the largest standard deviation of a coefficient across the five test periods fell from 1.42 to 0.33 at 6 hours and from 1.90 to 0.46 at 24 hours. Ridge therefore cost nothing and protected us at the one building where the data were weakest. The accuracy itself came from encoding what the exploratory analysis showed, the schedule and the temperature, into the inputs.

== Challenges

Brown Hall remained the hardest building to predict. Brown Hall's live MAE was 12.83~kW, the highest of all five buildings, and its day-ahead backtest MAE more than doubled from its best period to its worst. It is also the building most sensitive to temperature, so it is most affected by changes in the weather. We would need more weeks of forecasts to test whether its errors grow when the weather changes quickly.

Our two horizons are hard to compare directly. The 6-hour forecasts were more accurate in the backtest, while the 24-hour forecasts had the lower MAE in the live week, but the API scored the two horizons on different target hours.

We first built the inputs and models around the two horizons the API scores, 6 and 24 hours. The dashboard, however, had to show model forecasts at any horizon from 1 hour to 1 week, so on December 12 we went back and generalized the input construction to any horizon up to 168 hours. The dashboard curve comes from ridge models trained at eleven fixed horizons (1, 6, 12, 18 and 24 hours, then every 24 hours up to 168), with linear interpolation between them. Weather forecasts reach only about 153 hours ahead, so for the last 15 or so hours of the curve the temperature input is the same hour one day earlier. Our backtest covers only the 6-hour and 24-hour models.

Our calendar had no holidays, so the model treated Thanksgiving Thursday and Friday as ordinary weekdays (@sec-bias). Coding them as weekend days was the obvious alternative, but in the simulated data Gore Hall's demand on those days (160 and 144~kW) stayed close to its weekday mean of 138~kW, well above its weekend mean of 95~kW, so the weekend profile would probably have overcorrected. With a single holiday in our data we could not estimate a holiday effect. A longer break, such as winter break, would need an explicit holiday input.

Monitoring was manual. A failed job could go unnoticed until someone checked, and a stale dashboard could look like a stopped forecasting job.

== Next steps

- *Simplify the model.* A model with the schedule indicators and one temperature slope per building would have matched our accuracy with fewer inputs and less to maintain.
- *Prepare for summer.* All of our data came from heating weather between about −2 and 23~°C. Cooling demand would make the temperature response V-shaped, which needs a second slope above a balance temperature.
- *Add prediction intervals* from later weeks of signed errors, as described above, and check their coverage for each building and horizon.
- *Compare horizons on the same target hours,* and test models with actual weather observations (as opposed to forecasts) to separate weather-forecast error from model error.
- *Add alerts* for a missed submission or an overdue dashboard update.

= Conclusion

Each hour we forecast five buildings' demand 6 and 24 hours ahead. Our initial linear regression model and neural network, trained on a full day of raw readings, improved upon the weekly baseline at the 6-hour horizon but struggled with day-ahead forecasting. The exploratory analysis showed why: each building followed its own weekday and weekend schedule, and demand responded to temperature at very different rates in different buildings. We turned those two observations into a small set of inputs and fit a ridge regression for each building and horizon.

In the backtest, ridge beat the weekly baseline in all 50 building, horizon and period comparisons, cutting the MAE by about 70%. In the live week ending December 11, the system submitted all 1,500 eligible predictions with an MAE of 9.02~kW, compared with 15.65~kW for the API baseline.

Looking back, the choice of estimator mattered much less than the choice of inputs. The schedule and one temperature slope per building explained nearly all of the predictable variation, and OLS and lasso did as well as ridge on the same inputs. The main open questions are how the models would handle summer cooling and a change in a building's schedule, and how to attach an honest range to each forecast.
= Team Contributions

*John Henry Cooper* wrote the code to collect data from the API. He analyzed how demand changed with time and temperature and helped develop and test the ridge models.

*Gabriel Dokus* developed the preprocessing pipeline and chronological data splits. He trained and evaluated linear regression and neural network models for both horizons and experimented with feature engineering, historical lookbacks and hyperparameter tuning.

*Connor Vitz* set up and documented the server. He implemented model versioning, automated submissions, backup forecasts and receipt storage. He also configured the timers for collection and submission.

*Hayden Taylor* built the dashboard and added the accepted forecasts alongside actual demand. He updated the site to handle changes in the API responses and display the scoreboard results.

*Om Patel* prepared the progress and final reports, helped correct the dashboard display and brought together the initial model comparisons, ridge backtests and live results.

We met throughout the project to discuss the data, model choices and results. We reviewed each other’s work and all contributed to the final report and presentation.

= Use of AI

We used Claude and ChatGPT to help write and revise the training and submission code, handle duplicate readings, select backup predictions, document the server and summarize its logs. We used Codex and ChatGPT to help analyze the saved forecasts, check the comparisons, draft and edit the report, and prepare the tables and figures.

== How we checked the results

We checked the observation counts against the 15-minute timeline and compared the API’s scoring flags with the age of the weather readings. We loaded the saved models and compared their predictions with the actual readings in the test sets. For the neural network, we also compared training and test errors to see how well the fit carried over to later hours.

We checked all 50 ridge comparisons against the individual test periods and verified the December 11 totals against Team 5’s scoreboard results. The project tests use simulated API responses to check rejected submissions and retries. We checked reliability against the receipts, service logs and API coverage figures.

== Where we saved the results

The training and test splits are in `data/training/` and the baseline models in `artifacts/baseline/`. We saved our exploratory figures and tables in `report/eda/` and the 100 backtest records in `report/modeling/backtest_folds.csv`. The December 7 dashboard export is in `docs/data/forecasts.json`.

The December 12 snapshot in `data/` includes readings, weather forecasts, both service logs and the `submissions/` and `receipts/` folders. The file `submission_log.jsonl` records each prediction’s source. The trained ridge models remain on the server.
