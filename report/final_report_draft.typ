#set document(title: "Forecasting campus electricity demand", author: ("John Henry Cooper", "Connor Vitz", "Gabriel Dokus", "Hayden Taylor", "Om Patel"))
#set page(paper: "us-letter", margin: (x: 0.9in, y: 0.85in), numbering: "1", header: align(right, text(size: 9pt, fill: luma(95))[MATH 637  /  Campus electricity forecasting]))
#set text(size: 12pt)
#set par(leading: 0.66em)
#set heading(numbering: none)
#show heading.where(level: 1): set text(fill: rgb("#18485a"))
#let chart(path, cap, w: 100%) = figure(image(path, width: w), caption: cap)
#let tab(cols, heads, ..cells) = table(columns: cols, align: (x, y) => if x == 0 or cols.len() == 2 { left } else { right }, inset: (x: 6pt, y: 5pt), stroke: none, table.header(..heads.map(h => strong(h))), table.hline(), ..cells, table.hline())

#text(size: 25pt, weight: "bold")[Forecasting Campus Electricity Demand]

MATH 637 - University of Delaware - December 10, 2026

John Henry Cooper, Connor Vitz, Gabriel Dokus, Hayden Taylor, and Om Patel

= Findings

The goal of the project was to predict how much electricity five campus buildings would use in a particular hour. Each hour, our system takes the latest available readings and weather forecasts, and makes ten predictions of energy demand in kilowatts. The ten predictions are divided into two predictions per building, one for six hours ahead and one for 24 hours ahead. The project API simulates building demand using real Delaware weather. Each forecast must reach the API before the hour begins, even when a meter reading or a weather forecast arrives late. 

We checked the accuracy of our predictions against the actual readings. To do this, we use two metrics: mean absolute error (MAE) and root mean squared error (RMSE). MAE measures the average size of the errors in our predictions, while RMSE gives more weight to larger errors. Both metrics are measured in kilowatts (kW). 

When comparing our first models, we found that using the previous day's electricity readings (taken every 15 minutes) to predict demand six hours ahead worked better than simply using the demand from the same time last week. However, for predictions 24 hours ahead, the improvement was much smaller.

Our current model uses ridge regression. It estimates each building's schedule, adjusts for the temperature forecast at the target, and uses demand already published when the prediction is made. In five successive test periods, we found that our model outperformed the baseline approach of copying the previous week's demand.

#figure(tab((2fr, 1fr, 1fr), ([Evaluation], [6-hour MAE], [24-hour MAE]),
[Weekly rule, backtest], [33.57 kW], [33.57 kW],
[Ridge, same backtest], [9.63 kW], [10.82 kW],
[Accepted forecasts, API scoreboard], [9.87 kW], [10.47 kW]), caption: [Backtest values average the five folds and five buildings equally. The scoreboard looks at eligible predictions submitted during the submission window.])

The main issue was coverage. Using data from December 7, the API evaluated 810 submitted predictions out of 1,505 eligible opportunities. Brown Hall had the largest live mean absolute error (13.38 kW). So this deviation between buildings was higher than originally expected and one could expect different performance depending on the building.


#pagebreak()
= Data Preparation

Each observation contains one timestamp, five demand values, weather, a publication time, and quality and scoring flags. The target is to predictthe reading at exactly 6 hours and 24 hours ahead of the current time. 

#figure(tab((1.7fr, 1.2fr, 1fr, 1fr), ([Building], [API identifier], [Mean kW], [SD kW]),
[Gore Hall], [classroom], [127.12], [62.25],
[Brown Hall], [residence], [214.34], [54.18],
[Building X], [laboratory], [267.98], [13.28],
[Lil Bob Gym], [recreation], [163.96], [41.77],
[Morris Library], [library], [157.63], [48.57]), caption: [Demand levels and standard deviations in the exploratory archive, October 27–November 20. The same error has a signifigantly different meaning for each of the buildings.])

== What entered the analysis

We organized the readings by timestamp and placed them on a regular 15-minute timeline so each day could easily be compared to the previous day. We removed duplicate records and flagged conflicting readings recorded at the same time. We kept missing readings as empty slots to make sure that yesterday's demand still refered to the correct time.

The initial analysis used 2,291 readings up to November 20. The saved archive extends the readings to December 1. The extension contains 3,366 of the 3,367 expected timestamps since October 27 at 20:15 UTC, with one missing reading on November 20 at 02:00 UTC. Of the archived readings, 60 did not have a real time measurement to evaluate forecasts, leaving 3,306 usable readings.

The dashboard includes newer API readings and a seven-day performance summary. Since the dashboard, saved archive, and original training data cover time periods different periods and therefore use different datasets, each result below states which data 
source it uses.

#pagebreak()
= Day of Week and Time Analysis

#chart("eda/figures/02_hourly_profile.png", [Average 15 minute demand grouped by campus hour and weekday or weekend. The opening and closing hours separate the classroom and library from the other buildings.])

Both Morris Library and Gore Hall had clear changes in energy consumption based off of whether the building was open or closed. Gore Hall averaged 138 kW on weekdays and 95 kW on weekends in the exploratory record. During the weekdays, there was a sharp increase in demand when the building was open. This trend was not seen during the weekend since the building remained closed. The Morris Library also rose sharply around 08:00 local, but its evening demand stayed high until about 22:00 since the library remains open much later into the evening. Treating both the library and classroom as the same building would have hidden the different patterns in their demand. Also it became clear that the classroom demand was very sensitive to whether it was a weekday or weekend. The library had a more consistent demand pattern across the week.

Brown Hall and the gym drew more average daily power on weekends in this sample. Brown averaged 228 kW on weekends and 210 on weekdays. For the gym, means were 181 and 158 kW respectively. Additionally, there were seemingly evident patterns throughout the day for both buildings based on whether it was a weekday or a weekend for the recreational facilities while for the residence halls, the patterns were less distinct based on the day of the week.

Building X maintained a comparatively steady load, averaging 267–268 kW on either day type. The simulation gives us electricity readings without occupancy or equipment telemetry, so these are observed patterns rather than measured causes.

At a one-week lag, the correlation between demand readings was 0.88 at Gore Hall but only 0.24 at Building X. Brown Hall had a stronger daily correlation (0.81) than weekly correlation (0.66).

The preliminary analysis helped us determine that the time, building type, and occupancy patterns all play a role in energy consumption.

#pagebreak()

= Temperature and Forecast Analysis

#chart("eda/figures/05_temperature_response.png", [Daily mean demand against daily mean observed temperature. Each fitted line describes one building over 23 days in the exploratory period.])

Brown Hall had the steepest daily response. A 1 °C lower mean temperature corresponded to 9.02 kW more mean demand, with a fitted R² of 0.98. The gym's slope was −6.62 kW/°C (R² 0.97). The library, classroom, and laboratory slopes were −4.43, −2.60, and −1.84 kW/°C respectively. A warm week followed by a cold week can  make future forecast too low and the opposite could make future forecast too high if weather remains unaccounted for. This tells us that the temperature is an important factor but to actually use it in our predictions, we need to predict future weather conditions. 

For today's predictions to be accurate, we need to predict the weather accurately. The weather forecast is not perfect and can be off by a few degrees. We matced archived forcasts to their actualy temperatures and found that with 566 six-hour matches, the average forecast minus observed temperature was −0.39 °C and the absolute error averaged 1.28 °C. For 548 day-ahead matches, those values were −0.28 °C and 1.27 °C. We see similar errors for both horizons, which means that the weather forecast would not cause a major difference between the two horizons.

The temperature forecasts had an RMSE of 1.61 °C at both 6 and 24 hours ahead. For Brown Hall, a 1 °C temperature error would change the estimated daily average demand by about 9 kW. However, hourly demand predictions also depend on the building’s schedule and past demand, so we can not directly translate temperature errors into demand errors using this daily relationship.

#pagebreak()
= Training and Testing the Initial Models
We first tested whether recent demand and weather readings could predict a building’s demand better than using its reading from the same time one week earlier. For the 6 hour forecast, we prepared both 6 and 24 hour input windows. For the day ahead forecast, we prepared a 24 hour window. Each 24 hour window had 96 quarter-hour slots, with five building demand readings, the outdoor temperature, and a flag for stale data at each slot. That gives the model 672 inputs. 

We kept stale readings as part of the input history and dropped any window with missing, late, or nonfinite values. The linear regression used standardized inputs to predict demand for all five buildings. The neural network used one hidden layer with 32 ReLU units shared across the five outputs. We fit the network’s scaler on the training data and trained it for 1,000 epochs using Adam with a learning rate of 0.01 to minimize mean squared error. We trained a separate model for each horizon so it could predict demand directly at 6 or 24 hours ahead.

We used the first 80% of eligible hourly forecast times to set the training cutoff. For training, we included every eligible 15 minute window whose target demand reading had been published by the first test cutoff. That gave us 1,643 training windows for the 6 hour forecast and 1,515 for the 24 hour forecast. The saved test sets had 105 and 101 hourly forecast times, respectively. For the original November 15–20 comparison, we also needed a usable live reading from the same time one week earlier. That left 100 6 hour forecasts and 98 day ahead forecasts to compare.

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
  caption: [Everything in kW. Building rows show mean absolute error (MAE). Pooled scores weight each building and scored hour equally. Root mean squared error (RMSE) gives more weight to large misses.],
)

We combined the errors across buildings and compared both models with the baseline of using demand from the same time last week. The linear model lowered MAE by 30% at 6 hours and by just 1% at 24 hours. The neural network lowered MAE by 22% at six hours, but its day ahead MAE was 47% higher than the baseline. Building X had especially high day ahead RMSE because the network overfit the training data and made some large errors on the test set. These results led us to test whether fewer inputs or a different model could improve the forecasts.

#pagebreak()
= Inputs for the Ridge Model

We used ridge regression to predict demand for each building 6 and 24 hours ahead. For a noon submission, we used the information available by 11:50 a.m. This gave us 10 minutes to make the predictions, submit them, and try again if needed. Our initial models could use an extra five minutes of data. We used the same 10 minute cutoff for ridge in training and in live submissions.

#figure(tab((1.35fr, 2.8fr), ([Input], [What we used]),
[Building schedule], [The hour we were predicting and whether it fell on a weekday or weekend.],
[Outdoor temperature], [We used the latest weather forecast we had by the cutoff. From it, we took the temperature for the hour we wanted to predict and the average forecast temperature for the two hours leading up to it, using the values available.],
[Demand one day earlier], [The building’s demand 24 hours before the target. If that time was still ahead of the cutoff, we used the latest published reading.],
[Demand one week earlier], [The building’s demand at the same time one week before the target, if the reading had been published by the cutoff.],
[Average demand], [The building’s average demand over the 24 hours before the cutoff. We needed at least 72 of the 96 quarter-hour readings to calculate it.]), caption: [Inputs used for the 6 and 24 hour ridge forecasts.])

For the 6 hour forecast due at noon, we could use yesterday’s 6 p.m. reading to predict demand at 6 p.m. today. For the 24 hour forecast, we would need today’s noon reading to predict demand at noon tomorrow. At 11:50 a.m., that reading was still 10 minutes away. We used the latest published reading instead and recorded how old it was.

We let the effect of temperature change over the course of the day. At Gore Hall, we estimated it separately for morning warm-up, daytime, and night. At Morris Library, we added an evening period. Building X had fairly steady demand, and its average daily demand changed the least per degree of temperature change. We used all hours together to estimate that effect. We still used the forecast temperature for each hour, but a 1 °C change had the same effect in the model in the morning and at night.

If we were missing the target hour’s temperature forecast or the reading from the same time last week, we left that example out of training. For live submissions, we could use a backup prediction when we were missing an input.

#pagebreak()
= Training and Testing the Ridge Models

We trained two ridge models for each of the five buildings, one for 6 hours ahead and one for 24 hours ahead. This gave us ten models, so the weights could change depending on the building and how far ahead we were predicting. Each model learned how much to adjust its prediction based on the building’s schedule, the temperature forecast, and past demand. For example, during a cold week at Brown Hall, both yesterday’s demand and the average demand over the past 24 hours could be high. When two inputs move together like this, several combinations of weights can give similar predictions on the training data. Ridge adds a penalty for large weights, so when two combinations fit about equally well, it favors the one with smaller weights overall. We first normalized the  inputs so the penalty would not unfairly impact a specific input. For each model, we used RidgeCV to test 25 penalty values spaced evenly on a log scale from 0.01 to 10,000. For each value, it estimated how closely the model would have predicted each training reading if that reading had been left out. We used the penalty with the lowest average squared error.

== How we tested the models

We put the forecast times in order and tested five periods in a row. Each period had 48 usable forecast times per building at each horizon. A period could last more than two days if we had to skip hours with missing inputs or unusable demand readings. Before each period, we trained the models again using the history up to that point. We dropped training examples if the demand they predicted was for a time after the first test cutoff. From the first test to the last, the training set grew from 413 to 605 examples for the 6 hour model and from 396 to 589 for the 24 hour model. We tested ridge and the weekly rule on the same examples.

For ridge, we checked the time of the demand reading at the training cutoff. Our initial model comparison also checked when that reading was published. RidgeCV could use neighboring hours during training, so the five later test periods give a better picture of how the model handles new forecasts. We also chose the time-of-day groups after looking at readings through December 1, including some of the test dates. Testing those same groups on later data would give us a better check on that choice.

== How we updated the models

Our system makes forecasts automatically every hour. To retrain the ridge models on newer readings, someone on the team runs `train-models`. The server guide suggests doing this about once a week or after a model change. Each building needs at least 48 usable examples for its 6 hour model and 48 for its 24 hour model.

We save all ten models together. We record the training date, the latest reading, and each model’s training count, last forecast time, and chosen penalty. Once the full set is saved, the next hourly submission uses it. The server keeps the version history. The public scoreboard measures accuracy across all submitted predictions, so we cannot use it to tell which version made a prediction or whether we used a backup.

#pagebreak()
= How Ridge Compared with the Weekly Rule

#figure(tab((1.55fr, 1fr, 1fr, 1fr, 1fr, 1fr), ([Building], [Weekly MAE], [Ridge MAE 6 h], [Ridge MAE 24 h], [Ridge RMSE 6 h], [Ridge RMSE 24 h]),
[Gore Hall], [28.70], [8.02], [8.19], [10.25], [10.12],
[Brown Hall], [53.25], [13.58], [15.95], [17.04], [19.86],
[Building X], [16.24], [8.38], [8.69], [10.49], [10.79],
[Lil Bob Gym], [39.24], [9.66], [11.98], [12.30], [15.04],
[Morris Library], [30.42], [8.50], [9.30], [10.90], [11.85]), caption: [Average error in kW over the five test periods. Both horizons predicted demand for the same target hours, so copying last week’s reading gave the same weekly MAE for both.])

Ridge had a lower MAE than copying last week’s demand for every building, at both horizons, in all five test periods. That gave us 50 comparisons. Giving each building and period equal weight, the weekly rule missed by 33.57 kW on average. Ridge lowered that to 9.63 kW at 6 hours and 10.82 kW at 24 hours, improvements of about 71% and 68%. Average RMSE fell from 38.48 kW to 12.19 and 13.53 kW, respectively. We calculated RMSE for each building in each period before averaging the results.

Brown Hall showed the largest improvement. Its 6 hour MAE was about 39.7 kW lower with ridge, though it still had the highest error of the five buildings. Moving from 6 to 24 hours added more than 2 kW to the MAE at both Brown Hall and the gym. The increase was much smaller at Gore Hall and Building X. Gore Hall’s regular schedule and Building X’s steady demand may help explain why their forecasts held up a day ahead.

#chart("modeling/figures/03_ridge_accuracy.png", [Ridge errors for predictions 6 and 24 hours ahead. MAE measures the average size of an error. RMSE gives more weight to larger errors.])

We compared ridge with the weekly rule here because both used the same test cases. We tested the initial linear model and neural network on earlier dates, with a different cutoff and different rules for which readings to include. Their scores alone cannot tell us how much of the difference came from switching models.

#pagebreak()
= How Forecast Errors Changed Across Test Periods

#chart("modeling/figures/04_ridge_accuracy_by_fold.png", [Ridge MAE in each of the five test periods. Each point gives the average error across 48 forecast times.])

Brown Hall’s 6 hour MAE ranged from 7.09 to 16.59 kW across the five tests. At 24 hours, it ranged from 9.47 to 20.13 kW. Building X was more consistent, with a 24 hour MAE between 6.62 and 9.84 kW. A building manager looking only at the campus average would miss how much the error at Brown Hall changed from one period to the next.

The model could also miss in different directions. For the test starting November 25, our 6 hour predictions at Gore Hall were 7.52 kW too low on average. In the next test, they were 5.88 kW too high. Over ten days, those errors would partly cancel out. Predictions for nearby hours also share many of the same readings and weather conditions. Counting them as independent would make our estimate of future accuracy look more precise than it is.

We also checked whether a recent miss could help us correct a later forecast. In our earlier model using schedule and observed temperature, Brown Hall’s errors one hour apart had a correlation of 0.86. For errors six hours apart, it fell to 0.16. This gives us little reason to carry the full error from the latest reading into a 6 hour forecast.

Our model gives one demand estimate for each hour. The graph shows how average error changed across test periods. To give a range for an individual prediction, we would need errors from forecasts made on new data for that building and horizon. We would then check how often actual demand fell inside the range over several later weeks. The earlier temperature analysis used observed weather, so its errors answer a different question. We would also check sudden weather changes and backup forecasts separately, since a range based on ordinary forecasts could be too narrow for those cases.

#pagebreak()
= How Clock Changes and Holidays Affected Demand

#chart("eda/figures/04_dst_ramp.png", [Weekday demand before and after the clocks changed on November 1. The graph uses UTC for both periods.])

Gore Hall and Morris Library had their sharpest morning increase around 8 a.m. on campus both before and after the clocks changed. On the graph, that same increase moved from 12:00 to 13:00 UTC. During the week of the change, looking back exactly 168 hours could give us a reading an hour away from the opening time we wanted. Including the campus hour as an input helped the model keep track of the building’s schedule.

== What happened over Thanksgiving?

#figure(tab((1.8fr, 1fr, 1fr, 1fr), ([Local date], [Gore Hall (kW)], [Library (kW)], [Air temp. (°C)]),
[Wed., Nov. 25], [181.6], [205.0], [4.4],
[Thu., Nov. 26], [160.0], [178.5], [8.8],
[Fri., Nov. 27], [144.4], [166.1], [10.3],
[Sat., Nov. 28], [95.5], [154.8], [9.3]), caption: [We averaged the 96 quarter-hour readings for each day. Both the weather and the day of the week changed across these dates.])

At Gore Hall, average demand fell from 181.6 kW on Wednesday to 160.0 on Thanksgiving and 144.4 on Friday. Both days were still well above Saturday’s 95.5 kW. Thursday and Friday were also warmer than Wednesday, so the decrease alone does not tell us whether the building closed. We kept Thursday and Friday as weekdays in the model because we could not tell whether the simulation followed the university’s holiday schedule.

If a building changes its opening time, we would look for a pattern around the morning rise. The model might predict too much demand on one side of the rise and too little on the other. A change in the building’s usual demand could also show up overnight. Looking at errors by building and hour could help us tell a schedule change from a single cold spell before we retrain. Our data cover one fall clock change and one Thanksgiving. We would need more data to see how the models handle summer cooling, longer breaks, or lasting changes in occupancy.

#pagebreak()
= How We Collected and Checked the Data

We ran the collector on a DigitalOcean server using Ubuntu 24.04. A systemd timer started it one minute after each quarter hour, even when nobody was logged in. Each time, the collector signed in, refreshed the building information, and requested up to 96 timestamps at a time. It saved each group of readings to a JSON Lines file and recorded where to start the next request. For weather, it went hour by hour from its last saved position and requested the forecast available at each hour.

#figure(tab((1.3fr, 2.6fr), ([What happened], [How the collector handled it]),
[Missed collection], [The timer could run after a missed start and pick up from the last saved position.],
[Crash after saving], [The next run could save the same readings again. When loading the data, we removed identical copies and rejected conflicting values for the same time.],
[Too many requests], [We spaced requests 2.1 seconds apart. For a 429 response, we waited as long as the API requested. For network or server errors, we increased the wait between attempts, up to five attempts.],
[Missing weather forecast], [If the API returned 404, we moved to the next hour. The model could use an earlier forecast if we had received it by the cutoff and it covered the target hour.]), caption: [We could recover missing history later. For a live prediction, we could only use data available by its cutoff.])

Through December 1, we collected 99.97% of the expected quarter-hour readings. Of the 3,367 expected readings, 3,306 (98.19%) could be used to check forecast accuracy. Another 60 were marked stale. We could use those readings as past demand, but we lacked a fresh measurement to score a prediction for those times. Since the collector could catch up later, a nearly complete archive also does not tell us how often we submitted predictions on time.

We could check the last and next scheduled runs and read the service log on the server. We monitored it manually, so a failed request could go unnoticed until someone checked. The files in the repository show which readings we collected. To measure how often collection ran late or how long each recovery took, we would also need the server logs.

#pagebreak()
= How We Submitted Forecasts on Time

For a forecast due at noon UTC, the API opened at 11:45. The collector ran at 11:46, the model used data available by 11:50, and the submission job started at 11:51. The two jobs shared a file lock so only one used the team’s API access at a time. The submission job could wait up to three minutes for the collector to finish, leaving less time to send the predictions.

+ *Check the deadline.* We used `GET /v1/status` to check which round was open and when it closed. If we already had a receipt or the window had closed, we skipped the round and recorded why.
+ *Make all ten predictions.* For each building and horizon, we tried the current model first. If its prediction was missing, invalid, or outside 0–100,000 kW, we tried the reading from the same time last week. Next we tried the daily demand input, which is the latest published reading for a 24 hour forecast. We recorded the source of each new prediction. We needed ten valid predictions to submit.
+ *Save and send the request.* We checked that each building and horizon appeared once, rounded demand to two decimal places, and saved the versioned JSON file before sending it to `/v1/predictions`. The API locks the round after the first accepted submission. If we lost the reply, we could resend the exact file so the API could recognize it.
+ *Record the result.* We saved a receipt when the API accepted the predictions. For network errors, rate limits, or server errors, we could try again until 30 seconds before the deadline. We logged failed attempts, skipped rounds, and unexpected errors separately. A dry run saved a preview in its own directory.

Once the deadline passed, we could no longer submit for that hour, so the timer skipped missed rounds. A missing weather forecast could still affect a round that ran on time. For example, if one building’s ridge model lacked a temperature forecast for its target hour, we could use last week’s demand and still send all ten predictions. We would need the server logs to count how often we used a backup.

We tested these steps with simulated API replies to check that the code validated all ten predictions, selected backups, and retried failed requests. We used the actual scoreboard and acceptance times on the next page to check how the system performed in use.

#pagebreak()
= Accuracy and Coverage of Our Live Forecasts

The December 7 scoreboard covers the week starting November 30 at 03:00:30 UTC and ending just before the same time on December 7. Accuracy tells us how close our submitted predictions were to the readings the API could score. Coverage tells us how many eligible predictions we actually submitted. A missed submission lowers coverage. The API leaves out targets still waiting for evaluation and readings it excludes because of data quality.

#figure(tab((1.05fr, 0.95fr, 0.95fr, 1.4fr, 1fr), ([Horizon], [MAE (kW)], [RMSE (kW)], [Scored / eligible], [Coverage]),
[6 hours], [9.865], [12.659], [450 / 795], [56.6%],
[24 hours], [10.471], [13.468], [360 / 710], [50.7%],
[Overall], [10.135], [13.025], [810 / 1,505], [53.8%]), caption: [Results from the December 7 dashboard. The API counts each prediction separately, with ten predictions in a complete hourly submission.])

#figure(tab((1.55fr, 1fr, 1fr, 1.45fr), ([Building], [MAE (kW)], [RMSE (kW)], [Scored / eligible]),
[Gore Hall], [8.780], [11.072], [162 / 301],
[Brown Hall], [13.379], [17.196], [162 / 301],
[Building X], [8.558], [11.122], [162 / 301],
[Lil Bob Gym], [11.333], [13.664], [162 / 301],
[Morris Library], [8.622], [10.934], [162 / 301]), caption: [The API combines the 6 and 24 hour predictions for each building. The earlier backtest gives separate results for each horizon.])

The dashboard also showed ten hourly submissions in a row, from December 6 at 19:00 to December 7 at 04:00 UTC. The API accepted all ten between 51 minutes 10 seconds and 51 minutes 14 seconds past the preceding hour, nearly nine minutes before each deadline. Of those 100 predictions, only 15 had a matching demand reading in the export. Many of the target hours were still ahead, so we used the scoreboard’s larger set of evaluated predictions to report accuracy.

Across the week, we missed 695 of the 1,505 eligible predictions. The API can count hours before our first submission, and 24 hour predictions take longer to reach their target than 6 hour predictions. From the scoreboard alone, we cannot tell how many misses came from starting late, server downtime, or a missed deadline. It also does not show which model version or backup produced each result. Our overall MAE of 10.135 kW describes the 810 predictions the API scored. The ten recent submissions show that we met those ten deadlines.

#pagebreak()
= The Server and Dashboard

We used Python to collect readings, prepare inputs, make predictions, and check accuracy. We used pandas to line up timestamps, scikit-learn for linear and ridge regression, and PyTorch for the neural network. The uv lockfile kept the package versions the same on the server, on our computers, and in the dashboard workflow. The ridge models were small enough to make all ten predictions on the collection server.

== Why we used a server

We used a 1 GB Ubuntu Droplet that cost 6 US dollars per month. A laptop could run the code, but we could miss a deadline if it went to sleep or lost its connection. Running it on several laptops also risked two people submitting for the same hour. A hosted job that started fresh every hour would have to restore the models, saved requests, and last collection position before the deadline. On one server, we could keep these files, the receipts, and the shared lock together. We took on the monthly cost and responsibility for backups and monitoring.

== How the dashboard works

We used GitHub Actions to update the public dashboard at 17 minutes past each hour, after relevant changes to the main branch, or when we started an update manually. The update uses a team key stored as a repository secret to request the current status, recent readings, accepted submissions, and scoreboard. It combines the new readings with our saved history, matches forecasts with readings for the same target time, and selects our team’s scores. GitHub Pages serves the site, and the browser checks the exported data every five minutes.

Hosting the dashboard on the Droplet could show newer data, but it would put a public application on the same server that has to meet the hourly deadline. Asking each visitor’s browser to call the API would expose the team key and make more requests. Publishing a static site lets people view the results independently of collection and submission. They see only the fields we export, and new readings appear after the next update.

On the dashboard, we can choose a building and date range, compare demand readings with accepted predictions, and see separate scores for 6 and 24 hours ahead. It also shows the latest reading, acceptance time, next deadline, and when the data were updated. The export includes only recent submissions and part of the server history. A gap between the repository archive and the recent API readings can therefore appear on the graph even if the server collected data in between.

#pagebreak()
= Team Contributions and Use of AI

*John Henry Cooper* wrote the code to collect data from the API and analyzed how demand changed with building schedules and temperature. He built the inputs for ridge, fit the models, and tested them across successive periods. We used his saved results to compare the buildings.

*Gabriel Dokus* organized the quarter-hour readings into training windows and split the data by time. He built, trained, and saved the initial linear regression and neural network models for both 6 and 24 hours ahead.

*Connor Vitz* set up the collection server and wrote the server guide. He built the commands for saving model versions and submitting forecasts, including how the system chose backup readings, saved receipts, and started each job on time.

*Hayden Taylor* built the forecast dashboard. He added accepted predictions, their matching demand readings, and the official scoreboard. He also updated the site when the API changed its response format or made more results available.

*Om Patel* prepared the progress and final reports and helped fix the dashboard. He brought together the results from the initial models, the ridge tests, and the live submissions.

== How we used AI and checked the results

We used AI to help write code and prepare the reports. The project history credits Claude with helping update training, submissions, backup forecasts, duplicate readings, and the server guide. For the earlier report, we used AI to draft text and recalculate the linear and neural network results from the saved models and test data. For the final report, Codex helped us compare the text with the code and saved results and revise the wording.

Our checks included counting distinct timestamps and stale readings, comparing ridge with the weekly rule in each test period, and matching the dashboard totals to the dates covered by the API scoreboard. The repository also includes tests that simulate different API replies during submission and dashboard updates. Our team is responsible for the model choices, reported results, and their interpretation.

== Where we saved the results

The original training and test splits are in `data/training/`, and the saved baseline models are in `artifacts/baseline/`. The tables and data behind our exploratory figures are in `report/eda/`. We saved the 100 model and test-period records in `report/modeling/backtest_folds.csv`. The live scores and recent acceptance times came from the December 7 dashboard export at 03:52:57 UTC in `docs/data/forecasts.json`. The full weather forecasts, active ridge models, receipts, and submission logs are stored on the server.
