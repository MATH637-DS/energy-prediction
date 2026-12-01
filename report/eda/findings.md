## 1. Overview:

General eye test:
1. **Classroom** Seems to follow pretty steady daily trends, with weekends being significantly lower energy demand. general demand seems to go up every week, which makes sense with temperatures getting colder. Usage falls significantly around the same time every night, which makes sense with classrooms closing, and rises dramatically when tehy open before steadily decreasing as the day gets colder. Could probably get a good estimate with just temperature and day of week with a time block.
2. **Residence Hall** follows the same general trend every day, scaled up and down inversely with daily temp. As it gets colder, more energy is used, but the ratio based on time of day stays fairly constant. 
3. **Laboratory** is noisy as hell idk.
4. **Recreation Center** Same thing as residence hall. strict daily trend seeming to vary pretty directly with temperature. 
5. **Library** looks lke classroom

## 2. Hourly Profile:

Classroom, recreation center, and residence hall show significant change based on weekday vs weekend usage. Laboratory is literally all noise. library is basically the same

## Autocorrelation:

We're looking at autocorrelation vs lag, basically how much the value of demand at a certain time correlates with the demand x hours in the past. Values of note are lag = 6,24,168 (6 hours, one day, one week). An autocorrelation near 1 means that the usage at time x positively correlates with the usage x-lag hours in the past. Near -1 means the same but negative correlation, and near 0 means minimal correlation. 

The (48,144) peak dip we see is based off of how often a day is mismatched with a weekday/weekend. For instance, looking at classroom at 96 hours (4 days) lag, saturday is matched with tuesday, sunday with wednesday, Wednesday with sunday, Thursday with saturday. We already know weekend vs weekday has a significant impact on energy usage, so we expect to see a dip in autocorrelation, which we do. If we see less of a dip, or if autocorrelation peaks lower at 24 and 168h where there are 1 or 0 such mismatches, this indicates that day of week has less of an impact. If autocorrelation at 24h is greater than 168, this indicates that temperature plays a bigger role than schedule, since knowing the usage yesterday, when the weather was similar, tells us more than knowing the usage at the exact same time last week.

**Laboratory:** again is all noise

**Classroom:** We see high peaks at 24 < 168, indicating that most of the variation can be attributed to schedule (clock and calendar). AC of .88 at 168 indicates that usage has little to do with temperature. 
**Library:** High peaks across the board, but highest at 24h, indicating strong dependence on schedule and weaker but significant dependence on temperature

**Residence:** Strong daily (.81) peak, weaker weely peak (.66), signifies that temperature change is a significant predictor.

**Recreation:** Similar to residence

## Impact of DST

We see a clean hourly shift with a average increase across the board, which makes sense since the weather got colder

## 