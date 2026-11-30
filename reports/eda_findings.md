# EDA findings: Karachi, 2026-05-02 to 2026-11-30

**Data.** 5,090 hourly rows (about 212 days). Weather comes from Open-Meteo (ERA5 reanalysis for everything older than
7 days, model analysis for the last week); air quality is CAMS model data, not station measurements (AQICN has no live
station in Karachi). After the fix described under "Data quality", 0% of the hours contain imputed values.
All times are UTC; Karachi local time is UTC+5. Numbers come from `reports/eda_summary.csv` and `reports/eda_facts.md`;
figures are in `reports/figures/`.

## Air Quality Index
- **Level and spread.** Mean 82.5, median 78, 90% of hours between 63 and 118, maximum 158. The distribution is right-skewed
  (skew 1.30): most hours are "Moderate", with a tail of worse hours. 12.5% of hours are at or above 101 ("Unhealthy for
  sensitive groups"). The "Unhealthy" band (151 to 200) was reached only briefly (maximum 158), and "Very unhealthy" (201+)
  never occurred in this period.
- **Daily cycle is weak.** The hourly means differ by only 2.9 points (highest at 14:00, lowest at 19:00), while the monthly means
  differ by 20.9 points. AQI is driven by multi-day conditions and the season rather than by the hour of the day.
- **Persistence.** Autocorrelation is 0.99 at lag 1 but 0.74 at lag 24: the level changes noticeably within a day, so a
  24 h forecast is much harder than a 1 h forecast. The ADF test (p = 0.006) suggests the series is stationary.
- **What drives it.** AQI follows PM2.5 most closely (Spearman 0.70), then SO2 (0.53), CO (0.45) and PM10 (0.38). Among weather
  variables, wind speed has the clearest link (-0.41: stronger wind, cleaner air), then humidity (-0.30) and precipitation (-0.22).
  Temperature (0.00) and UV (-0.03) show almost no monotonic link with AQI.
- **Modelling implication.** PM2.5 and its recent history and trend, together with wind speed, are the most useful inputs; the hour of
  the day matters little. A model has room to beat the naive baseline here (see the table at the end).

## Temperature
- **Level and spread.** Mean 29.5 °C, 90% of hours between 23.7 and 35.4 °C, range 16.8 to 42.6 °C, almost symmetric (skew -0.08).
  6.4% of hours are at or beyond the heat alert level (35 °C or more), mainly in May and June (the monthly boxplots reach 41 °C
  in May and 37.5 °C in June) and in an October warm spell.
- **Seasonal trend.** The 7-day mean falls from about 31 to 32 °C (May to July) to about 28 °C (August, September), rises again to
  about 30 °C in early October and then drops steadily to about 24 °C by the end of November (November median about 26 °C,
  minimum about 17 °C). This drift is why the ADF test does not call the series stationary (p = 0.41).
- **Daily cycle.** A smooth curve: coolest at 01:00 UTC (about 26 °C, 06:00 local), warmest at 08:00 to 09:00 UTC (about 34 °C,
  13:00 to 14:00 local); swing 7.7 °C.
- **Predictability.** Autocorrelation at lag 24 is 0.96 and the "now vs +24 h" plot is tight (r = 0.96). The naive baseline will be
  strong; models can only add a little in absolute terms.
- **Cross-links.** Temperature is strongly related to UV (0.72) and ozone (0.75) and negatively to humidity (-0.63).

## Precipitation
- **Almost always dry.** 92.5% of hours have exactly zero rain; values are small and quantised (bars at 0.1, 0.2, 0.3 mm/h, plotted on a
  log scale). The mean is 0.01 mm/h. One single hour of 3.7 mm/h (mid-September) dominates the statistics (skew 37.7, kurtosis
  about 2,000); other large hours are around 0.5 to 1.0 mm/h. The "7.5% IQR outliers" are simply all the wet hours, because
  the IQR is zero.
- **Timing.** Rain is concentrated in the monsoon months: the share of wet hours (>= 0.1 mm) is about 2% in May, 8% in June,
  15% in July, 14.5% in August, 9.5% in September, and only about 1% in October and November. A few isolated events occur in November.
- **Daily profile.** The peaks at about 08:00 and 10:00 UTC rest on very few wet hours (the 3.7 mm/h hour inflates 08:00) and should
  not be read as a real daily cycle.
- **Predictability.** Very weak: autocorrelation 0.17 at lag 1 and 0.11 at lag 24 (r = 0.11 for now vs +24 h).
- **Hazards.** Only one hour reached the 2.5 mm/h "moderate to heavy rain" level; the 7.6 mm/h heavy-rain level was never reached.
- **Modelling implication.** An R2 near zero (or negative) is expected for rainfall amount from any model, because one extreme hour dominates the
  variance and the rest is nearly unpredictable at 24 h. Rain is therefore also modelled as a probability (rain / no rain at t+24), and
  the amount is reported with that caveat.

## Humidity
- **Level and spread.** Mean 65.9%, median 70%, 90% of hours between 24% and 89%, range 6% to 100%; left-skewed (skew -0.90). 1.4% of
  hours are at or below 15% ("very dry air").
- **Strong daily cycle.** Highest around 00:00 to 01:00 UTC (about 81%, 05:00 to 06:00 local) and lowest around 08:00 to 09:00 UTC (about 47%,
  early afternoon); swing 35 percentage points. The spread is widest at night and in the morning.
- **Seasonal pattern.** Median about 70 to 75% from May to September (the humid monsoon season), about 60% in October and about 46% in
  November. October and November also have a very wide spread (from below 10% to 100%), because dry spells alternate with humid days after the monsoon.
- **Predictability.** Lag-24 autocorrelation is 0.88 (ADF p = 0.014, stationary) and the "now vs +24 h" plot is fairly tight (r = 0.88), but wider
  at low humidity.
- **Cross-links.** Humidity moves opposite to temperature (-0.63), UV (-0.60) and ozone (-0.65).
- **Modelling implication.** Hour-of-day and month features and the 24 h lag are all useful.

## UV index
- **Level and spread.** 49.9% of hours are exactly zero (night). The mean is 1.7 and the median 0.05, which shows the day/night split. The daytime maximum
  reaches 11.7 ("extreme"); 3.7% of hours are at or above 8 ("very high").
- **Daily cycle.** The dominant pattern: peak at 07:00 UTC (about 12:00 local, solar noon), swing 7.1. The seasonal change is small (monthly means differ by only 1.2).
- **Persistence.** Lag-24 autocorrelation is 0.98: the pattern repeats almost exactly every day. What remains is day-to-day variation from cloud and haze.
- **Cross-links.** UV is strongly related to temperature (0.72) and ozone (0.72) and negatively to humidity (-0.60) and NO2 (-0.56).
- **Modelling implication.** UV is the easiest metric to forecast; the naive baseline will be very strong.

## Wind
- **Speed.** Mean 9.7 km/h, 90% of hours between 3.7 and 15.5 km/h, maximum 20.5 km/h, almost symmetric (skew 0.02). It is windiest at 10:00 UTC
  (15:00 local, the sea breeze) and calmest at 01:00; daily swing 4.3 km/h, monthly swing 5.7 km/h. Lag-24 autocorrelation is 0.76 (ADF p = 0.002).
  No hour reached the 40 km/h "strong wind" level.
- **Link with air quality.** Wind speed is negatively related to SO2 (-0.70), NO2 (-0.63), CO (-0.47) and AQI (-0.41): calm air lets pollutants build up.
- **Direction.** The wind rose shows a very narrow range: the largest sector is west-south-west (about 247 degrees, roughly a third of the hours), followed by
  south-west (225 degrees) and west (270 degrees); together roughly three quarters of the hours come from 225 to 270 degrees, and
  very little comes from the north or east. This is consistent with the sea breeze and the south-westerly flow in Karachi (interpretation). Direction is an
  angle (359 and 1 degrees are neighbours), so it is modelled through sin and cos components and recombined with atan2.
- **Modelling implication.** Wind speed is harder to forecast than temperature or UV, so models have more room to improve on the baseline.
  Direction varies little, so the naive baseline will be hard to beat; direction is evaluated with the circular MAE.

## Cross-metric findings
- Two groups stand out in the correlation matrix. (1) The sunshine group: temperature, UV and ozone rise together (0.72 to 0.75) and fall with humidity
  (-0.60 to -0.65). (2) The pollution group: PM2.5 and PM10 (0.72), SO2, NO2 and CO (0.62 to 0.77), which are all pushed down by wind speed.
- AQI is closest to PM2.5 (0.70) and unrelated to temperature (0.00), so temperature is not a good single predictor for AQI.
- Precipitation has weak correlations with everything (|rho| below 0.22).

## Data quality and limitations
- **Gap found and fixed.** The first backfill contained 578 hours (about 24 days) of September with empty humidity, precipitation and wind values.
  They had been filled with constants, which showed up in the EDA as flat segments and histogram spikes. `src/check_gaps.py` showed
  that the forecast API returned empty values for 2026-09-03 to 2026-09-27, while the ERA5 archive was complete. The pipeline now
  uses ERA5 for all dates older than 7 days; the data now contains no imputed hours.
- **Source differences.** ERA5 is a 0.25 degree reanalysis and smooths extremes: the wind maximum is 20.5 km/h with ERA5 versus 32 km/h in the
  forecast API data used earlier. The last 7 days come from the forecast API, so a small level shift at that join is possible.
- AQI and pollutants are modelled (CAMS), not measured, and there is no live AQICN station in Karachi.
- The data covers May to November only; winter air quality, when pollution is often worse in South Asian cities, is not covered yet.
- Several alert thresholds were never reached in this period (AQI 201+, wind 40 km/h+, heavy rain 7.6 mm/h+), so the Alert agent cannot be checked against
  real events for those hazards.

## What this means for modelling
| Metric | Lag-24 autocorrelation | Rough R2 of the naive 24 h baseline* | Expectation |
|---|---|---|---|
| UV index | 0.98 | 0.96 | Baseline very strong; small gains |
| Temperature | 0.96 | 0.92 | Baseline strong; small gains |
| Humidity | 0.88 | 0.75 | Moderate gains from hour-of-day and recent trend |
| Wind speed | 0.76 | 0.52 | Good room for improvement |
| AQI | 0.74 | 0.48 | Good room for improvement |
| Precipitation | 0.11 | below 0 | R2 near zero for any model; use rain probability |

\* For a stationary series, persistence has an R2 of about 2 x rho - 1. This is only a rough guide; the real baseline scores will be measured.

Decisions:
- Use lag-24, rate-of-change and rolling-mean features (already built) and keep the cyclic hour and day features.
- Model rain as a probability and report amount and probability separately.
- Use a time-based split with a 24 h gap. With about 5,066 labelled hours the periods are roughly: train May to late September,
  validation late September to late October, test late October to late November. The training period is mostly monsoon (humid,
  rainy) and the test period is post-monsoon (dry, cooling), so the test is a realistic check of seasonal drift and gives the
  Drift agent and the daily retraining a real purpose.
- Compare every model with the naive baseline and report skill, not only RMSE.
- Exclude any hour with imputed values (and the 24 h around it) from training and evaluation, so that models never learn from filled-in data.