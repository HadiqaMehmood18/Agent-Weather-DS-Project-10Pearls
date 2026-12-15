# Model comparison

Five model types against the naive 24 h baseline (the value from 24 h before the target time), scored on validation and test with the same rows (every 3rd origin).

Validation: 8 October – 10 November 2026.  
Test: 11 November – 14 December 2026.

## Main findings

- **Persistence is a strong baseline at 24 h.** Temperature, UV and humidity repeat a daily cycle (lag-24 autocorrelation 0.88 to 0.98), so "the value from 24 h ago" already contains the cycle; the 24 h change that remains is mostly weather noise.

- **Models of levels fail under seasonal change.** Trained on May to October (monsoon), they were tested on November to December (dry, cooling): the level forest was 234% worse than the baseline for temperature because it cannot predict outside the range it was trained on. Models of the 24 h change (delta) avoid this.

- **Model choice on validation did not carry over to the test period.** SARIMAX won validation for temperature but was 44% worse than the baseline on test. A fixed split is a weak guide when the season changes; this is the reason for daily retraining and the Drift agent.

- **Where models help (LSTM test skill against the baseline):**
  - Precipitation: +3.2%
  - Rain flag: +4.5%
  - Wind sine: +4.3%
  - Wind cosine: +5.9%
  - Wind direction: +0.2%

- **The LSTM:** It underperformed the naive baseline on US AQI (-5.5%), temperature (-22.6%), humidity (-9.2%), UV index (-10.8%) and wind speed (-25.0%). It achieved small improvements on precipitation, rain flag and wind components, with virtually no improvement in wind direction. Overall, it did not demonstrate a consistent advantage over persistence.

## Decision

The registry also treats the naive baseline as a candidate, so the system never serves a model that is worse than persistence.