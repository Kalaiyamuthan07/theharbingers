# Three-minute demo script

Turn Wi-Fi off first. Then run `uv run python prometheus.py start` and open `http://127.0.0.1:8000`.

| Time | Show | Say |
|---|---|---|
| 0:00 | Situation tab, BLIND02, step 18 | "Sensors are failing. Hatched cells have never been observed. Everything here comes only from packets that had arrived by this step." |
| 0:25 | Press **Play timeline** and stop at step 30 | "The wind just swung from about 80 to 320 degrees. The forecast and all the crew orders follow the scenario's own wind packets." |
| 0:45 | Sources panel | "Nobody told the system DRONE_B is faulty. It noticed the drone reads hot over ground that is not burning, and corrected it." |
| 0:55 | **Uncertainty** layer | "This is where we are least sure. Dashed boxes are where one more drone pass would help most." |
| 1:15 | Type `Ranger confirms flames at C2210, 90%`, parse, confirm | "A person approves every radio report. Our estimate here was 30%. One confirmed report lifts it to about 70%." |
| 1:45 | Switch to CAL01, step 54 | "On the scenario with known truth you can compare our estimate with what really burned." |
| 2:05 | Review tab, Blackout table | "Each row adds one idea. The biggest gain came from learning the spread law from the organisers' own transition data." |
| 2:30 | Review tab, benchmark, **120° wind shift** | "Same fires, same crews. Compare our dispatch with sending each crew to the nearest flames." |
| 2:50 | Data tab | "Drift monitoring flags one thing on the blind feeds: wind direction. That is the event in this mission." |

## Questions to expect

- **How do you know the blind forecasts are right?** We cannot; there are no labels. We froze them before
  scoring anything and report CAL01 steps 54 and 66 instead.
- **Did you tune on the evaluation steps?** The kernel was fitted on `historical_transitions.csv` and the
  filter on steps 18, 30 and 42. Steps 54 and 66 were looked at during development, so we call them
  development data.
- **Why not a deep network for spread?** One labelled scenario is too little to train one. On the
  transition data, plain logistic regression matched or beat boosted trees and our neural network.
- **When does your dispatch lose?** In our older synthetic world, with fewer crews, it often lost to the nearest-crew rule.
  We also ran it with crews seeing only our
  estimate; the Review tab shows both numbers side by side.
