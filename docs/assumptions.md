# Assumptions

Choices we made where the brief or the data left room.

1. **Row numbers increase to the north.** `terrain.csv` gives `y_m = row * 100`, and the CAL01 fire moves with the wind
   only when the map is read this way.
2. **Wind direction** is where the wind comes from, in degrees clockwise from north.
3. **Each cell** is 100 m x 100 m, which is 1 hectare.
4. **Rock does not burn.** The CAL01 truth marks exactly the rock cells as not burnable.
5. **A cell burns for six steps** (one hour). Fitted on CAL01.
6. **Late packets are used at the step they were measured**, but only once they have arrived.
7. **Sentinels, missing and impossible readings** are flagged and left out of the estimate. They still count in the data report.
8. **Crews**: speed and capacity come from `resources.csv`. After each treated cell a crew pauses for half its cooldown, and
   for the full cooldown when its capacity is used up.
9. **Area lost** counts every cell that ever burned, including cells crews put out.
10. **Field reports** are assumed wrong 5% of the time.
