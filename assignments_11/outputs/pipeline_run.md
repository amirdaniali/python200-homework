# Pipeline Run Reflection

The pipeline ran cleanly on the first try, with no errors to fix, and a second run printed the same output. The run log showed the flow and all four tasks in the Completed state, with no retry lines.

[]

The prefect UI shows every run that has been saved. For my most recent run with code-name: nifty-lobster, it displays how long each task took. Loading_raw, transforming, and extracting each take about 13 to 15 seconds for 367 rows of data. You can review of an screenshot for while a task is running or when it ends below. The last task for loading the enriched is instantaneous for me because there is no new enrichment record to load on subsequent loads.

![prefect task running](./prefect-crafty-snake-running.png)
![prefect screenshot task end](./prefect-nifty-lobster-run.png)


The summaries in weather_enriched come from Week 10, because this run skipped every date that was already enriched, and the one for 2023-01-01 is good because it gives the real high, low, and wind and agrees with the "good" label. The one for 2023-01-04 is off because it says "high chance of rain" for a value that is an amount of rain (33.4 mm), not a chance.

If this pipeline ran every day, I would change the dates first, because the code has a fixed range of 2023-01-01 to 2023-12-31. I would compute the start and end date from today's date so each run fetches the previous day, and I would check that the API has data for yesterday, because the historical archive may not have the newest days yet.
