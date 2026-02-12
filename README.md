Code to obtain POI-based contact networks and meaningful statistical properties based on visit mobility data.
The script [Worksheet_pipeline.py](https://github.com/SbarbatiR/POI-based_contact_networks/blob/main/Worksheet_pipeline.py) is made to run on real data on a snowflake worksheet while [Worksheet_pipeline_Philadelphia.py](https://github.com/SbarbatiR/POI-based_contact_networks/blob/main/Worksheet_pipeline_Philadelphia.py) can run NOMAD's platform for the Synthetic Philadelphia dataset.

# Pipeline
## 1. Data "collection"
&rarr; We assume that from raw data one table per city with user visits to POI was extracted and saved to the dedicated space already. We collected visits for 3 months in 2019. Stops belonging to a specific city were identified through zipcodes.

## 2. Data "manipulation"
&rarr; Select specific time window (ex. two weeks) and a $\Delta t$. <br>
&rarr; For each city in 1.: <br>
* Create contact network W.
* Generate distributions from W, specifically $P(k), P(k,k'), P(s), P(s,s'), P(k,s)$.
* Save distributions in tables.

### 2.1 Create contact network W
&rarr; Import city table in 1. <br>
&rarr; Aggregate visits by user (group by), producing ordered sequences of visited POIs, visit times, and dwell durations. <br>
&rarr; Create a NxM matrix where entries are place ids of the POIs. N is # of users, M is time_window / $\Delta t$. <br>
&rarr; Compute W considering overlapping visits in the time series, weighting by the POI area <br>

### 2.2 Generate distributions from W
&rarr; For each time discretization and for each of the distribuitions create a table with the frequencies of each element (eg. degree, each row will be the frequency of the degree k). Each column will have the freq. relative to a city.<br>
&rarr; The code is run for each city, so the tables are updated dynamically adding a new column each time. This prevents having a table with two/three columns for each city.

# Roadblocks
Since we needed to run everything in background, we developed everything in one big script, to be run on the snowflake worksheets. This probably is not the optimal idea, since it performs a lot of heavy computations sequentially, overloading the RAM. We would like a solution where we don't run single cells of a notebook but also avoid this problem. One first step could be to store temporarily the contact networks matrices W, effectively splitting the code in two parts, 2.1 and 2.2.<br>
Point 2.2 was the messiest part, since the limitation in the resources did not allow to compute everything in one run, so we had to dynamically update each table from the point where the previous run stopped.