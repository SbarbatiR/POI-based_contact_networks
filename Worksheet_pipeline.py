"""
POI-based Contact Networks Pipeline

This module processes Point of Interest (POI) visit data to construct weighted contact networks
between users based on their co-location patterns. It computes various network statistics and
distributions including degree distributions, strength distributions, and their joint distributions.

The pipeline is designed to work with Snowflake databases and uses Snowpark for data processing.
"""

# The Snowpark package is required for Python Worksheets.
# You can add more packages by selecting them using the Packages control and then importing them.
import json
import numpy as np
import pandas as pd
import scipy.sparse as sp
from snowflake.snowpark import Session
from datetime import datetime, timezone
from snowflake.snowpark.types import StringType


def run_query(query=False, out_pd=False):
    """
    Execute a SQL query on the Snowflake session.
    
    Args:
        query (str): SQL query string to execute
        out_pd (bool): If True, return results as pandas DataFrame; 
                      if False, display results directly
    
    Returns:
        pandas.DataFrame or None: Query results as DataFrame if out_pd=True,
                                 otherwise None (results are displayed)
    """
    result = session.sql(query)
    if out_pd:
        return result.to_pandas()
    else:
        return result.show()


def get_POI_areas(input_table, poi_table, datetime_list):
    """
    Retrieve POI (Point of Interest) information and calculate their geographic areas.
    
    This function joins visit data with POI metadata to extract area information for all
    POIs visited during the specified time periods. For point geometries, it calculates
    the area using the radius; for polygon geometries, it uses the actual area.
    
    Args:
        input_table (str): Name of the table containing visit records with PLACE_ID and EVENT_DATE
        poi_table (str): Name of the table containing POI metadata (location, geometry, radius)
        datetime_list (list): List of tuples containing (start_datetime, end_datetime) pairs
                             defining time windows for analysis
    
    Returns:
        pandas.DataFrame: DataFrame with columns:
            - PLACE_ID: Unique identifier for each POI
            - PLACE_NAME: Name of the POI
            - LAT, LNG: Latitude and longitude coordinates
            - GEOMETRY_WKT: Well-Known Text representation of the geometry
            - RADIUS_METERS: Radius for point geometries
            - AREA_SQ_METERS: Calculated area in square meters
    """
    # 1) Convert datetime objects to integer format YYYYMMDD for SQL WHERE clause
    int_intervals = [
        (
            sd.year * 10000 + sd.month * 100 + sd.day,
            ed.year * 10000 + ed.month * 100 + ed.day,
        )
        for sd, ed in datetime_list
    ]

    # 2) Build a WHERE predicate with OR conditions for each time interval
    #    Format: (t.EVENT_DATE BETWEEN 20190501 AND 20190503) OR (...)
    where_pred = " OR\n       ".join(
        f"(t.EVENT_DATE BETWEEN {start} AND {end})" for start, end in int_intervals
    )

    # 3) Execute single query: join input_table to poi_table, filter by dates, compute area
    #    For point geometries (dimension=0): use circular area = π * r²
    #    For polygon geometries: use ST_AREA function
    query = f"""
    SELECT DISTINCT
        p.PLACE_ID,
        p.PLACE_NAME,
        p.LAT,
        p.LNG,
        p.GEOMETRY_WKT,
        p.RADIUS_METERS,
        CASE
        WHEN ST_DIMENSION( TO_GEOGRAPHY(p.GEOMETRY_WKT) ) = 0 THEN
            PI() * POWER(p.RADIUS_METERS, 2)
        ELSE
            ST_AREA( TO_GEOGRAPHY(p.GEOMETRY_WKT) )
        END AS AREA_SQ_METERS
    FROM {input_table} AS t
    JOIN {poi_table}   AS p
        ON t.PLACE_ID = p.PLACE_ID
    WHERE
        {where_pred}
    ;
    """

    # Execute query and return results as pandas DataFrame
    return run_query(query, out_pd=True)


def get_weighted_contact_matrix_sparse(TS, area_df):
    """
    Compute a weighted contact matrix from time series data and POI areas.
    
    This function constructs a sparse weighted adjacency matrix where each edge weight W[i,j]
    represents the cumulative co-location between users i and j, weighted by the inverse area
    of the locations where they co-occur. This accounts for the fact that co-location in smaller
    spaces (e.g., a coffee shop) is more significant than in larger spaces (e.g., a park).
    
    Args:
        TS (np.ndarray): Time series matrix of shape (N, M) containing place_ids
                        N = number of users, M = number of time steps
                        TS[i,t] = place_id where user i was at time t (0 if nowhere)
        area_df (pd.DataFrame): DataFrame with columns:
            - PLACE_ID: Unique identifier for each POI
            - AREA_SQ_METERS: Area of the POI in square meters
    
    Returns:
        scipy.sparse.csr_matrix: Sparse weighted contact matrix W of shape (N, N)
            W[i,j] = sum over all time steps t where users i and j were at the same place
                     of (1 / area_of_that_place)
            Diagonal elements are set to zero (no self-contacts)
    
    Algorithm:
        1. Create a mapping from place_id to 1/area (weight)
        2. Flatten the time series into visit records
        3. Group visits by place_id
        4. For each place, compute co-occurrence matrix and weight by 1/area
        5. Sum all weighted co-occurrence matrices
    """

    N, M = TS.shape

    # Ensure place_id dtypes match between time series and area dataframe
    area_df["PLACE_ID"] = area_df["PLACE_ID"].astype(TS.dtype)

    # 1) Build mapping: place_id → weight (1/area)
    #    Smaller areas get higher weights (more significant co-location)
    inv_area = {
        pid: 1.0 / area
        for pid, area in zip(area_df["PLACE_ID"], area_df["AREA_SQ_METERS"])
    }

    # 2) Flatten the N×M time series into three parallel 1-D arrays:
    #    - flat_pids[k]: place_id of the k-th visit
    #    - rows[k]:      user index i of that visit
    #    - cols[k]:      time index t of that visit
    #    This allows vectorized processing of all visits
    flat_pids = TS.ravel()
    rows = np.repeat(np.arange(N), M)
    cols = np.tile(np.arange(M), N)

    # 3) Keep only visits for which we have area information (weight available)
    #    This filters out any place_ids not in our POI database
    mask = np.isin(flat_pids, list(inv_area))
    rows = rows[mask]
    cols = cols[mask]
    flat_pids = flat_pids[mask]

    # 4) Sort by place_id to group identical place_ids together for efficient processing
    #    All visits to the same place will be contiguous in the sorted arrays
    order = np.argsort(flat_pids)
    rows = rows[order]
    cols = cols[order]
    flat_pids = flat_pids[order]

    # 5) Identify boundaries of each place_id block in the sorted array
    #    unique_pids: distinct place_ids
    #    start_idx: starting index of each place_id block
    #    counts: number of visits to each place_id
    unique_pids, start_idx, counts = np.unique(
        flat_pids, return_index=True, return_counts=True
    )

    # 6) Build weighted contact matrix by accumulating co-occurrence for each place
    #    Initialize empty sparse matrix
    W = sp.csr_matrix((N, N), dtype=float)

    for pid, start, cnt in zip(unique_pids, start_idx, counts):
        w = inv_area[pid]  # Weight = 1/area for this place

        # Extract visits to this specific place
        sub_rows = rows[start : start + cnt]
        sub_cols = cols[start : start + cnt]

        # Build N×M indicator matrix Bp: Bp[i,t]=1 if user i was at place pid at time t
        Bp = sp.coo_matrix(
            (np.ones(cnt), (sub_rows, sub_cols)),
            shape=(N, M),
        ).tocsr()

        # Bp @ Bp.T gives co-occurrence counts at this place (i,j entry = # times i,j both at pid)
        # Scale by weight w = 1/area
        W += w * (Bp @ Bp.T)
    
    # Remove diagonal elements (self-contacts) and cleanup zeros
    W = W - sp.diags(W.diagonal())  # Zero out self-contacts
    W.eliminate_zeros()
    return W.tocsr()


def make_TS(df, tspan_list, h):
    """
    Create time series matrices from user visit data.
    
    This function discretizes continuous visit records into fixed time intervals,
    creating a time series for each user where each time slot contains the place_id
    they were visiting (or 0 if they weren't visiting any tracked location).
    
    Args:
        df (pd.DataFrame): DataFrame with columns:
            - USER_ID: Unique identifier for each user
            - PLACES_TS: List of place_ids visited (ordered by time)
            - TIME_TS: List of visit timestamps (datetime strings with timezone)
            - DWELL_TS: List of dwell times in minutes for each visit
        tspan_list (list): List of tuples [(start_time, end_time), ...] defining
                          analysis time windows (datetime objects)
        h (float): Time interval for discretization in minutes
                  (e.g., h=10 means 10-minute bins)
    
    Returns:
        tuple: (nodes, TS) where:
            - nodes: np.ndarray of user_ids (shape: N,)
            - TS: np.ndarray of time series (shape: N, M) where M = total time bins
                 TS[i,t] = place_id where user i was at time bin t (0 if nowhere)
    
    Note:
        The function handles multiple non-contiguous time windows by concatenating
        their corresponding time series segments.
    """
    nodes, TS = [], []

    for _, row in df.iterrows():
        nodes.append(row["USER_ID"])
        _TS = np.array([])  # Initialize empty time series for this user

        # Process each time window separately and concatenate

        for start, end in tspan_list:
            # Calculate number of time bins for this window
            N = int(((end - start).total_seconds() / 60) / h)
            _TS_iter = np.zeros(N, dtype=int)  # Initialize time series for this window

            # Fill in place_ids for each visit that falls within this time window
            for i, t in enumerate(row["TIME_TS"]):  # t is datetime string with timezone
                # Parse timestamp and remove timezone for comparison
                t0 = datetime.strptime(t, "%Y-%m-%d %H:%M:%S.%f %z").replace(
                    tzinfo=None
                )
                
                # Check if visit falls within current time window
                if (t0 >= start) and (t0 <= end):
                    # Calculate which time bins this visit occupies
                    minutes_since_start = (t0 - start).total_seconds() / 60
                    idx1 = int(np.floor(minutes_since_start / h))  # Start bin
                    idx2 = int(np.ceil((minutes_since_start + row["DWELL_TS"][i]) / h))  # End bin
                    idx2 = min(idx2, N)  # Don't exceed time window

                    # Mark all bins during this visit with the place_id
                    _TS_iter[idx1:idx2] = row["PLACE_TS"][i]
                elif t0 > end:
                    continue  # Visit is after this time window

            # Concatenate this window's time series to the overall time series
            _TS = np.append(_TS, _TS_iter)

        TS.append(_TS)

    return np.array(nodes), np.array(TS)


def update_mem_and_count(W, degrees):
    """
    Compute pairwise degree distribution from network edges.
    
    For each edge (i,j) in the network, this function records the degree pair (deg(i), deg(j))
    and counts how many edges exist for each unique degree pair. This is used to analyze
    degree assortativity and mixing patterns in the network.
    
    Args:
        W (scipy.sparse matrix): Weighted adjacency matrix (N×N)
        degrees (np.ndarray): Array of node degrees (length N)
    
    Returns:
        tuple: (new_col, md_keys) where:
            - new_col: np.ndarray of counts for each unique degree pair
            - md_keys: dict_keys object containing unique (deg_i, deg_j) tuples
    
    Algorithm:
        1. Extract all edges from sparse matrix
        2. For each edge, get degrees of both endpoints
        3. Find unique degree pairs and count occurrences
        4. Return counts and degree pair keys
    """
    # Convert to COO format for easy edge iteration
    W_coo = W.tocoo()
    
    # 2) Build arrays of endpoint degrees for each edge: deg(i) and deg(j)
    di = degrees[W_coo.row]
    dj = degrees[W_coo.col]

    # 3) Stack into (nnz, 2) array and find unique degree pairs with inverse mapping
    #    pairs: unique degree pairs, inv: maps each edge back to its pair index
    pairs, inv = np.unique(np.stack((di, dj), axis=1), axis=0, return_inverse=True)

    # 4) Build dictionary mapping each unique degree pair to an index
    #    and record the mapping from pair index to dict index
    md = {}
    mem_id = np.empty(len(pairs), dtype=int)  # Maps pair index to dict ID

    for idx, (d1, d2) in enumerate(pairs):
        key = (d1, d2)
        if key not in md:
            md[key] = len(md)
        mem_id[idx] = md[key]

    # 5) Count occurrences of each unique pair across all edges
    counts = np.bincount(inv, minlength=len(pairs))

    # 6) Build the count array aligned with dictionary indices
    new_size = len(md)
    new_col = np.zeros(new_size, dtype=int)
    new_col[mem_id] = counts

    return new_col, md.keys()


def compute_network_poi(
    input_table,
    poi_table,
    datetime_window,
    min_dwell_time: float = 0.0,
    delta_t: float = 10.0,
):
    """
    Compute POI-based contact network from user visit data.
    
    This is the main function that constructs a weighted contact network between users
    based on their co-location at Points of Interest. The network captures both the
    frequency and spatial proximity of user encounters.
    
    The pipeline:
    1. Query visit data from Snowflake database for specified time windows
    2. Process visits into time series for each user
    3. Calculate POI areas for weighting
    4. Compute weighted contact matrix where weights reflect co-location
       frequency and spatial proximity (smaller areas = higher weight)
    
    Args:
        input_table (str): Snowflake table name containing user visit records
                          Must have columns: CUEBIQ_ID, PLACE_ID, PARSED_DATETIME, 
                          DWELL_TIME_MINUTES, EVENT_DATE
        poi_table (str): Snowflake table name containing POI metadata
                        Must have columns: PLACE_ID, LAT, LNG, GEOMETRY_WKT, RADIUS_METERS
        datetime_window (list): List of (start_datetime, end_datetime) tuples defining
                               time periods for analysis
        min_dwell_time (float, optional): Minimum dwell time in minutes to consider a visit.
                                         Filters out brief/accidental co-locations. Default: 0.0
        delta_t (float, optional): Time discretization interval in minutes. 
                                   Smaller values = finer temporal resolution but higher memory.
                                   Default: 10.0 minutes
    
    Returns:
        scipy.sparse.csr_matrix: Weighted contact matrix W (N×N) where N = number of users
            W[i,j] = sum over time and locations of (co-location indicator / area)
            Higher values indicate stronger/more frequent contact between users i and j
    
    Note:
        Large networks and fine time discretization can be memory-intensive.
        The function cleans up intermediate DataFrames to manage memory.
    """
    # Build SQL WHERE clause for date filtering across multiple time windows    clauses = []
    for start, end in datetime_window:
        # Format datetime objects to YYYYMMDD format for SQL query
        clauses.append(
            f"(EVENT_DATE BETWEEN '{start.strftime('%Y%m%d')}' AND '{end.strftime('%Y%m%d')}')"
        )
    date_stmt = " OR ".join(clauses)
    if len(datetime_window) == 1:
        date_stmt = date_stmt[1:-1]  # Remove outer parentheses for single window

    # Construct SQL query to aggregate visit data by user
    query = f"""
    WITH parsed_data AS (
    SELECT
        CUEBIQ_ID AS USER_ID,
        PLACE_ID,
        TO_TIMESTAMP_TZ(PARSED_DATETIME) AS VISIT_TIME, 
        DWELL_TIME_MINUTES
    FROM {input_table}
    WHERE
        ({date_stmt})
        AND DWELL_TIME_MINUTES >= {min_dwell_time}
    )

    SELECT
        USER_ID,
        ARRAY_AGG(PLACE_ID) WITHIN GROUP (ORDER BY VISIT_TIME) AS PLACE_TS,
        ARRAY_AGG(VISIT_TIME) WITHIN GROUP (ORDER BY VISIT_TIME) AS TIME_TS,
        ARRAY_AGG(DWELL_TIME_MINUTES) WITHIN GROUP (ORDER BY VISIT_TIME) AS DWELL_TS
    FROM parsed_data
    GROUP BY USER_ID
    """

    # Execute query and retrieve data as pandas DataFrame
    df = run_query(query=query, out_pd=True)

    # Parse JSON arrays from Snowflake into Python lists

    df["TIME_TS"] = df["TIME_TS"].apply(json.loads)
    df["PLACE_TS"] = df["PLACE_TS"].apply(json.loads)
    df["DWELL_TS"] = df["DWELL_TS"].apply(json.loads)

    # Convert visit data into discretized time series
    users, users_time_series = make_TS(df, datetime_window, delta_t)

    del df  # Free memory

    # Retrieve POI area information for all visited locations
    area_df = get_POI_areas(input_table, poi_table, datetime_window)
    
    # Compute weighted contact matrix
    W = get_weighted_contact_matrix_sparse(users_time_series, area_df)

    # Free memory
    del users
    del users_time_series

    return W


def update_distr_table(df_temp, merg_stm, new_city):
    """
    Update distribution table in Snowflake with data for a new city.
    
    This function handles the incremental update of distribution tables by:
    1. Writing temporary data to Snowflake
    2. Adding a new column for the city if needed
    3. Merging temporary data into main table (update existing, insert new)
    4. Cleaning up temporary table
    
    Args:
        df_temp (pd.DataFrame): Temporary dataframe with distribution data for new city
        merg_stm (str): SQL MERGE statement to combine temp data with main table
        new_city (str): Name of the city being added (used for column naming)
    
    Note:
        This function uses hardcoded schema names (DEDICATED_SCHEMA, CONTACTS_POI_EXPORT_2)
        that should be configured based on your Snowflake setup.
    """
    # Write temporary data to Snowflake
    session.write_pandas(
        df=df_temp,
        table_name="TEMP",
        database="**DEDICATED_SCHEMA**",
        schema="CONTACTS_POI_EXPORT_2",
        auto_create_table=True,
    )

    # Add new city column to main distribution table
    add_clm_stm = f"""
        ALTER TABLE {output_schema}.{table_name}
        ADD COLUMN {new_city} BIGINT
        NOT NULL
        DEFAULT 0;
    """
    run_query(add_clm_stm)

    # Merge temporary data into main table
    run_query(merg_stm)

    # Clean up: drop temporary table
    drop_stm = f"""DROP TABLE IF EXISTS dedicated.CONTACTS_POI_EXPORT_2.TEMP;"""
    run_query(drop_stm)


def update_triplet_counts(W, degrees):
    """
    Compute triplet degree distribution for network motif analysis.
    
    For each pair of edges (i→j) and (k→j) sharing endpoint j, this function records
    the degree triplet (deg(i), deg(j), deg(k)) and counts occurrences. This is useful
    for analyzing triangular motifs and higher-order network structure.
    
    Args:
        W (scipy.sparse matrix): Weighted adjacency matrix (N×N)
        degrees (np.ndarray): Array of node degrees (length N)
    
    Returns:
        tuple: (aligned_counts, md_keys) where:
            - aligned_counts: np.ndarray of counts for each unique degree triplet
            - md_keys: dict_keys object containing unique (deg_i, deg_j, deg_k) tuples
    
    Algorithm:
        For efficiency, this processes the network column by column:
        1. For each node j, find all nodes i with edges to j
        2. Form all pairs (i,k) and record (deg(i), deg(j), deg(k))
        3. Count unique triplets across all columns
    
    Note:
        This can be memory-intensive for large networks as it creates i×k cartesian products.
    """
    # Initialize dictionary to map triplets to indices
    md = {}

    # Convert to CSC format for efficient column slicing
    W_csc = W.tocsc()
    n_cols = W_csc.shape[1]

    # Temporary mapping from memory ID to count
    count_map = {}

    # Process each column (node j) separately
    for j in range(n_cols):
        start, end = W_csc.indptr[j], W_csc.indptr[j + 1]
        rows_j = W_csc.indices[start:end]  # All nodes i with edge to j
        if rows_j.size == 0:
            continue  # No edges to this node

        # Get degree arrays for nodes connecting to j
        di = degrees[rows_j]  # Degrees of all i with i→j
        dk = di  # Same set used for k (all nodes connecting to j)
        dj = degrees[j]  # Degree of central node j

        # Create full i×k grid using NumPy broadcasting
        # This generates all triplet combinations for this column
        di = degrees[rows_j]  # Degrees of all i with i→j
        dk = di  # Same set used for k (all nodes connecting to j)
        dj = degrees[j]  # Degree of central node j

        # Create full i×k grid using NumPy broadcasting
        # This generates all triplet combinations for this column
        di_all = np.repeat(di, dk.size)  # Repeat each deg(i) for all k
        dk_all = np.tile(dk, di.size)    # Tile deg(k) for all i
        dj_all = np.full(di_all.shape, dj)  # deg(j) constant for all pairs

        # Stack into (n_triples, 3) array of triplets
        triples = np.stack((di_all, dj_all, dk_all), axis=1)

        # Find unique triplets for this column and count occurrences
        uniq_triples, inv = np.unique(triples, axis=0, return_inverse=True)
        counts = np.bincount(inv)

        # Register new triplets in dictionary and collect their IDs
        ids = []
        for tup in map(tuple, uniq_triples):
            if tup not in md:
                md[tup] = len(md)
            ids.append(md[tup])

        # Accumulate counts into global count map
        for mid, cnt in zip(ids, counts):
            count_map[mid] = count_map.get(mid, 0) + int(cnt)

    # Build final aligned counts array matching dictionary indices
    k = len(md)
    aligned_counts = np.zeros(k, dtype=int)
    for mid, cnt in count_map.items():
        aligned_counts[mid] = cnt

    return aligned_counts, md.keys()


def generate_distributions(W, table_names, cities, ds=5e-4):
    """
    Compute and store network statistics distributions in Snowflake database.
    
    This function calculates various network distribution statistics from the weighted
    contact matrix and stores them in Snowflake tables. It computes both single-node
    and pairwise (edge) distributions for degree and strength metrics.
    
    Distributions computed:
    1. Degree distribution (k_single): P(k) - distribution of node degrees
    2. Pairwise degree distribution (k_double): P(k1, k2) - joint distribution of edge endpoint degrees
    3. Strength distribution (s_single): P(s) - distribution of node strengths (weighted degree)
    4. Pairwise strength distribution (s_double): P(s1, s2) - joint distribution of edge endpoint strengths
    5. Joint degree-strength distribution (joint_ks): P(k, s) - joint distribution per node
    
    Args:
        W (scipy.sparse matrix): Weighted contact matrix (N×N)
        table_names (list): List of 5 Snowflake table names for storing distributions:
                           [k_single, k_double, s_single, s_double, joint_ks]
        cities (list): List of city names processed so far (used for column naming)
        ds (float, optional): Bin width for strength discretization. Default: 5e-4
    
    Note:
        - Degree is computed from the binary (unweighted) network
        - Strength is the sum of edge weights for each node
        - The function updates existing tables incrementally, adding new city columns
        - Commented code for triplet distributions (k_triple, s_triple) is included but disabled
    """
    output_schema = "**DEDICATED_SCHEMA**.CONTACTS_POI_EXPORT_2"
    
    # Convert weighted network to binary (unweighted) for degree calculations
    W_bin = W.sign()

    # Calculate network metrics
    degrees = W_bin.sum(axis=1, dtype=int).A1  # Node degrees (binary)
    strengths = W.sum(axis=1, dtype=float).A1  # Node strengths (weighted)
    binned_s = np.round(np.ceil(strengths / ds) * ds, 4)  # Discretize strengths into bins

    # Prepare SQL placeholder for cities already processed
    if len(cities) > 1:
        zero_placeholders = ", ".join(["0"] * len(cities[:-1])) + ","
    else:
        zero_placeholders = ""

    ### 1. Degree Distribution (K_SINGLE) ###
    table_name = table_names[0]
    new_col = np.zeros(0)

    mem_dict_temp = {}

    # Count occurrences of each degree value
    for i in range(len(degrees)):
        if degrees[i] not in mem_dict_temp.keys():
            mem_dict_temp[degrees[i]] = len(mem_dict_temp)
            new_col = np.append(new_col, 0)
        new_col[mem_dict_temp[degrees[i]]] += 1

    # Prepare column names for SQL statement

    if len(cities) == 1:
        col_names = f"k, {cities[-1]}"
    else:
        col_names = "k," + ",".join([f"{city}" for city in cities])

    # Create temporary DataFrame with degree distribution data
    df_temp = pd.DataFrame(
        {"K": np.array(mem_dict_temp.keys()), cities[-1].upper(): new_col}
    )

    # Build MERGE statement to update/insert data

    merg_stm = f"""
        MERGE INTO {output_schema}.{table_name}  T
        USING {output_schema}.TEMP   S
            ON T.k = S.k
        WHEN MATCHED THEN
            UPDATE SET {cities[-1]} = S.{cities[-1]}
        WHEN NOT MATCHED THEN
            INSERT ({col_names})
            VALUES (S.k,{zero_placeholders} S.{cities[-1]});
    """

    update_distr_table(df_temp, merg_stm, cities[-1])

    ### 2. Pairwise Degree Distribution (K_DOUBLE) ###
    table_name = table_names[1]
    new_col, md_keys = update_mem_and_count(W_bin, degrees)

    # Prepare column names
    if len(cities) == 1:
        col_names = f"k1,k2,{cities[-1]}"
    else:
        col_names = "k1,k2," + ",".join([f"{city}" for city in cities])

    # Create temporary DataFrame with pairwise degree data
    df_temp = pd.DataFrame(
        {
            "K1": np.array([key[0] for key in md_keys]),
            "K2": np.array([key[1] for key in md_keys]),
            cities[-1].upper(): new_col,
        }
    )

    # Build MERGE statement for k1, k2 matching
    merg_stm = f"""
        MERGE INTO {output_schema}.{table_name}  T
        USING {output_schema}.TEMP   S
            ON T.k1 = S.k1
            AND T.k2 = S.k2
        WHEN MATCHED THEN
            UPDATE SET {cities[-1]} = S.{cities[-1]}
        WHEN NOT MATCHED THEN
            INSERT ({col_names})
            VALUES (S.k1, S.k2,{zero_placeholders} S.{cities[-1]});
    """

    update_distr_table(df_temp, merg_stm, cities[-1])

    ### Triplet Degree Distribution (K_TRIPLE) - COMMENTED OUT ###
    # This section computes the distribution of degree triplets (k1, k2, k3)
    # for analyzing triangular motifs. Currently disabled for performance reasons.
    # table_name = table_names[2]
    # new_col, md_keys = update_triplet_counts(W_bin, degrees)

    # if len(cities) == 1:
    #     col_names = f"k1,k2,k3,{cities[-1]}"
    # else:
    #     col_names = "k1,k2,k3," + ",".join([f"{city}" for city in cities])

    # #Create temporary df
    # df_temp = pd.DataFrame({
    #     'K1' : np.array([key[0] for key in md_keys]),
    #     'K2' : np.array([key[1] for key in md_keys]),
    #     'K3' : np.array([key[2] for key in md_keys]),
    #     cities[-1].upper() : new_col
    # })
    # #Merge temp table in main table
    # merg_stm = f"""
    #     MERGE INTO {output_schema}.{table_name}  T
    #     USING {output_schema}.TEMP   S
    #       ON T.k1 = S.k1
    #       AND T.k2 = S.k2
    #       AND T.k3 = S.k3
    #     WHEN MATCHED THEN
    #       UPDATE SET {cities[-1]} = S.{cities[-1]}
    # WHEN NOT MATCHED THEN
    #   INSERT ({col_names})
    #   VALUES (S.k1, S.k2, S.k3,{zero_placeholders} S.{cities[-1]});
    # """
    # update_distr_table(df_temp, merg_stm, cities[-1])

    ### 3. Strength Distribution (S_SINGLE) ###
    table_name = table_names[2]
    new_col = np.zeros(0)
    mem_dict_temp = {}

    # Count occurrences of each binned strength value
    for i in range(len(binned_s)):
        if binned_s[i] not in mem_dict_temp.keys():
            mem_dict_temp[binned_s[i]] = len(mem_dict_temp)
            new_col = np.append(new_col, 0)
        new_col[mem_dict_temp[binned_s[i]]] += 1

    if len(cities) == 1:
        col_names = f"s,{cities[-1]}"
    else:
        col_names = "s," + ",".join([f"{city}" for city in cities])

    # Create temporary DataFrame with strength distribution
    df_temp = pd.DataFrame(
        {"S": np.array(mem_dict_temp.keys()), cities[-1].upper(): new_col}
    )

    # Build MERGE statement
    merg_stm = f"""
        MERGE INTO {output_schema}.{table_name}  T
        USING {output_schema}.TEMP   S
            ON T.s = S.s
        WHEN MATCHED THEN
            UPDATE SET {cities[-1]} = S.{cities[-1]}
        WHEN NOT MATCHED THEN
            INSERT ({col_names})
            VALUES (S.s,{zero_placeholders} S.{cities[-1]});
    """

    update_distr_table(df_temp, merg_stm, cities[-1])

    ### 4. Pairwise Strength Distribution (S_DOUBLE) ###
    table_name = table_names[3]
    new_col, md_keys = update_mem_and_count(W, binned_s)

    if len(cities) == 1:
        col_names = f"s1,s2,{cities[-1]}"
    else:
        col_names = "s1,s2," + ",".join([f"{city}" for city in cities])

    # Create temporary DataFrame with pairwise strength data
    df_temp = pd.DataFrame(
        {
            "S1": np.array([key[0] for key in md_keys]),
            "S2": np.array([key[1] for key in md_keys]),
            cities[-1].upper(): new_col,
        }
    )

    # Build MERGE statement
    merg_stm = f"""
        MERGE INTO {output_schema}.{table_name}  T
        USING {output_schema}.TEMP   S
            ON T.s1 = S.s1
            AND T.s2 = S.s2
        WHEN MATCHED THEN
            UPDATE SET {cities[-1]} = S.{cities[-1]}
        WHEN NOT MATCHED THEN
            INSERT ({col_names})
            VALUES (S.s1, S.s2,{zero_placeholders} S.{cities[-1]});
    """

    update_distr_table(df_temp, merg_stm, cities[-1])

    ### Triplet Strength Distribution (S_TRIPLE) - COMMENTED OUT ###
    # Similar to K_TRIPLE but for strength values
    # table_name = table_names[5]
    # new_col, md_keys = update_triplet_counts(W, binned_s)

    # if len(cities) == 1:
    #     col_names = f"s1,s2,s3,{cities[-1]}"
    # else:
    #     col_names = "s1,s2,s3," + ",".join([f"{city}" for city in cities])

    # #Create temporary df
    # df_temp = pd.DataFrame({
    #     'S1' : np.array([key[0] for key in md_keys]),
    #     'S2' : np.array([key[1] for key in md_keys]),
    #     'S3' : np.array([key[2] for key in md_keys]),
    #     cities[-1].upper() : new_col
    # })
    # #Merge temp table in main table
    # merg_stm = f"""
    #     MERGE INTO {output_schema}.{table_name}  T
    #     USING {output_schema}.TEMP   S
    #       ON T.s1 = S.s1
    #       AND T.s2 = S.s2
    #       AND T.s3 = S.s3
    #     WHEN MATCHED THEN
    #       UPDATE SET {cities[-1]} = S.{cities[-1]}
    #     WHEN NOT MATCHED THEN
    #       INSERT ({col_names})
    #       VALUES (S.s1, S.s2, S.s3,{zero_placeholders} S.{cities[-1]});
    # """
    # update_distr_table(df_temp, merg_stm, cities[-1])

    ### 5. Joint Degree-Strength Distribution (JOINT_KS) ###
    table_name = table_names[4]
    new_col = np.zeros(0)

    mem_dict_temp = {}

    # Count occurrences of each (degree, strength) pair
    for d, s in zip(degrees, binned_s):
        tup = (d, s)
        if tup not in mem_dict_temp.keys():
            mem_dict_temp[tup] = len(mem_dict_temp)
            new_col = np.append(new_col, 0)
        new_col[mem_dict_temp[tup]] += 1

    if len(cities) == 1:
        col_names = f"k,s,{cities[-1]}"
    else:
        col_names = "k,s," + ",".join([f"{city}" for city in cities])

    # Create temporary DataFrame with joint degree-strength data
    df_temp = pd.DataFrame(
        {
            "K": np.array([int(key[0]) for key in mem_dict_temp.keys()]),
            "S": np.array([float(key[1]) for key in mem_dict_temp.keys()]),
            cities[-1].upper(): new_col,
        }
    )

    # Build MERGE statement
    merg_stm = f"""
        MERGE INTO {output_schema}.{table_name}  T
        USING {output_schema}.TEMP   S
            ON T.k = S.k
            AND T.s = S.s
        WHEN MATCHED THEN
            UPDATE SET {cities[-1]} = S.{cities[-1]}
        WHEN NOT MATCHED THEN
            INSERT ({col_names})
            VALUES (S.k, S.s,{zero_placeholders} S.{cities[-1]});
    """

    update_distr_table(df_temp, merg_stm, cities[-1])


def run_foreach_city(
    input_table, history_poi_table, metadata, datetime_window, table_names, cities
):
    """
    Process a single city and update distribution tables.
    
    This function orchestrates the network computation and distribution generation
    for one city at a time, then stores results in Snowflake.
    
    Args:
        input_table (str): Snowflake table containing visit data for this city
        history_poi_table (str): Snowflake table with historical POI information
        metadata (dict): Configuration parameters including:
            - 'city': Name of the city being processed
            - 'min_dwell_time': Minimum dwell time filter (minutes)
            - 'delta_t': Time discretization interval (minutes)
        datetime_window (list): List of (start, end) datetime tuples for analysis
        table_names (list): Names of Snowflake tables for storing distributions
        cities (list): List of cities processed so far
    """
    # Compute weighted contact network for this city
    W = compute_network_poi(
        input_table=input_table,
        datetime_window=datetime_window,
        min_dwell_time=metadata["min_dwell_time"],
        delta_t=metadata["delta_t"],
        poi_table=history_poi_table,
    )
    
    # Calculate and store network distributions
    results = generate_distributions(W, table_names, cities)


def pipeline(datetime_window, min_dwell_time, delta_t):
    """
    Main pipeline for processing multiple cities.
    
    This function orchestrates the entire analysis pipeline across multiple cities:
    1. Retrieves list of cities from Snowflake
    2. Processes each city sequentially
    3. Incrementally builds up distribution tables
    
    Args:
        datetime_window (list): List of (start, end) datetime tuples defining analysis periods
        min_dwell_time (float): Minimum dwell time in minutes for filtering visits
        delta_t (float): Time discretization interval in minutes
    
    Note:
        - Cities are processed in reverse order (cities[::-1])
        - Table names are hardcoded and should match existing Snowflake tables
        - Schema and table names use placeholders that need to be configured
    """
    # Configure Snowflake schema and table names
    schema_dedicated = "**DEDICATED_SCHEMA**"
    schema_name = "**SCHEMA_NAME**"
    visit_table = f"{schema_name}.**TABLE_OF_VISITS**"
    poi_table = f"{schema_name}.**TABLE_OF_POI**"
    history_poi_table = f"{schema_name}.**TABLE_OF_POI_HISTORY**"

    # Retrieve list of cities to process
    city_names_query = f"""
        SELECT *
        FROM {schema_dedicated}.city_population
    """

    cities = np.array(run_query(city_names_query, out_pd=True)["City"])
    cities = cities[::-1]  # Reverse order

    ## Define distribution table names
    ## WARNING: Ordering is important for generate_distributions function
    ## Order: [k_single, k_double, s_single, s_double, joint_ks]
    ## If you add triplet distributions, update indices in generate_distributions
    tables = [
        "k_single_wd_04_2019_dt_360",
        "k_double_wd_04_2019_dt_360",
        "s_single_wd_04_2019_dt_360",
        "s_double_wd_04_2019_dt_360",
        "joint_ks_wd_04_2019_dt_360",
    ]

    # Process each city sequentially
    for i in range(len(cities)):
        # Prepare metadata for current city
        metadata = {
            "city": cities[i],
            "delta_t": delta_t,
            "min_dwell_time": min_dwell_time,
        }
        input_table = f"{schema_dedicated}.{cities[i]}"
        cities_done = cities[: i + 1]  # List of cities processed so far
        
        # Process this city
        run_foreach_city(
            input_table,
            history_poi_table,
            metadata,
            datetime_window,
            tables,
            cities_done,
        )


def main(session: Session):
    """
    Entry point for the Snowpark worksheet.
    
    This function sets up the analysis parameters and executes the full pipeline.
    It defines:
    - Multiple discontinuous time windows in April 2019 (weekday periods)
    - Minimum dwell time threshold
    - Time discretization interval
    
    Args:
        session (Session): Snowflake Snowpark session object
    
    Example:
        The default configuration analyzes weekday patterns in April 2019
        using 6-hour time bins (360 minutes), with no minimum dwell time filter.
    """
    # Define analysis time windows (5 weekday periods in April 2019)
    datetime_list = []
    
    # Week 1: April 1-5
    start_date = datetime(2019, 4, 1, 0, 0, tzinfo=None)
    end_date = datetime(2019, 4, 5, 23, 59, tzinfo=None)
    datetime_list.append((start_date, end_date))
    
    # Week 2: April 8-12
    start_date = datetime(2019, 4, 8, 0, 0, tzinfo=None)
    end_date = datetime(2019, 4, 12, 23, 59, tzinfo=None)
    datetime_list.append((start_date, end_date))
    
    # Week 3: April 15-19
    start_date = datetime(2019, 4, 15, 0, 0, tzinfo=None)
    end_date = datetime(2019, 4, 19, 23, 59, tzinfo=None)
    datetime_list.append((start_date, end_date))
    
    # Week 4: April 22-26
    start_date = datetime(2019, 4, 22, 0, 0, tzinfo=None)
    end_date = datetime(2019, 4, 26, 23, 59, tzinfo=None)
    datetime_list.append((start_date, end_date))
    
    # Week 5: April 29-30
    start_date = datetime(2019, 4, 29, 0, 0, tzinfo=None)
    end_date = datetime(2019, 4, 30, 23, 59, tzinfo=None)
    datetime_list.append((start_date, end_date))

    # Analysis parameters
    min_dwell_time = 0.0  # No minimum dwell time filter (include all visits)
    delta_t = 360.0  # 6-hour time bins (360 minutes)

    # Execute pipeline
    results = pipeline(datetime_list, min_dwell_time, delta_t)
