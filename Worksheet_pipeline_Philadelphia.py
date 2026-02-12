"""
POI-based Contact Networks Pipeline - Philadelphia Local Version

This module is adapted from the Snowflake-based pipeline to work with local/S3 data
for Philadelphia synthetic mobility datasets. It processes POI visit data to construct
weighted contact networks between users based on their co-location patterns.

Key differences from the Snowflake version:
- Uses pandas DataFrames instead of Snowflake tables
- Reads data from S3 buckets using NOMAD library
- Outputs CSV files to S3 instead of updating Snowflake tables
- Simplified POI area calculations (defaults to 1.0)
- Single-city processing (Philadelphia focus)

The pipeline computes various network statistics including degree distributions,
strength distributions, and their joint distributions.
"""

from __future__ import annotations
import os
from pathlib import Path

import json
import numpy as np
import pandas as pd
import scipy.sparse as sp
from datetime import datetime, timezone
import nomad.io.base as loader
import nomad.filters as filters
import geopandas as gpd
import contextily as ctx
import nomad.stop_detection.viz as viz


def get_POI_areas(input_table: pd.DataFrame, poi_table=None, datetime_window=None):
    """
    Get POI areas for weighting contact networks (simplified local version).

    This is a simplified version that assigns a default area of 1.0 to all POIs,
    effectively creating an unweighted-by-area contact network. In the full version,
    actual geographic areas would be computed from POI geometries.

    Args:
        input_table (pd.DataFrame): DataFrame containing visit data with 'place_id' column
        poi_table: Not used in this simplified version (kept for API compatibility)
        datetime_window: Not used in this simplified version (kept for API compatibility)

    Returns:
        pd.DataFrame: DataFrame with columns:
            - PLACE_ID: Unique place identifiers from input_table
            - AREA_SQ_METERS: Default area (1.0) for all POIs

    Raises:
        ValueError: If input_table doesn't contain 'location' column

    Note:
        All POIs are assigned equal weight (area = 1.0), which means the contact
        matrix will only reflect co-location frequency, not spatial proximity.
    """

    if "location" not in input_table.columns:
        raise ValueError("input_table must contain a 'location' column.")

    # Extract unique non-empty POI identifiers
    # Replace empty strings with NA and drop them to get valid place IDs
    poi_ids = input_table["place_id"].replace("", pd.NA).dropna().unique()

    # Create area dataframe with default area of 1.0 for all POIs
    area_df = pd.DataFrame({"PLACE_ID": poi_ids, "AREA_SQ_METERS": 1.0})

    return area_df


def get_weighted_contact_matrix_sparse(TS, area_df):
    """
    Compute weighted contact matrix from time series data and POI areas.

    Constructs a sparse weighted adjacency matrix where each edge weight W[i,j]
    represents the cumulative co-location between users i and j, weighted by the
    inverse area of locations where they co-occur. Smaller areas indicate more
    significant contact (e.g., coffee shop vs. park).

    Args:
        TS (np.ndarray): Time series matrix of shape (N, M) containing place_ids
                        N = number of users, M = number of time steps
                        TS[i,t] = place_id where user i was at time t (0 if nowhere)
        area_df (pd.DataFrame): DataFrame with columns:
            - PLACE_ID: Unique identifier for each POI
            - AREA_SQ_METERS: Area of the POI in square meters

    Returns:
        scipy.sparse.csr_matrix: Weighted contact matrix W of shape (N, N)
            W[i,j] = sum over time t of (1/area) where both i,j at same place
            Diagonal elements are zero (no self-contacts)

    Algorithm:
        1. Map place_id to 1/area (weight)
        2. Flatten time series into visit records
        3. Group visits by place_id
        4. For each place, compute co-occurrence matrix weighted by 1/area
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
    #    This enables vectorized processing of all visits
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

    Discretizes continuous visit records into fixed time intervals, creating a time
    series for each user where each time slot contains the place_id they were visiting
    (or 0 if not visiting any tracked location).

    Args:
        df (pd.DataFrame): DataFrame with columns:
            - USER_ID: Unique identifier for each user
            - PLACE_TS: List of place_ids visited (ordered by time)
            - TIME_TS: List of visit timestamps (datetime objects)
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
        Handles multiple non-contiguous time windows by concatenating their
        corresponding time series segments.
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
            for i, t in enumerate(row["TIME_TS"]):
                # t is already a datetime object in this local version
                t0 = t
                if (t0 >= start) and (t0 <= end):
                    minutes_since_start = (t0 - start).total_seconds() / 60
                    idx1 = int(np.floor(minutes_since_start / h))
                    idx2 = int(np.ceil((minutes_since_start + row["DWELL_TS"][i]) / h))
                    idx2 = min(idx2, N)

                    _TS_iter[idx1:idx2] = row["PLACE_TS"][i]
                elif t0 > end:
                    continue

            _TS = np.append(_TS, _TS_iter)
        # _TS[_TS == 0.0] = row['user_id']*1000 + 1

        TS.append(_TS)

    return np.array(nodes), np.array(TS)


def compute_network_poi(
    input_table: pd.DataFrame,
    poi_table,
    datetime_window,
    min_dwell_time: float = 0.0,
    delta_t: float = 10.0,
):
    """
    Compute POI-based contact network from pandas DataFrame (local/S3 version).

    This is the pandas-based version of compute_network_poi, adapted to work with
    local data instead of Snowflake queries. It constructs a weighted contact network
    between users based on their co-location at Points of Interest.

    Pipeline:
    1. Filter visit data by datetime windows and minimum dwell time
    2. Aggregate visits by user into time-ordered sequences
    3. Process into discretized time series for each user
    4. Calculate POI areas for weighting
    5. Compute weighted contact matrix

    Args:
        input_table (pd.DataFrame): Visit data with columns:
            - user_id: Unique user identifier
            - place_id: POI identifier
            - datetime: Visit timestamp
            - duration: Dwell time in minutes
        poi_table: POI metadata (not used in simplified version)
        datetime_window (list): List of (start_datetime, end_datetime) tuples
                               defining analysis periods
        min_dwell_time (float, optional): Minimum dwell time in minutes to consider
                                         a visit. Default: 0.0
        delta_t (float, optional): Time discretization interval in minutes.
                                   Default: 10.0 minutes

    Returns:
        scipy.sparse.csr_matrix: Weighted contact matrix W (N×N) where N = number of users
            W[i,j] = sum over time and locations of (co-location indicator / area)

    Raises:
        ValueError: If required columns are missing from input_table

    Note:
        The matrix is also saved to 'fake_data/W.npz' for debugging/analysis.
    """

    df = input_table.copy()

    # --- Normalize and validate column types ---

    # Ensure datetime column exists and parse timestamps
    if "datetime" not in df.columns:
        raise ValueError("input_table must contain a 'datetime' column.")
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")

    # Ensure duration column exists and convert to numeric
    if "duration" not in df.columns:
        raise ValueError("input_table must contain a 'duration' column (minutes).")
    df["duration"] = pd.to_numeric(df["duration"], errors="coerce")

    # Validate required identifier columns
    if "user_id" not in df.columns:
        raise ValueError("input_table must contain a 'user_id' column.")
    if "place_id" not in df.columns:
        raise ValueError("input_table must contain a 'place_id' column.")

    # --- Apply datetime window filter (OR of multiple time ranges) ---
    # Create mask that's True for any visit falling within any time window
    mask = np.zeros(len(df), dtype=bool)
    for start, end in datetime_window:
        start = pd.to_datetime(start)
        end = pd.to_datetime(end)
        mask |= (df["datetime"] >= start) & (df["datetime"] <= end)
    df = df.loc[mask]

    # --- Apply minimum dwell time filter ---
    # Remove brief visits that don't meet threshold
    df = df.loc[df["duration"] >= float(min_dwell_time)]

    # --- Clean up invalid/missing data ---
    # Treat empty strings as missing and drop rows with any missing required fields
    df["place_id"] = df["place_id"].replace("", pd.NA)
    df = df.dropna(subset=["datetime", "duration", "place_id", "user_id"])

    # --- Sort by user and time ---
    # Reproduces SQL "WITHIN GROUP (ORDER BY VISIT_TIME)" behavior
    df = df.sort_values(["user_id", "datetime"], kind="mergesort")

    # --- Aggregate into per-user visit sequences ---
    # Groups all visits by user and creates ordered lists (equivalent to SQL ARRAY_AGG)
    agg = (
        df.groupby("user_id", sort=False)
        .agg(
            PLACE_TS=("place_id", list),  # List of places visited
            TIME_TS=("datetime", list),  # List of visit times
            DWELL_TS=("duration", list),  # List of dwell times
        )
        .reset_index()
        .rename(columns={"user_id": "USER_ID"})
    )

    # --- Generate time series and compute contact matrix ---
    # Convert visit sequences into discretized time series
    users, users_time_series = make_TS(agg, datetime_window, delta_t)

    # Get POI area information (simplified version with default areas)
    area_df = get_POI_areas(input_table, poi_table, datetime_window)

    # Compute weighted contact matrix
    W = get_weighted_contact_matrix_sparse(users_time_series, area_df)

    # Save matrix for later analysis/debugging
    sp.save_npz("fake_data/W.npz", W)

    return W


def _ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _bincount_series(values) -> pd.Series:
    """
    Count occurrences of unique values and return sorted Series.

    Helper function for computing distributions. Counts how many times each
    unique value appears and returns results sorted by value.

    Args:
        values: Array-like of values to count

    Returns:
        pd.Series: Series with unique values as index and counts as values,
                  sorted by index
    """
    s = pd.Series(values)
    vc = s.value_counts(dropna=False).sort_index()
    return vc


def _edge_joint_counts(A: sp.spmatrix, node_values: np.ndarray) -> pd.DataFrame:
    """
    Compute joint distribution of node values over edges.

    For each edge (i,j) in the sparse adjacency matrix, records the pair
    (node_values[i], node_values[j]) and counts occurrences. Used for computing
    degree-degree or strength-strength distributions on edges.

    Args:
        A (sp.spmatrix): Sparse adjacency matrix (assumed symmetric for undirected network)
        node_values (np.ndarray): Array of values for each node (e.g., degrees or strengths)

    Returns:
        pd.DataFrame: DataFrame with columns:
            - V1: Smaller value of the pair (ensures V1 <= V2)
            - V2: Larger value of the pair
            - COUNT: Number of edges with this value pair

    Note:
        - Diagonal (self-loops) is ignored
        - For symmetric matrices, only keeps one direction per edge (i<j)
        - Results in undirected edge counting
    """
    if not sp.isspmatrix(A):
        raise TypeError("A must be a scipy sparse matrix.")

    # Convert to COO format for easy edge iteration
    A = A.tocoo()
    rows, cols = A.row, A.col

    # Ignore diagonal (self-loops)
    mask = rows != cols
    rows, cols = rows[mask], cols[mask]

    # For symmetric matrices, COO contains both (i,j) and (j,i)
    # Keep each undirected edge only once by keeping i<j
    keep = rows < cols
    rows, cols = rows[keep], cols[keep]

    # Get node values for both endpoints of each edge
    v1 = node_values[rows]
    v2 = node_values[cols]

    # Ensure canonical ordering: always have smaller value first (V1 <= V2)
    lo = np.minimum(v1, v2)
    hi = np.maximum(v1, v2)

    # Count occurrences of each (V1, V2) pair
    df = pd.DataFrame({"V1": lo, "V2": hi})
    out = (
        df.value_counts(sort=False).reset_index(name="COUNT").sort_values(["V1", "V2"])
    )
    return out


def generate_distributions(
    W: sp.spmatrix,
    table_names: list[str],
    cities: list[str],
    ds: float = 5e-4,
):
    """
    Compute and save network distribution statistics to CSV files (local/S3 version).

    This is the pandas-based version that outputs CSV files instead of updating
    Snowflake tables. It computes the same distributions as the Snowflake version:
    single-node and pairwise (edge) distributions for degree and strength metrics.

    Distributions computed:
    1. Degree distribution (K_SINGLE): P(k) - distribution of node degrees
    2. Pairwise degree distribution (K_DOUBLE): P(k1, k2) - joint distribution of edge endpoint degrees
    3. Strength distribution (S_SINGLE): P(s) - distribution of node strengths
    4. Pairwise strength distribution (S_DOUBLE): P(s1, s2) - joint distribution of edge endpoint strengths
    5. Joint degree-strength distribution (JOINT_KS): P(k, s) - joint distribution per node

    Args:
        W (sp.spmatrix): Weighted contact matrix (N×N)
        table_names (list[str]): List of 5 output filenames (without .csv extension):
                                [k_single, k_double, s_single, s_double, joint_ks]
        cities (list[str]): List of city names processed so far (for column naming)
        ds (float, optional): Bin width for strength discretization. Default: 5e-4

    Returns:
        dict: Dictionary mapping distribution types to output file paths

    Note:
        - Outputs to S3 bucket: s3://**DEDICATED_BUCKET**/test_philadelphia/
        - CSV format with columns for each city processed
        - Earlier cities get 0 values, current city gets computed counts
    """
    # Output directory: S3 bucket for Philadelphia data
    # output_schema = "fake_data"  # For local testing
    output_schema = "s3://**DEDICATED_BUCKET**/test_philadelphia"
    out_dir = output_schema

    # Validate inputs
    if len(table_names) < 5:
        raise ValueError("table_names must contain at least 5 filenames.")

    if len(cities) < 1:
        raise ValueError("cities must contain at least one city name.")

    # Convert weighted network to binary (unweighted) for degree calculations
    W_bin = W.sign()

    # Calculate network metrics for all nodes
    degrees = W_bin.sum(axis=1, dtype=int).A1  # Node degrees (binary)
    strengths = W.sum(axis=1, dtype=float).A1  # Node strengths (weighted)

    # Discretize strengths into bins for distribution analysis
    binned_s = np.round(np.ceil(strengths / ds) * ds, 4)

    # Multi-city column setup:
    # Create one column per city; fill earlier cities with 0; current city gets computed counts
    # This enables incremental accumulation across multiple city analyses
    city_cols = [c.upper() for c in cities]
    last_city_col = city_cols[-1]
    earlier_city_cols = city_cols[:-1]

    # -------------------------
    # 1) Degree Distribution (K_SINGLE)
    # -------------------------
    # Count how many nodes have each degree value
    k_counts = _bincount_series(degrees)  # index=k, value=count
    df_k_single = pd.DataFrame(
        {"K": k_counts.index.astype(int), last_city_col: k_counts.values.astype(int)}
    )
    # Add zero columns for previously processed cities
    for c in earlier_city_cols:
        df_k_single[c] = 0
    # Reorder columns: K first, then all city columns
    df_k_single = df_k_single[["K"] + city_cols]
    df_k_single.to_csv(out_dir + f"/{table_names[0]}.csv", index=False)

    # -------------------------
    # 2) Pairwise Degree Distribution on Edges (K_DOUBLE)
    # -------------------------
    # Count edges by the degrees of their endpoints
    kk = _edge_joint_counts(W_bin, degrees)  # Returns V1, V2, COUNT
    df_k_double = pd.DataFrame(
        {
            "K1": kk["V1"].astype(int),
            "K2": kk["V2"].astype(int),
            last_city_col: kk["COUNT"].astype(int),
        }
    )
    # Add zero columns for previously processed cities
    for c in earlier_city_cols:
        df_k_double[c] = 0
    df_k_double = df_k_double[["K1", "K2"] + city_cols]
    df_k_double.to_csv(out_dir + f"/{table_names[1]}.csv", index=False)

    # -------------------------
    # 3) Strength Distribution (S_SINGLE)
    # -------------------------
    # Count how many nodes have each binned strength value
    s_counts = _bincount_series(binned_s)  # index=s, value=count
    df_s_single = pd.DataFrame(
        {"S": s_counts.index.astype(float), last_city_col: s_counts.values.astype(int)}
    )
    # Add zero columns for previously processed cities
    for c in earlier_city_cols:
        df_s_single[c] = 0
    df_s_single = df_s_single[["S"] + city_cols]
    df_s_single.to_csv(out_dir + f"/{table_names[2]}.csv", index=False)

    # -------------------------
    # 4) Pairwise Strength Distribution on Edges (S_DOUBLE)
    # -------------------------
    # Count edges by the binned strengths of their endpoints
    # Note: Counts occurrences of (binned_s_i, binned_s_j) pairs over edges
    ss = _edge_joint_counts(W, binned_s)  # Returns V1, V2, COUNT
    df_s_double = pd.DataFrame(
        {
            "S1": ss["V1"].astype(float),
            "S2": ss["V2"].astype(float),
            last_city_col: ss["COUNT"].astype(int),
        }
    )
    # Add zero columns for previously processed cities
    for c in earlier_city_cols:
        df_s_double[c] = 0
    df_s_double = df_s_double[["S1", "S2"] + city_cols]
    df_s_double.to_csv(out_dir + f"/{table_names[3]}.csv", index=False)

    # -------------------------
    # 5) Joint Degree-Strength Distribution per Node (JOINT_KS)
    # -------------------------
    # Count how many nodes have each (degree, strength_bin) combination
    df_ks = pd.DataFrame({"K": degrees.astype(int), "S": binned_s.astype(float)})
    ks_counts = (
        df_ks.value_counts(sort=False)
        .reset_index(name=last_city_col)
        .sort_values(["K", "S"])
    )
    # Add zero columns for previously processed cities
    for c in earlier_city_cols:
        ks_counts[c] = 0
    df_joint_ks = ks_counts[["K", "S"] + city_cols]
    df_joint_ks.to_csv(out_dir + f"/{table_names[4]}.csv", index=False)

    return {
        "K_SINGLE": str(out_dir + f"/{table_names[0]}.csv"),
        "K_DOUBLE": str(out_dir + f"/{table_names[1]}.csv"),
        "S_SINGLE": str(out_dir + f"/{table_names[2]}.csv"),
        "S_DOUBLE": str(out_dir + f"/{table_names[3]}.csv"),
        "JOINT_KS": str(out_dir + f"/{table_names[4]}.csv"),
    }


def run_foreach_city(
    input_table, history_poi_table, metadata, datetime_window, table_names, cities
):
    """
    Process a single city and generate distribution files.

    Orchestrates the network computation and distribution generation for one city,
    then saves results to CSV files in S3.

    Args:
        input_table (pd.DataFrame): DataFrame containing visit data for this city
        history_poi_table: POI metadata (geodataframe or similar)
        metadata (dict): Configuration parameters including:
            - 'city': Name of the city being processed
            - 'min_dwell_time': Minimum dwell time filter (minutes)
            - 'delta_t': Time discretization interval (minutes)
        datetime_window (list): List of (start, end) datetime tuples for analysis
        table_names (list): Names of output CSV files for storing distributions
        cities (list): List of cities processed so far (for column naming)

    Returns:
        dict: Dictionary mapping distribution types to output file paths
    """
    W = compute_network_poi(
        input_table=input_table,
        datetime_window=datetime_window,
        min_dwell_time=metadata["min_dwell_time"],
        delta_t=metadata["delta_t"],
        poi_table=history_poi_table,
    )
    results = generate_distributions(W, table_names, cities)


def add_integer_place_ids(input_table: pd.DataFrame):
    """
    Add integer place_id column based on unique location strings.

    Converts string-based location identifiers to integer place_ids for
    efficient processing and storage. Creates a deterministic mapping from
    location strings to integer IDs.

    Args:
        input_table (pd.DataFrame): DataFrame with 'location' column containing
                                   location identifiers (strings)

    Returns:
        tuple: (updated_df, mapping_df) where:
            - updated_df: Original DataFrame with new 'place_id' column (Int64)
            - mapping_df: DataFrame with columns (location, place_id) showing
                         the mapping, sorted by place_id

    Raises:
        ValueError: If input_table doesn't contain 'location' column

    Note:
        - Empty strings are treated as missing values (NA)
        - Missing locations get place_id = NA
        - Uses pandas Categorical for deterministic ordering
    """

    if "location" not in input_table.columns:
        raise ValueError("input_table must contain a 'location' column.")

    df = input_table.copy()

    # Treat empty strings as missing values
    df["location"] = df["location"].replace("", pd.NA)

    # Create categorical codes for deterministic integer mapping
    # This assigns integers 0, 1, 2, ... to unique location values
    df["place_id"] = pd.Categorical(df["location"]).codes

    # Replace -1 (pandas code for missing category) with NA
    df.loc[df["place_id"] == -1, "place_id"] = pd.NA

    # Convert to nullable integer type (allows NA values)
    df["place_id"] = df["place_id"].astype("Int64")

    # Build mapping table showing location string → place_id correspondence
    mapping_df = (
        df[["location", "place_id"]]
        .dropna()
        .drop_duplicates()
        .sort_values("place_id")
        .reset_index(drop=True)
    )

    return df, mapping_df


def pipeline(datetime_window, min_dwell_time, delta_t):
    """
    Main pipeline for processing Philadelphia mobility data.

    Orchestrates the full analysis pipeline:
    1. Loads visit data and POI metadata from S3
    2. Adds integer place_ids to visit data
    3. Computes contact network
    4. Generates and saves distribution statistics

    Args:
        datetime_window (list): List of (start, end) datetime tuples defining analysis periods
        min_dwell_time (float): Minimum dwell time in minutes for filtering visits
        delta_t (float): Time discretization interval in minutes

    Note:
        - Data paths are hardcoded to Philadelphia synthetic dataset
        - Outputs to s3://**DEDICATED_BUCKET**/test_philadelphia/
        - Currently processes single city (Philadelphia)
    """
    # S3 paths for data and outputs

    STOP_TABLES_PATH = "s3://**STOP_TABLE_ADDRESS**"
    POI_DATA_PATH = "s3://**POI_DATA_ADDRESS**"

    # Load input datasets from S3
    input_table = loader.from_file(STOP_TABLES_PATH, format="parquet")
    history_poi_table = gpd.read_parquet(POI_DATA_PATH)
    print("Loaded data sets")

    # Convert location strings to integer place_ids for efficient processing
    input_table, mapping_df = add_integer_place_ids(input_table)

    # City list (single city in this version, but structure supports multi-city)
    cities = ["Philadelphia"]

    ## Define distribution table names
    ## WARNING: Ordering is critical for generate_distributions function!
    ## Order must be: [k_single, k_double, s_single, s_double, joint_ks]
    ## If adding triplet distributions, update indices in generate_distributions
    tables = [
        f"k_single_wd_06_2025_dt_{delta_t}",
        f"k_double_wd_06_2025_dt_{delta_t}",
        f"s_single_wd_06_2025_dt_{delta_t}",
        f"s_double_wd_06_2025_dt_{delta_t}",
        f"joint_ks_wd_06_2025_dt_{delta_t}",
    ]

    # Process each city (currently just Philadelphia, but supports iteration)
    for i in range(len(cities)):
        # Prepare metadata dictionary with analysis parameters
        metadata = {
            "city": cities[i],
            "delta_t": delta_t,
            "min_dwell_time": min_dwell_time,
        }
        # Track which cities have been processed so far (for column naming)
        cities_done = cities[: i + 1]

        # Run analysis for this city
        run_foreach_city(
            input_table,
            history_poi_table,
            metadata,
            datetime_window,
            tables,
            cities_done,
        )


def main():
    """
    Entry point for the Philadelphia contact network analysis.

    Configures analysis parameters and executes the pipeline for Philadelphia
    synthetic mobility data. Current configuration:
    - Time period: June 2025 (full month)
    - Time discretization: 6-hour bins (360 minutes)
    - No minimum dwell time filter

    This can be run as a standalone script or imported and called from other code.
    """

    # Define analysis time window
    # Currently set to full month of June 2025 for Philadelphia synthetic dataset
    datetime_list = []
    start_date = datetime(2025, 6, 1, 0, 0)
    end_date = datetime(2025, 7, 1, 0, 0)
    datetime_list.append((start_date, end_date))

    # Analysis parameters
    min_dwell_time = 0.0  # No minimum dwell time filter (include all visits)
    delta_t = 360.0  # 6-hour time bins (360 minutes)

    # Execute the pipeline
    results = pipeline(datetime_list, min_dwell_time, delta_t)


if __name__ == "__main__":
    main()
