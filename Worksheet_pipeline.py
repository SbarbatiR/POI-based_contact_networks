# The Snowpark package is required for Python Worksheets. 
# You can add more packages by selecting them using the Packages control and then importing them.
import json
import numpy as np
import pandas as pd
import scipy.sparse as sp
from snowflake.snowpark import Session
from datetime import datetime, timezone
from snowflake.snowpark.types import StringType

def main(session: Session): 
    def run_query(query=False, out_pd=False):
        result = session.sql(query)
        if out_pd: return result.to_pandas()
        else: return result.show()
    def pipeline(datetime_window, min_dwell_time, delta_t):
        def run_foreach_city(input_table, history_poi_table, metadata, datetime_window, table_names, cities):

            def get_POI_areas(input_table, poi_table, datetime_list):
                # 1) turn your datetime_list into [(YYYYMMDD, YYYYMMDD), …]
                int_intervals = [
                    (sd.year * 10000 + sd.month * 100 + sd.day,
                     ed.year * 10000 + ed.month * 100 + ed.day)
                    for sd, ed in datetime_list
                ]
            
                # 2) build a WHERE predicate like:
                #     (t.EVENT_DATE BETWEEN 20190501 AND 20190503)
                #  OR (t.EVENT_DATE BETWEEN 20190506 AND 20190510)
                where_pred = " OR\n       ".join(
                    f"(t.EVENT_DATE BETWEEN {start} AND {end})"
                    for start, end in int_intervals
                )
            
                # 3) single-query: join input_table to poi_table, filter dates, compute area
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
            
                # run it straight into pandas without an intermediate df
                return run_query(query, out_pd=True)

            def get_weighted_contact_matrix_sparse(TS, area_df):
                """
                TS:      np.ndarray, shape (N, M), of integer place_ids
                area_df: pd.DataFrame with columns ['place_id','area_sq_meters']
                
                Returns:
                  W_csr:  scipy.sparse.csr_matrix, shape (N, N)
                    where W[i,j] = sum_t [TS[i,t]==TS[j,t]] * (1/area_of_that_place)
                """
                
                N, M = TS.shape
                
                #Make sure thge dtypes line up
                area_df['PLACE_ID'] = area_df['PLACE_ID'].astype(TS.dtype)
            
                # 1) Build place_id → weight (1/area) dict
                inv_area = {
                    pid: 1.0/area
                    for pid, area in zip(area_df['PLACE_ID'], area_df['AREA_SQ_METERS'])
                }
            
                # 2) Flatten the visits into three 1-D arrays:
                #    - flat_pids[k] = place_id of the k-th visit,
                #    - rows[k]      = series index  i  of that visit,
                #    - cols[k]      = time   index  t  of that visit.
                flat_pids = TS.ravel()
                rows      = np.repeat(np.arange(N), M)
                cols      = np.tile(np.arange(M), N)
            
                # 3) Keep only the visits for which we have a weight:
                mask      = np.isin(flat_pids, list(inv_area))
                rows      = rows[mask]
                cols      = cols[mask]
                flat_pids = flat_pids[mask]
            
                # 4) Sort by place_id so that identical pids are contiguous:
                order     = np.argsort(flat_pids)
                rows      = rows[order]
                cols      = cols[order]
                flat_pids = flat_pids[order]
            
                # 5) Find the boundaries of each place_id block
                unique_pids, start_idx, counts = np.unique(
                    flat_pids, return_index=True, return_counts=True
                )
            
                # 6) Build up W by accumulating for each place p:
                W = sp.csr_matrix((N, N), dtype=float)
            
                for pid, start, cnt in zip(unique_pids, start_idx, counts):
                    w = inv_area[pid]                  # the 1/area weight
            
                    # slice out the visits for this place:
                    sub_rows = rows[start:start+cnt]
                    sub_cols = cols[start:start+cnt]
            
                    # build the N×M indicator B_p of who was at pid when:
                    Bp = sp.coo_matrix(
                        (np.ones(cnt), (sub_rows, sub_cols)),
                        shape=(N, M),
                    ).tocsr()
            
                    # Bp @ Bp.T is the co-occurrence counts at pid; scale by w
                    W += w * (Bp @ Bp.T)
                W = W - sp.diags(W.diagonal())  # zero out self-contacts
                W.eliminate_zeros()
                return W.tocsr()

            def make_TS(df, tspan_list, h):
                '''
                df: input DataFrame with columns 'USER_ID'(integer), 'PLACES_TS'(integer), 'TIMES_TS'(datetime with tz), 'DWELLTIMES_TS'(integer representing minutes)
                tspan: Tuple like (initial_time, final_time) where entries are defined in datetime format
                h: time interval for discretization (in minutes)
                '''
                nodes, TS = [], []
                # N = int(((tspan[1] - tspan[0]).total_seconds() / 60) / h)
                
                for _, row in df.iterrows():
                    nodes.append(row['USER_ID'])
                    # _TS = np.zeros(N, dtype=int)
                    _TS = np.array([])

                    for start, end in tspan_list:
                        N = int(((end - start).total_seconds() / 60) / h)
                        _TS_iter = np.zeros(N, dtype=int)
                    
                        for i, t in enumerate(row['TIME_TS']):  # t is already a datetime object
                            t0 = datetime.strptime(t, '%Y-%m-%d %H:%M:%S.%f %z').replace(tzinfo=None)
                            if (t0 >= start) and (t0 <= end):
                                minutes_since_start = (t0 - start).total_seconds() / 60
                                idx1 = int(np.floor(minutes_since_start / h))
                                idx2 = int(np.ceil((minutes_since_start + row['DWELL_TS'][i]) / h))
                                idx2 = min(idx2, N)
                                
                                _TS_iter[idx1:idx2] = row['PLACE_TS'][i]
                            elif t0 > end:
                                continue

                        _TS = np.append(_TS,_TS_iter)
                    # _TS[_TS == 0.0] = row['user_id']*1000 + 1
            
                    TS.append(_TS)
            
                return np.array(nodes), np.array(TS)

            def compute_network_poi(
                                    input_table,
                                    poi_table,
                                    datetime_window,
                                    min_dwell_time: float = 0.0,
                                    delta_t: float = 10.0
            ):
                '''
                Function to compute the network of users who visited a specific point of interest (POI) in a given city.
                The function retrieves user visit data from a database, processes it to create time series for each user,
                and then computes the edges of the network based on user interactions.
            
                datetime_window: tuple
                    A tuple containing two datetime objects representing the start and end of the time window for analysis.
            
                min_dwell_time: float
                    The minimum dwell time (in minutes) for a user to be considered as having visited the POI.
            
                delta_t: float
                    The time interval (in minutes) for discretizing the time series.
            
                Returns:
                    The weighted contact matrix as a sparse matrix.
                '''

                clauses = []
                for start, end in datetime_window:
                    # If your dates are already strings in SQL-format, use them directly;
                    # otherwise format your datetime/date objects appropriately.
                    clauses.append(f"(EVENT_DATE BETWEEN '{start.strftime('%Y%m%d')}' AND '{end.strftime('%Y%m%d')}')")
                date_stmt = " OR ".join(clauses)
                if len(datetime_window) == 1: date_stmt = date_stmt[1:-1]
                
                # query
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
            
                # read data
                df = run_query(query=query, out_pd=True)
                
                df["TIME_TS"] = df["TIME_TS"].apply(json.loads)
                df["PLACE_TS"] = df["PLACE_TS"].apply(json.loads)
                df["DWELL_TS"] = df["DWELL_TS"].apply(json.loads)
                
                users, users_time_series = make_TS(df,  datetime_window, delta_t)
                
                del df
                
                ###GET AREA OF UNIQUE POIS####
                area_df = get_POI_areas(input_table, poi_table, datetime_window)
                W = get_weighted_contact_matrix_sparse(users_time_series, area_df)
            
                del users
                del users_time_series
            
                return W

            def generate_distributions(W, table_names, cities, ds=5e-4):

                def update_distr_table(df_temp, merg_stm, new_city):
                
                    session.write_pandas(   
                        df = df_temp, 
                        table_name = "TEMP", 
                        database='**DEDICATED_SCHEMA**', 
                        schema='CONTACTS_POI_EXPORT_2', 
                        auto_create_table=True
                    )

                    #Add column to main table
                    add_clm_stm = f"""
                        ALTER TABLE {output_schema}.{table_name}
                        ADD COLUMN {new_city} BIGINT
                        NOT NULL
                        DEFAULT 0;
                    """
                    run_query(add_clm_stm)
                    
                    run_query(merg_stm)
                    
                    #Drop temp table
                    drop_stm = f"""DROP TABLE IF EXISTS dedicated.CONTACTS_POI_EXPORT_2.TEMP;"""
                    run_query(drop_stm)

                def update_mem_and_count(W, degrees):

                    W_coo = W.tocoo()
                    # 2) Build two arrays of length nnz: deg(u) and deg(v) for each edge
                    di = degrees[W_coo.row]
                    dj = degrees[W_coo.col]
                
                    # 3) Stack into an (nnz,2) array of pairs, then find unique rows + inverse map
                    pairs, inv = np.unique(
                        np.stack((di, dj), axis=1),
                        axis=0, 
                        return_inverse=True
                    )
                    # pairs.shape == (k,2) where k ≪ nnz
                
                    # 4) Update mem_dict with any brand-new pairs, and record their final IDs
                    md = {}
                    # mem_id[i] will be the dict-index for pairs[i]
                    mem_id = np.empty(len(pairs), dtype=int)
                
                    for idx, (d1, d2) in enumerate(pairs):
                        key = (d1, d2)
                        if key not in md:
                            md[key] = len(md)
                        mem_id[idx] = md[key]
                
                    # 5) Count how many times each unique pair occurs
                    counts = np.bincount(inv, minlength=len(pairs))
                
                    # 6) Build the new_col array in one shot
                    new_size = len(md)
                    new_col = np.zeros(new_size, dtype=int)
                    new_col[mem_id] = counts
                
                    return new_col, md.keys()
                
                def update_triplet_counts(W, degrees):
                    """
                    For each edge (i→j) and for each k with W[k,j]≠0, we tally the triple
                    (degrees[i], degrees[j], degrees[k]).  This version
                    groups by column j, so you only loop in Python over each j once,
                    and do the i×k cartesian product inside NumPy.
                    """
                    # ensure per-table dict
                    md = {}
                
                    # switch to csc so we can slice columns fast
                    W_csc    = W.tocsc()
                    n_cols   = W_csc.shape[1]
                
                    # temporary map from mem-ID → count
                    count_map = {}
                
                    # loop once per column
                    for j in range(n_cols):
                        start, end = W_csc.indptr[j], W_csc.indptr[j+1]
                        rows_j = W_csc.indices[start:end]           # all i with W[i,j]≠0
                        if rows_j.size == 0:
                            continue
                
                        # assemble degree arrays for i and k
                        di = degrees[rows_j]                         # shape (d,)
                        dk = di                                      # same set for k
                        dj = degrees[j]                              # scalar
                
                        # make the full i×k grid inside NumPy:
                        #   di_all = repeat each di for each k
                        #   dk_all = tile each dk for each i
                        di_all = np.repeat(di, dk.size)
                        dk_all = np.tile(dk, di.size)
                        dj_all = np.full(di_all.shape, dj)
                
                        # stack into an (n_triples,3) array
                        triples = np.stack((di_all, dj_all, dk_all), axis=1)
                
                        # find unique triples *for this column* and how often each occurs
                        uniq_triples, inv = np.unique(triples, axis=0, return_inverse=True)
                        counts       = np.bincount(inv)
                
                        # register any brand-new triples in md, and collect their IDs
                        ids = []
                        for tup in map(tuple, uniq_triples):
                            if tup not in md:
                                md[tup] = len(md)
                            ids.append(md[tup])
                
                        # accumulate into our global count_map
                        for mid, cnt in zip(ids, counts):
                            count_map[mid] = count_map.get(mid, 0) + int(cnt)

                    # Now build the aligned counts array:
                    k = len(md)
                    aligned_counts = np.zeros(k, dtype=int)
                    for mid, cnt in count_map.items():
                        aligned_counts[mid] = cnt
                
                    return aligned_counts, md.keys()

                
                output_schema = "**DEDICATED_SCHEMA**.CONTACTS_POI_EXPORT_2"
                W_bin = W.sign()
                
                degrees = W_bin.sum(axis=1, dtype = int).A1
                strengths = W.sum(axis=1, dtype = float).A1
                binned_s  = np.round(np.ceil(strengths / ds) * ds, 4)

                if len(cities) > 1:
                    zero_placeholders = ", ".join(["0"] * len(cities[:-1])) + ","
                else:
                    zero_placeholders = ""
                
                ### Degree distr 
                ### K_SINGLE
                table_name = table_names[0]
                new_col = np.zeros(0)

                mem_dict_temp = {}
                
                for i in range(len(degrees)):
                    if degrees[i] not in mem_dict_temp.keys():
                        mem_dict_temp[degrees[i]] = len(mem_dict_temp)
                        new_col = np.append(new_col, 0)
                    new_col[mem_dict_temp[degrees[i]]] += 1

                # new_rows = []
                # if count_nr != 0:
                #     new_rows = all_keys[-count_nr:]
                # new_rows_id = np.arange(len(all_keys)-count_nr, len(all_keys))
                
                if len(cities) == 1:
                    col_names = f"k, {cities[-1]}"
                else:
                    col_names = "k," + ",".join([f"{city}" for city in cities])
                
                #Create temporary df
                df_temp = pd.DataFrame({
                    'K' : np.array(mem_dict_temp.keys()),
                    cities[-1].upper() : new_col
                })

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
                
                ### Degree joint distrib
                ### K_DOUBLE
                table_name = table_names[1]
                new_col, md_keys = update_mem_and_count(W_bin, degrees)


                # all_keys = list(md.keys())
                # new_rows_id = np.arange(len(all_keys)-count_nr, len(all_keys))
                # new_rows = []
                # if count_nr != 0:
                #     a_temp = all_keys[-count_nr:]
                #     new_rows = [",".join(f"{x}" for x in av) for av in a_temp]
            
                if len(cities) == 1:
                    col_names = f"k1,k2,{cities[-1]}"
                else:
                    col_names = "k1,k2," + ",".join([f"{city}" for city in cities])
                
                #Create temporary df
                df_temp = pd.DataFrame({
                    'K1' : np.array([key[0] for key in md_keys]),
                    'K2' : np.array([key[1] for key in md_keys]),
                    cities[-1].upper() : new_col
                })

                #Merge temp table in main table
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
                
                ### Degree joint distrib 3
                ### K_TRIPLE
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
                                
                ### Strength distr
                ### S_SINGLE
                table_name = table_names[2]
                new_col = np.zeros(0)
                mem_dict_temp = {}
                
                for i in range(len(binned_s)):
                    if binned_s[i] not in mem_dict_temp.keys():
                        mem_dict_temp[binned_s[i]] = len(mem_dict_temp)
                        new_col = np.append(new_col, 0)
                    new_col[mem_dict_temp[binned_s[i]]] += 1
                
                if len(cities) == 1:
                    col_names = f"s,{cities[-1]}"
                else:
                    col_names = "s," + ",".join([f"{city}" for city in cities])
                
                #Create temporary df
                df_temp = pd.DataFrame({
                    'S' : np.array(mem_dict_temp.keys()),
                    cities[-1].upper() : new_col
                })
                
                #Merge temp table in main table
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
                
                ### Strength joint distrib
                ### S_DOUBLE
                table_name = table_names[3]
                new_col, md_keys = update_mem_and_count(W, binned_s)
                            
                if len(cities) == 1:
                    col_names = f"s1,s2,{cities[-1]}"
                else:
                    col_names = "s1,s2," + ",".join([f"{city}" for city in cities])
                
                #Create temporary df
                df_temp = pd.DataFrame({
                    'S1' : np.array([key[0] for key in md_keys]),
                    'S2' : np.array([key[1] for key in md_keys]),
                    cities[-1].upper() : new_col
                })
                
                #Merge temp table in main table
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
                            
                ### Strength joint distrib 3
                ### S_TRIPLE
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
                                
                ### JOINT_KS
                table_name = table_names[4]
                new_col = np.zeros(0)

                mem_dict_temp = {}
                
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
                
                #Create temporary df
                df_temp = pd.DataFrame({
                    'K' : np.array([int(key[0]) for key in mem_dict_temp.keys()]),
                    'S' : np.array([float(key[1]) for key in mem_dict_temp.keys()]),
                    cities[-1].upper() : new_col
                })
                
                #Merge temp table in main table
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

            W = compute_network_poi(input_table = input_table, datetime_window = datetime_window, min_dwell_time = metadata['min_dwell_time'], delta_t = metadata['delta_t'], poi_table = history_poi_table)
            results = generate_distributions(W, table_names, cities)

        schema_dedicated = '**DEDICATED_SCHEMA**'
        schema_name = '**SCHEMA_NAME**'
        visit_table = f"{schema_name}.**TABLE_OF_VISITS**"
        poi_table = f"{schema_name}.**TABLE_OF_POI**"
        history_poi_table = f"{schema_name}.**TABLE_OF_POI_HISTORY**"

        city_names_query = f"""
            SELECT *
            FROM {schema_dedicated}.city_population
        """
        
        cities = np.array(run_query(city_names_query, out_pd=True)['City'])
        cities = cities[::-1]
        
        
        ## WARNING, ORDERING OF TABLE NAMES IS IMPORTANT
        ## First k (single, double) then s (single, double) then ks
        ## If you add the triple join distribution then change the indeces in the generate_ditribuitions function
        tables = ["k_single_wd_04_2019_dt_360", "k_double_wd_04_2019_dt_360", "s_single_wd_04_2019_dt_360", "s_double_wd_04_2019_dt_360", "joint_ks_wd_04_2019_dt_360"]
        
        for i in range(len(cities)):
            metadata = {
                'city': cities[i],
                'delta_t': delta_t,
                'min_dwell_time': min_dwell_time
            }
            input_table = f'{schema_dedicated}.{cities[i]}'
            cities_done = cities[:i+1]
            run_foreach_city(input_table, history_poi_table, metadata, datetime_window, tables, cities_done)


    datetime_list = []
    start_date = datetime(2019, 4, 1, 0, 0, tzinfo=None)
    end_date = datetime(2019, 4, 5, 23, 59, tzinfo=None)
    datetime_list.append((start_date, end_date))
    start_date = datetime(2019, 4, 8, 0, 0, tzinfo=None)
    end_date = datetime(2019, 4, 12, 23, 59, tzinfo=None)
    datetime_list.append((start_date, end_date))
    start_date = datetime(2019, 4, 15, 0, 0, tzinfo=None)
    end_date = datetime(2019, 4, 19, 23, 59, tzinfo=None)
    datetime_list.append((start_date, end_date))
    start_date = datetime(2019, 4, 22, 0, 0, tzinfo=None)
    end_date = datetime(2019, 4, 26, 23, 59, tzinfo=None)
    datetime_list.append((start_date, end_date))
    start_date = datetime(2019, 4, 29, 0, 0, tzinfo=None)
    end_date = datetime(2019, 4, 30, 23, 59, tzinfo=None)
    datetime_list.append((start_date, end_date))
    
    min_dwell_time = 0.0
    delta_t=360.0

    results = pipeline(datetime_list, min_dwell_time, delta_t)