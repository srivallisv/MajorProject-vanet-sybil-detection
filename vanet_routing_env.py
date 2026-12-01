import os
import sys
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')

PROJECT_DIR = r"C:\vanet sybil detection"
DATASET_PATH = os.path.join(PROJECT_DIR, "balanced_dataset_80k", "vanet_dataset_80k.csv")
if not os.path.exists(DATASET_PATH):
    DATASET_PATH = os.path.join(PROJECT_DIR, "vanet_dataset.csv")
TRUST_PATH = os.path.join(PROJECT_DIR, "trust_scores.csv")
BLACKLIST_PATH = os.path.join(PROJECT_DIR, "blacklist_table.csv")

RANGE_LIMIT = 300.0 # 300 meters direct transmission range matching C++ DemoBaseApplLayer
MAX_NEIGHBORS = 10 # Padded fixed candidate action space size
MAX_HOPS = 15 # Maximum hops per journey

class VANETRoutingEnv:
    def __init__(self, dataset_path=None, trust_path=None, blacklist_path=None):
        ds_path = dataset_path if dataset_path else DATASET_PATH
        if not os.path.exists(ds_path):
            alt_path = os.path.join(PROJECT_DIR, "balanced_dataset_80k", "vanet_dataset_80k.csv")
            if os.path.exists(alt_path):
                ds_path = alt_path

        tr_path = trust_path if trust_path else TRUST_PATH
        bl_path = blacklist_path if blacklist_path else BLACKLIST_PATH

        print(f"Loading dataset into VANETRoutingEnv from {ds_path}...")
        self.df = pd.read_csv(ds_path)

        # Ensure seed_id is present so vehicles are grouped strictly within their simulation run
        if 'seed_id' not in self.df.columns:
            sc_path = ds_path.replace('.csv', '_sidecar.csv')
            if not os.path.exists(sc_path):
                sc_path = os.path.join(PROJECT_DIR, "balanced_dataset_80k", "vanet_dataset_80k_sidecar.csv")
            if os.path.exists(sc_path):
                sc_df = pd.read_csv(sc_path)
                if 'seed_id' in sc_df.columns:
                    self.df['seed_id'] = sc_df['seed_id']
                else:
                    self.df['seed_id'] = 0
            else:
                self.df['seed_id'] = 0

        # Build consistent integer Vehicle ID map if string pseudonyms are present
        if self.df['Vehicle ID'].dtype == object:
            unique_vids = self.df['Vehicle ID'].unique()
            self.vid_str_to_int = {str(vid): idx + 1 for idx, vid in enumerate(unique_vids)}
            self.df['Vehicle ID'] = self.df['Vehicle ID'].astype(str).map(self.vid_str_to_int)
        else:
            self.vid_str_to_int = None
        
        print(f"Loading TrustScores from {tr_path}...")
        if os.path.exists(tr_path):
            self.trust_df = pd.read_csv(tr_path)
            if self.vid_str_to_int is not None and self.trust_df['Vehicle ID'].dtype == object:
                self.trust_df['Vehicle ID'] = self.trust_df['Vehicle ID'].astype(str).map(self.vid_str_to_int).fillna(0).astype(int)
            self.df = pd.merge(self.df, self.trust_df, on=['Vehicle ID', 'Timestamp'], how='left')
            self.df['TrustScore'] = self.df['TrustScore'].fillna(1.0)
        else:
            if 'Suspicion Score' in self.df.columns:
                self.df['TrustScore'] = (1.0 - self.df['Suspicion Score'].clip(0.0, 1.0)).fillna(1.0)
            else:
                self.df['TrustScore'] = 1.0
        
        print(f"Loading Blacklist Table from {bl_path}...")
        if os.path.exists(bl_path):
            self.bl_df = pd.read_csv(bl_path)
            self.bl_map = {}
            for _, row in self.bl_df.iterrows():
                raw_vid = str(row['Vehicle ID'])
                if self.vid_str_to_int is not None and raw_vid in self.vid_str_to_int:
                    vid = self.vid_str_to_int[raw_vid]
                else:
                    try:
                        vid = int(raw_vid)
                    except ValueError:
                        vid = hash(raw_vid) % (10**9)
                dt = float(row['Detection Time'])
                if vid not in self.bl_map or dt < self.bl_map[vid]:
                    self.bl_map[vid] = dt
        else:
            self.bl_map = {}
            
        # Pre-compute BlacklistStatus per row (vectorized)
        if self.bl_map:
            det_time_col = self.df['Vehicle ID'].map(self.bl_map)
            self.df['BlacklistStatus'] = (det_time_col.notna() & (self.df['Timestamp'] >= det_time_col)).astype(int)
        else:
            self.df['BlacklistStatus'] = 0
        
        # Precompute numpy graph cache per (seed_id, timestamp) slice so ONLY vehicles
        # from the exact same simulation run can ever be considered neighbors
        self.sim_keys = []
        self.ts_cache = {}
        try:
            from scipy.sparse import csr_matrix
            from scipy.sparse.csgraph import connected_components
            _has_scipy = True
        except ImportError:
            _has_scipy = False

        rssi_col = 'RSSI' if 'RSSI' in self.df.columns else 'RSSI/Signal Strength'
            
        for (sid, ts), group in self.df.groupby(['seed_id', 'Timestamp']):
            sid = int(sid)
            ts = float(ts)
            key = (sid, ts)
            self.sim_keys.append(key)
            vids = group['Vehicle ID'].values.astype(int)
            pos = group[['X Position', 'Y Position']].values.astype(np.float32)
            dists = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
            adj = (dists <= RANGE_LIMIT) & (dists > 0.0)
            max_dist = float(dists.max())
            
            # Pre-compute connected components for fast reachability checks during sampling
            if _has_scipy and max_dist > RANGE_LIMIT:
                sparse_adj = csr_matrix(adj.astype(np.float32))
                n_comps, comp_labels = connected_components(sparse_adj, directed=False, return_labels=True)
            else:
                n_comps = 1
                comp_labels = np.zeros(len(vids), dtype=np.int32)
            
            self.ts_cache[key] = {
                'seed_id': sid,
                'timestamp': ts,
                'vids': vids,
                'positions': pos,
                'pdrs': group['Packet Delivery Ratio'].values.astype(np.float32),
                'rssis': group[rssi_col].values.astype(np.float32),
                'densities': group['Neighbor Count'].values.astype(np.float32),
                'speeds': group['Speed'].values.astype(np.float32),
                'delays': group['End-to-End Delay'].values.astype(np.float32),
                'bls': group['BlacklistStatus'].values.astype(np.int32),
                'trusts': group['TrustScore'].values.astype(np.float32),
                'vid_to_idx': {int(vid): idx for idx, vid in enumerate(vids)},
                'adj': adj,
                'max_dist': max_dist,
                'comp_labels': comp_labels,
                'n_comps': n_comps
            }
        self.timestamps = self.sim_keys
        print(f"SUCCESS: Environment initialized across {len(self.sim_keys)} (seed_id, timestamp) slices and {len(self.df)} vehicle rows.")
        
    def is_blacklisted(self, vid, timestamp):
        vid = int(vid)
        return 1 if (vid in self.bl_map and timestamp >= self.bl_map[vid]) else 0

    def compute_link_quality(self, pdr, rssi):
        # Normalize RSSI between [-100, -60] dBm to [0.0, 1.0]
        rssi_norm = np.clip((rssi - (-100.0)) / (-60.0 - (-100.0)), 0.0, 1.0)
        return float(0.5 * pdr + 0.5 * rssi_norm)

    def get_candidate_neighbors(self, current_vid, dest_vid, timestamp, hop_count, cum_delay, visited_vids=None, seed_id=None):
        """
        Returns:
            candidates: list of neighbor dicts
            candidate_matrix: np.ndarray of shape (MAX_NEIGHBORS, 7)
            action_mask: np.ndarray of bool of shape (MAX_NEIGHBORS,)
        """
        if seed_id is not None:
            key = (int(seed_id), float(timestamp))
        elif isinstance(timestamp, tuple):
            key = (int(timestamp[0]), float(timestamp[1]))
        else:
            key = timestamp
        group_data = self.ts_cache.get(key)
        if group_data is None:
            return [], np.zeros((MAX_NEIGHBORS, 7)), np.zeros(MAX_NEIGHBORS, dtype=bool)
            
        vid_map = group_data['vid_to_idx']
        if current_vid not in vid_map or dest_vid not in vid_map:
            return [], np.zeros((MAX_NEIGHBORS, 7)), np.zeros(MAX_NEIGHBORS, dtype=bool)
            
        curr_idx = vid_map[current_vid]
        dest_idx = vid_map[dest_vid]
        dest_pos = group_data['positions'][dest_idx]
        
        # Check if destination is directly reachable within transmission range
        if group_data['adj'][curr_idx, dest_idx]:
            pdr = float(group_data['pdrs'][dest_idx])
            rssi = float(group_data['rssis'][dest_idx])
            lq = self.compute_link_quality(pdr, rssi)
            dest_cand = [{
                'vid': int(dest_vid),
                'pdr': pdr,
                'rssi': rssi,
                'delay': float(group_data['delays'][dest_idx]),
                'trust': float(group_data['trusts'][dest_idx]),
                'bl': int(group_data['bls'][dest_idx]),
                'lq': lq,
                'dist_to_dest': 0.0
            }]
            mat = np.zeros((MAX_NEIGHBORS, 7), dtype=np.float32)
            mat[0] = [
                0.0,
                lq,
                group_data['delays'][dest_idx] / 0.001,
                group_data['trusts'][dest_idx],
                float(group_data['bls'][dest_idx]),
                (hop_count + 1) / float(MAX_HOPS),
                (cum_delay + group_data['delays'][dest_idx]) / 0.020
            ]
            mask = np.zeros(MAX_NEIGHBORS, dtype=bool)
            mask[0] = True
            return dest_cand, mat, mask

        # Find 1-hop physical transmission neighbors
        neighbor_indices = np.where(group_data['adj'][curr_idx])[0]
        visited_set = set(visited_vids) if visited_vids is not None else set()
        
        candidates = []
        for idx in neighbor_indices:
            cand_vid = int(group_data['vids'][idx])
            if cand_vid in visited_set and cand_vid != int(dest_vid):
                continue
            dist_to_dest = float(np.linalg.norm(group_data['positions'][idx] - dest_pos))
            pdr = float(group_data['pdrs'][idx])
            rssi = float(group_data['rssis'][idx])
            lq = self.compute_link_quality(pdr, rssi)
            candidates.append({
                'vid': cand_vid,
                'pdr': pdr,
                'rssi': rssi,
                'delay': float(group_data['delays'][idx]),
                'trust': float(group_data['trusts'][idx]),
                'bl': int(group_data['bls'][idx]),
                'lq': lq,
                'dist_to_dest': dist_to_dest
            })
            
        if not candidates:
            return [], np.zeros((MAX_NEIGHBORS, 7)), np.zeros(MAX_NEIGHBORS, dtype=bool)
            
        # Sort candidates primarily by geographic progress towards destination
        candidates.sort(key=lambda c: c['dist_to_dest'])
        candidates = candidates[:MAX_NEIGHBORS]
        
        candidate_matrix = np.zeros((MAX_NEIGHBORS, 7), dtype=np.float32)
        action_mask = np.zeros(MAX_NEIGHBORS, dtype=bool)
        
        for i, c in enumerate(candidates):
            candidate_matrix[i] = [
                np.clip(c['dist_to_dest'] / 1000.0, 0.0, 2.0),
                c['lq'],
                np.clip(c['delay'] / 0.001, 0.0, 1.0),
                c['trust'],
                float(c['bl']),
                (hop_count + 1) / float(MAX_HOPS),
                np.clip((cum_delay + c['delay']) / 0.020, 0.0, 2.0)
            ]
            action_mask[i] = True
            
        return candidates, candidate_matrix, action_mask

    def sample_valid_journeys(self, num_journeys=3000, seed=42, allowed_timestamps=None):
        """
        Samples valid multi-hop routing journeys where source and destination
        belong to the same connected component and are separated by > RANGE_LIMIT.
        """
        np.random.seed(seed)
        valid_journeys = []
        target_timestamps = allowed_timestamps if allowed_timestamps is not None else self.timestamps
        
        multi_hop_ts = [
            ts for ts in target_timestamps
            if self.ts_cache[ts]['max_dist'] > RANGE_LIMIT and len(self.ts_cache[ts]['vids']) >= 5
        ]
        
        if not multi_hop_ts:
            raise ValueError("No timestamps found with multi-hop connectivity!")
            
        attempts = 0
        max_attempts = num_journeys * 50
        while len(valid_journeys) < num_journeys and attempts < max_attempts:
            attempts += 1
            idx_k = np.random.choice(len(multi_hop_ts))
            key = multi_hop_ts[idx_k]
            gdata = self.ts_cache[key]
            vids = gdata['vids']
            if len(vids) < 5:
                continue
                
            idx1, idx2 = np.random.choice(len(vids), size=2, replace=False)
            src, dst = vids[idx1], vids[idx2]
            
            # Same connected component check
            if gdata['comp_labels'][idx1] != gdata['comp_labels'][idx2]:
                continue
                
            # Must require multi-hop transmission (> RANGE_LIMIT)
            dist = np.linalg.norm(gdata['positions'][idx1] - gdata['positions'][idx2])
            if dist <= RANGE_LIMIT:
                continue
                
            valid_journeys.append({
                'source': int(src),
                'destination': int(dst),
                'seed_id': int(gdata['seed_id']),
                'timestamp': float(gdata['timestamp'])
            })
            
        print(f"Sampled {len(valid_journeys)} valid multi-hop journeys across {len(multi_hop_ts)} simulation slices (attempts: {attempts}).")
        return valid_journeys
