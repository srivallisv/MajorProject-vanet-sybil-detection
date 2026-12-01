#!/usr/bin/env python3
"""
train_cnn_lstm.py
Self-contained script to train and evaluate a CNN-LSTM hybrid classifier
for per-vehicle Sybil detection in VANETs.

Data Loading & Preprocessing Specification:
1. Feature Selection (23 features in project order):
   - 13 Raw Behavioral Features:
     X Position, Y Position, Speed, Acceleration, Direction (sin/cos),
     Lane ID, Neighbor Count, Distance to RSU,
     VDF Solve Time (T_a), Expected VDF Time (T_e),
     RSSI, Packet Delivery Ratio, End-to-End Delay
   - 10 Layer-1 Suspicion Scoring Features:
     VDF Score, Spatial Score, Temporal Score, History Score,
     Dynamic Weight (alpha), Dynamic Weight (beta), Dynamic Weight (gamma), Dynamic Weight (delta),
     Suspicion Score, Dynamic Threshold (T_ss)
   Inputs strictly exclude Label, Vehicle ID, and Timestamp.

2. Grouping & Windowing:
   - Group by (seed_id, pseudonym_id) from the sidecar.
   - Temporal sliding windows of W=7 consecutive seconds.
   - Short histories are padded by repeating the first observation.

3. Vehicle-Level Stratified Splitting:
   - 70% Train / 15% Validation / 15% Test disjoint split by physical vehicle
     using (seed_id, gt_vehicle_uid) from sidecar.
   - Stratified so Sybil and Genuine vehicles are represented in every split.
   - Zero physical vehicle overlap across splits.

4. Imputation & Encodings:
   - Missing VDF Solve Time (T_a) imputed with median of the training split only,
     accompanied by an explicit binary missing-indicator feature (T_a_missing).
   - Lane ID label-encoded using training split categories only (unseen mapped to 0).
   - Direction encoded cyclically via sin(radians) and cos(radians).
   - StandardScaler fitted strictly on the training split.

5. Threshold Tuning & Evaluation:
   - Threshold tuned strictly on the validation split using F-beta (beta=1.5).
   - Evaluated on test split: Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC.
   - Layer-1 baseline (Suspicion Score > T_ss) evaluated on the identical test windows.
   - Per-attack-profile recall table & per-density performance table (N = 50 to 300).
   - Blacklist table generated from test predictions.
"""

import os
import sys
import random
from collections import defaultdict

sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    fbeta_score, roc_auc_score, average_precision_score, confusion_matrix
)
from sklearn.utils.class_weight import compute_class_weight
import joblib


def set_seeds(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)


set_seeds(42)


class EpochCheckpointCallback(tf.keras.callbacks.Callback):
    def __init__(self, check_epochs):
        super().__init__()
        self.check_epochs = check_epochs

    def on_epoch_end(self, epoch, logs=None):
        epoch_1indexed = epoch + 1
        if epoch_1indexed in self.check_epochs:
            filepath = f"checkpoint_epoch{epoch_1indexed}.keras"
            self.model.save(filepath)
            print(f"\nSaved epoch {epoch_1indexed} checkpoint to {filepath}")


class BestEpochTracker(tf.keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.best_val_loss = float('inf')
        self.best_epoch = -1

    def on_epoch_end(self, epoch, logs=None):
        val_loss = logs.get('val_loss', float('inf'))
        if val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            self.best_epoch = epoch + 1


def build_cnn_lstm_model(input_shape):
    """
    Builds the specified CNN-LSTM hybrid architecture.
    """
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=input_shape),
        tf.keras.layers.Conv1D(
            filters=64,
            kernel_size=3,
            activation='relu',
            padding='same',
            kernel_initializer='glorot_uniform'
        ),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling1D(pool_size=2),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.LSTM(
            units=64,
            return_sequences=False
        ),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(
            32,
            activation='relu',
            kernel_initializer='glorot_uniform'
        ),
        tf.keras.layers.Dense(
            1,
            activation='sigmoid',
            kernel_initializer='glorot_uniform'
        )
    ])

    model.compile(
        loss='binary_crossentropy',
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        metrics=[
            'accuracy',
            tf.keras.metrics.AUC(name='auc'),
            tf.keras.metrics.Precision(name='precision'),
            tf.keras.metrics.Recall(name='recall')
        ]
    )
    return model


def create_sequences_by_vehicle(split_df, feature_cols, target_col='Label', window_size=7):
    """
    Constructs overlapping sliding windows of length window_size grouped by (seed_id, Vehicle ID).
    Pads the beginning of each track by repeating its first observation.
    Target label corresponds to the last observation of the window.
    """
    X, y, meta = [], [], []
    grouped = split_df.groupby(['seed_id', 'Vehicle ID'], sort=False)

    for (sid, vid), group in grouped:
        group_sorted = group.sort_values(by='Timestamp')
        f_vals = group_sorted[feature_cols].values
        l_vals = (group_sorted[target_col] == 'Sybil').astype(int).values
        ts_vals = group_sorted['Timestamp'].values
        ss_vals = group_sorted['Suspicion Score'].values
        tss_vals = group_sorted['Dynamic Threshold (T_ss)'].values
        raw_ss_vals = group_sorted['raw Suspicion Score'].values if 'raw Suspicion Score' in group_sorted.columns else group_sorted['Suspicion Score'].values
        raw_tss_vals = group_sorted['raw Dynamic Threshold (T_ss)'].values if 'raw Dynamic Threshold (T_ss)' in group_sorted.columns else group_sorted['Dynamic Threshold (T_ss)'].values
        prof_vals = group_sorted['gt_attack_profile'].values if 'gt_attack_profile' in group_sorted.columns else ['N/A'] * len(group_sorted)
        dens_vals = group_sorted['density'].values if 'density' in group_sorted.columns else [0] * len(group_sorted)

        pad_len = window_size - 1
        if pad_len > 0:
            f_pad = np.vstack([np.repeat(f_vals[0:1], pad_len, axis=0), f_vals])
            l_pad = np.concatenate([np.repeat(l_vals[0], pad_len), l_vals])
            ts_pad = np.concatenate([np.repeat(ts_vals[0], pad_len), ts_vals])
            ss_pad = np.concatenate([np.repeat(ss_vals[0], pad_len), ss_vals])
            tss_pad = np.concatenate([np.repeat(tss_vals[0], pad_len), tss_vals])
            raw_ss_pad = np.concatenate([np.repeat(raw_ss_vals[0], pad_len), raw_ss_vals])
            raw_tss_pad = np.concatenate([np.repeat(raw_tss_vals[0], pad_len), raw_tss_vals])
            prof_pad = np.concatenate([np.repeat(prof_vals[0], pad_len), prof_vals])
            dens_pad = np.concatenate([np.repeat(dens_vals[0], pad_len), dens_vals])
        else:
            f_pad = f_vals
            l_pad = l_vals
            ts_pad = ts_vals
            ss_pad = ss_vals
            tss_pad = tss_vals
            raw_ss_pad = raw_ss_vals
            raw_tss_pad = raw_tss_vals
            prof_pad = prof_vals
            dens_pad = dens_vals

        for i in range(len(group_sorted)):
            X.append(f_pad[i : i + window_size])
            y.append(l_pad[i + window_size - 1])
            meta.append((
                sid,
                vid,
                ts_pad[i + window_size - 1],
                raw_ss_pad[i + window_size - 1],
                raw_tss_pad[i + window_size - 1],
                ss_pad[i + window_size - 1],
                tss_pad[i + window_size - 1],
                prof_pad[i + window_size - 1],
                dens_pad[i + window_size - 1]
            ))

    meta_df = pd.DataFrame(meta, columns=[
        'seed_id', 'Vehicle ID', 'Timestamp', 'raw Suspicion Score', 'raw Dynamic Threshold (T_ss)',
        'standardised Suspicion Score', 'standardised Dynamic Threshold (T_ss)',
        'gt_attack_profile', 'density'
    ])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32), meta_df


def main():
    print("\n" + "=" * 70)
    print("=== STARTING CNN-LSTM CLASSIFICATION & BLACKLISTING ===")
    print("=" * 70)

    # 1. Determine dataset path
    dataset_arg = sys.argv[1] if len(sys.argv) > 1 else 'balanced_dataset_80k/vanet_dataset_80k.csv'
    if os.path.isdir(dataset_arg):
        canon_path = os.path.join(dataset_arg, 'vanet_dataset_80k.csv')
        side_path = os.path.join(dataset_arg, 'vanet_dataset_80k_sidecar.csv')
    elif dataset_arg.endswith('.csv'):
        canon_path = dataset_arg
        side_path = dataset_arg.replace('.csv', '_sidecar.csv')
        if not os.path.exists(side_path):
            side_path = os.path.join(os.path.dirname(dataset_arg), 'vanet_dataset_80k_sidecar.csv')
    else:
        canon_path = 'balanced_dataset_80k/vanet_dataset_80k.csv'
        side_path = 'balanced_dataset_80k/vanet_dataset_80k_sidecar.csv'

    if not os.path.exists(canon_path):
        # Fallback to vanet_dataset.csv in current dir
        if os.path.exists('vanet_dataset.csv'):
            canon_path = 'vanet_dataset.csv'
            side_path = None
        else:
            print(f"ERROR: Dataset file not found at {canon_path}")
            sys.exit(1)

    print(f"Loading canonical dataset from {canon_path}...")
    df_canon = pd.read_csv(canon_path)

    # Map column names if raw simulator columns are present
    col_map = {
        'pseudonym_id': 'Vehicle ID', 'timestamp': 'Timestamp', 'x': 'X Position', 'y': 'Y Position',
        'speed': 'Speed', 'acceleration': 'Acceleration', 'heading': 'Direction', 'lane_id': 'Lane ID',
        'neighbor_count': 'Neighbor Count', 'dist_to_rsu': 'Distance to RSU', 'rsu_id': 'Associated RSU ID',
        'vdf_solve_time': 'VDF Solve Time (T_a)', 'vdf_expected_time': 'Expected VDF Time (T_e)',
        'rssi': 'RSSI', 'pdr': 'Packet Delivery Ratio', 'e2e_delay': 'End-to-End Delay',
        'vdf_score': 'VDF Score', 'spatial_score': 'Spatial Score', 'temporal_score': 'Temporal Score',
        'history_score': 'History Score', 'w_vdf': 'Dynamic Weight (alpha)', 'w_spatial': 'Dynamic Weight (beta)',
        'w_temporal': 'Dynamic Weight (gamma)', 'w_history': 'Dynamic Weight (delta)',
        'suspicion_score': 'Suspicion Score', 't_ss': 'Dynamic Threshold (T_ss)', 'label': 'Label',
        'RSSI/Signal Strength': 'RSSI', 'Dynamic Weight α': 'Dynamic Weight (alpha)',
        'Dynamic Weight β': 'Dynamic Weight (beta)', 'Dynamic Weight γ': 'Dynamic Weight (gamma)',
        'Dynamic Weight δ': 'Dynamic Weight (delta)'
    }
    df_canon = df_canon.rename(columns={k: v for k, v in col_map.items() if k in df_canon.columns})

    # Merge sidecar if available
    df = df_canon.copy()
    if side_path and os.path.exists(side_path):
        print(f"Loading sidecar metadata from {side_path}...")
        df_side = pd.read_csv(side_path)
        for col in ['seed_id', 'gt_vehicle_uid', 'gt_attack_profile', 'density']:
            if col in df_side.columns and col not in df.columns:
                df[col] = df_side[col]
    else:
        # Defaults if sidecar is not present
        if 'seed_id' not in df.columns:
            df['seed_id'] = df['run_id'] if 'run_id' in df.columns else 0
        if 'gt_vehicle_uid' not in df.columns:
            df['gt_vehicle_uid'] = df['gt_vehicle_id'] if 'gt_vehicle_id' in df.columns else df['Vehicle ID']
        if 'gt_attack_profile' not in df.columns:
            df['gt_attack_profile'] = 'Unknown'
        if 'density' not in df.columns:
            df['density'] = 50

    print(f"Loaded dataset: {len(df)} rows, {df.shape[1]} columns.")

    # 2. Stratified 70/15/15 Vehicle-Level Split
    phys_df = df[['seed_id', 'gt_vehicle_uid', 'Label']].drop_duplicates(subset=['seed_id', 'gt_vehicle_uid'])
    print(f"Identified {len(phys_df)} physical vehicles ({dict(phys_df['Label'].value_counts())})")

    rng = np.random.default_rng(42)
    gen_v = phys_df[phys_df['Label'] == 'Genuine'][['seed_id', 'gt_vehicle_uid']].values
    syb_v = phys_df[phys_df['Label'] == 'Sybil'][['seed_id', 'gt_vehicle_uid']].values
    rng.shuffle(gen_v)
    rng.shuffle(syb_v)

    n_g, n_s = len(gen_v), len(syb_v)
    tr_g, va_g, te_g = gen_v[:int(0.70 * n_g)], gen_v[int(0.70 * n_g):int(0.85 * n_g)], gen_v[int(0.85 * n_g):]
    tr_s, va_s, te_s = syb_v[:int(0.70 * n_s)], syb_v[int(0.70 * n_s):int(0.85 * n_s)], syb_v[int(0.85 * n_s):]

    train_vids = set((int(s), v) for s, v in np.vstack([tr_g, tr_s]))
    val_vids = set((int(s), v) for s, v in np.vstack([va_g, va_s]))
    test_vids = set((int(s), v) for s, v in np.vstack([te_g, te_s]))

    veh_keys = list(zip(df['seed_id'].astype(int), df['gt_vehicle_uid']))
    train_df = df[[k in train_vids for k in veh_keys]].copy()
    val_df = df[[k in val_vids for k in veh_keys]].copy()
    test_df = df[[k in test_vids for k in veh_keys]].copy()

    print(f"\nDisjoint Stratified Splits by Physical Vehicle:")
    print(f"  Train: {len(train_vids)} vehicles, {len(train_df)} rows (Genuine: {(train_df['Label']=='Genuine').sum()}, Sybil: {(train_df['Label']=='Sybil').sum()})")
    print(f"  Val:   {len(val_vids)} vehicles, {len(val_df)} rows (Genuine: {(val_df['Label']=='Genuine').sum()}, Sybil: {(val_df['Label']=='Sybil').sum()})")
    print(f"  Test:  {len(test_vids)} vehicles, {len(test_df)} rows (Genuine: {(test_df['Label']=='Genuine').sum()}, Sybil: {(test_df['Label']=='Sybil').sum()})")

    # 3. Missing T_a Imputation Rule:
    # Median is computed strictly on the training split. A missing indicator feature T_a_missing is added.
    med_ta = train_df['VDF Solve Time (T_a)'].median()
    print(f"\nMissing T_a Imputation Rule: Imputed with Training Split Median ({med_ta:.4f}) + Added 'T_a_missing' Feature")

    for d in [train_df, val_df, test_df]:
        d['T_a_missing'] = d['VDF Solve Time (T_a)'].isna().astype(float)
        d['VDF Solve Time (T_a)'] = d['VDF Solve Time (T_a)'].fillna(med_ta)
        rad = np.radians(d['Direction'].astype(float))
        d['Direction_sin'] = np.sin(rad)
        d['Direction_cos'] = np.cos(rad)

    # 4. Lane ID Label Encoding using Training Categories Only
    lane_map = {lane: idx + 1 for idx, lane in enumerate(train_df['Lane ID'].unique())}
    print(f"Lane ID Encoding: {len(lane_map)} categories fit on Train split only (unseen mapped to 0)")
    for d in [train_df, val_df, test_df]:
        d['Lane ID'] = d['Lane ID'].map(lane_map).fillna(0).astype(int)

    # 5. Define Feature Set (23 project features expanded with sin/cos and missing indicator)
    # Excludes Label, Vehicle ID, and Timestamp as inputs
    feature_cols = [
        'X Position', 'Y Position', 'Speed', 'Acceleration',
        'Direction_sin', 'Direction_cos', 'Lane ID', 'Neighbor Count', 'Distance to RSU',
        'VDF Solve Time (T_a)', 'T_a_missing', 'Expected VDF Time (T_e)', 'RSSI',
        'Packet Delivery Ratio', 'End-to-End Delay',
        'VDF Score', 'Spatial Score', 'Temporal Score', 'History Score',
        'Dynamic Weight (alpha)', 'Dynamic Weight (beta)', 'Dynamic Weight (gamma)', 'Dynamic Weight (delta)',
        'Suspicion Score', 'Dynamic Threshold (T_ss)'
    ]
    target_col = 'Label'
    print(f"\nModel Input Feature Vector ({len(feature_cols)} dimensions): {feature_cols}")

    # 6. Fit StandardScaler on Training Split Only
    # Preserve raw Suspicion Score and raw Dynamic Threshold (T_ss) before scaling
    for d in [train_df, val_df, test_df]:
        d['raw Suspicion Score'] = d['Suspicion Score'].astype(float)
        d['raw Dynamic Threshold (T_ss)'] = d['Dynamic Threshold (T_ss)'].astype(float)

    scaler = StandardScaler()
    train_df[feature_cols] = scaler.fit_transform(train_df[feature_cols])
    val_df[feature_cols] = scaler.transform(val_df[feature_cols])
    test_df[feature_cols] = scaler.transform(test_df[feature_cols])

    joblib.dump(scaler, 'scaler.joblib')
    print("Saved fitted StandardScaler to scaler.joblib")

    # 7. Construct Sliding Windows (W=7) Grouped by (seed_id, pseudonym_id)
    window_size = 7
    print(f"\nBuilding Sliding Windows (W={window_size}) grouped by (seed_id, pseudonym_id)...")
    X_train, y_train, m_train = create_sequences_by_vehicle(train_df, feature_cols, target_col, window_size)
    X_val, y_val, m_val = create_sequences_by_vehicle(val_df, feature_cols, target_col, window_size)
    X_test, y_test, m_test = create_sequences_by_vehicle(test_df, feature_cols, target_col, window_size)

    print(f"  Train Windows: {X_train.shape}, Sybil: {y_train.sum()} ({y_train.mean():.1%})")
    print(f"  Val Windows:   {X_val.shape}, Sybil: {y_val.sum()} ({y_val.mean():.1%})")
    print(f"  Test Windows:  {X_test.shape}, Sybil: {y_test.sum()} ({y_test.mean():.1%})")

    # 8. Build CNN-LSTM Architecture
    model = build_cnn_lstm_model(input_shape=(window_size, len(feature_cols)))
    model.summary()

    best_tracker = BestEpochTracker()
    epoch_checkpointer = EpochCheckpointCallback(check_epochs=[30, 50, 70, 90, 100])

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5),
        tf.keras.callbacks.ModelCheckpoint(filepath='checkpoint_best.keras', monitor='val_loss', save_best_only=True),
        best_tracker,
        epoch_checkpointer
    ]

    cw = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
    cw_dict = {int(i): float(cw[i]) for i in range(len(cw))}
    print(f"\nClass weights (balanced): {cw_dict}")

    print("\nStarting model training...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=100,
        batch_size=256,
        class_weight=cw_dict,
        callbacks=callbacks,
        verbose=1
    )
    epochs_run = len(history.epoch)
    print(f"Training completed in {epochs_run} epochs.")

    # 9. Validation Threshold Tuning with F-beta (beta=1.5)
    print("\n" + "=" * 70)
    print("THRESHOLD OPTIMIZATION ON VALIDATION SPLIT (F-beta, beta=1.5)")
    print("=" * 70)
    val_preds = model.predict(X_val, verbose=0).flatten()

    BETA = 1.5
    best_threshold = 0.5
    best_val_fbeta = 0.0
    for t in np.arange(0.05, 0.96, 0.01):
        fb = fbeta_score(y_val, (val_preds >= t).astype(int), beta=BETA, zero_division=0)
        if fb > best_val_fbeta:
            best_val_fbeta = fb
            best_threshold = float(t)

    print(f"Optimal Validation Threshold: T* = {best_threshold:.2f} (Val F_{BETA:.1f} = {best_val_fbeta:.4f})")

    # 10. Test Split Evaluation at Tuned Threshold T*
    print("\n" + "=" * 70)
    print(f"TEST SPLIT EVALUATION (Fixed Threshold T* = {best_threshold:.2f})")
    print("=" * 70)
    test_preds = model.predict(X_test, verbose=0).flatten()
    bin_test_preds = (test_preds >= best_threshold).astype(int)

    test_acc = accuracy_score(y_test, bin_test_preds)
    test_prec = precision_score(y_test, bin_test_preds, zero_division=0)
    test_rec = recall_score(y_test, bin_test_preds, zero_division=0)
    test_f1 = f1_score(y_test, bin_test_preds, zero_division=0)
    test_auc = roc_auc_score(y_test, test_preds)
    test_prauc = average_precision_score(y_test, test_preds)
    cm = confusion_matrix(y_test, bin_test_preds)

    print(f"CNN-LSTM Test Accuracy:  {test_acc * 100.0:.2f}% ({test_acc:.4f})")
    print(f"CNN-LSTM Test Precision: {test_prec * 100.0:.2f}% ({test_prec:.4f})")
    print(f"CNN-LSTM Test Recall:    {test_rec * 100.0:.2f}% ({test_rec:.4f})")
    print(f"CNN-LSTM Test F1-Score:  {test_f1 * 100.0:.2f}% ({test_f1:.4f})")
    print(f"CNN-LSTM Test ROC-AUC:   {test_auc:.4f}")
    print(f"CNN-LSTM Test PR-AUC:    {test_prauc:.4f}")
    print(f"Test Confusion Matrix:\n{cm}")

    # 11. Layer-1-Only Baseline on the Exact Same Test Windows (Computed on Raw Values)
    l1_test_preds = (m_test['raw Suspicion Score'].values > m_test['raw Dynamic Threshold (T_ss)'].values).astype(int)
    l1_acc = accuracy_score(y_test, l1_test_preds)
    l1_prec = precision_score(y_test, l1_test_preds, zero_division=0)
    l1_rec = recall_score(y_test, l1_test_preds, zero_division=0)
    l1_f1 = f1_score(y_test, l1_test_preds, zero_division=0)
    l1_auc = roc_auc_score(y_test, m_test['raw Suspicion Score'].values)
    l1_prauc = average_precision_score(y_test, m_test['raw Suspicion Score'].values)

    print("\n" + "=" * 70)
    print("LAYER-1 ONLY BASELINE (Suspicion Score > T_ss on Same Test Windows)")
    print("=" * 70)
    print(f"Layer-1 Test Accuracy:  {l1_acc * 100.0:.2f}% ({l1_acc:.4f})")
    print(f"Layer-1 Test Precision: {l1_prec * 100.0:.2f}% ({l1_prec:.4f})")
    print(f"Layer-1 Test Recall:    {l1_rec * 100.0:.2f}% ({l1_rec:.4f})")
    print(f"Layer-1 Test F1-Score:  {l1_f1 * 100.0:.2f}% ({l1_f1:.4f})")
    print(f"Layer-1 Test ROC-AUC:   {l1_auc:.4f}")
    print(f"Layer-1 Test PR-AUC:    {l1_prauc:.4f}")

    # 12. Per-Attack-Profile Recall Table
    print("\n" + "=" * 70)
    print("PER-ATTACK-PROFILE RECALL ON TEST WINDOWS")
    print("=" * 70)
    syb_mask = (y_test == 1)
    test_syb_profs = m_test.loc[syb_mask, 'gt_attack_profile'].values
    test_syb_preds = bin_test_preds[syb_mask]

    prof_report = []
    for prof in sorted(np.unique(test_syb_profs)):
        p_mask = (test_syb_profs == prof)
        tot = int(p_mask.sum())
        det = int((test_syb_preds[p_mask] == 1).sum())
        rec = (det / tot) * 100.0 if tot > 0 else 0.0
        prof_report.append({
            'Attack Profile': prof,
            'Total Windows': tot,
            'Detected Sybil': det,
            'Recall (%)': round(rec, 2)
        })
    df_prof = pd.DataFrame(prof_report)
    print(df_prof.to_string(index=False))

    # 13. Per-Density Performance Table (N = 50 to 300)
    print("\n" + "=" * 70)
    print("PER-DENSITY PERFORMANCE TABLE (N = 50 to 300)")
    print("=" * 70)
    dens_report = []
    for dens in sorted(m_test['density'].unique()):
        d_mask = (m_test['density'].values == dens)
        y_d = y_test[d_mask]
        p_d = bin_test_preds[d_mask]
        tot = len(y_d)
        acc_d = accuracy_score(y_d, p_d) * 100.0
        prec_d = precision_score(y_d, p_d, zero_division=0) * 100.0
        rec_d = recall_score(y_d, p_d, zero_division=0) * 100.0
        f1_d = f1_score(y_d, p_d, zero_division=0) * 100.0
        dens_report.append({
            'Density (N)': dens,
            'Windows': tot,
            'Accuracy (%)': round(acc_d, 2),
            'Precision (%)': round(prec_d, 2),
            'Recall (%)': round(rec_d, 2),
            'F1-Score (%)': round(f1_d, 2)
        })
    df_dens = pd.DataFrame(dens_report)
    print(df_dens.to_string(index=False))

    # 14. Save Test Predictions CSV
    preds_df = pd.DataFrame({
        'seed_id': m_test['seed_id'],
        'Vehicle ID': m_test['Vehicle ID'],
        'Timestamp': m_test['Timestamp'],
        'Actual Label': y_test,
        'Prediction Probability': test_preds,
        'Predicted Label': bin_test_preds,
        'raw Suspicion Score': m_test['raw Suspicion Score'],
        'raw Dynamic Threshold (T_ss)': m_test['raw Dynamic Threshold (T_ss)'],
        'standardised Suspicion Score': m_test['standardised Suspicion Score'],
        'standardised Dynamic Threshold (T_ss)': m_test['standardised Dynamic Threshold (T_ss)'],
        'Layer 1 Predicted': l1_test_preds,
        'gt_attack_profile': m_test['gt_attack_profile'],
        'density': m_test['density']
    })
    preds_df.to_csv('test_predictions.csv', index=False)
    print("\nSaved test set predictions to test_predictions.csv")

    # 15. Build Blacklist Table from CNN-LSTM Output
    ca_registry_map = {}
    for ca_path in ['ca_registry.csv', 'examples/veins/ca_registry.csv']:
        if os.path.exists(ca_path):
            try:
                ca_df = pd.read_csv(ca_path)
                for _, row in ca_df.iterrows():
                    ca_registry_map[str(row['Vehicle ID'])] = (str(row['Public Key']), str(row['Certificate ID']))
                print(f"Loaded CA Registry from {ca_path} ({len(ca_registry_map)} entries)")
            except Exception as e:
                print(f"Warning reading {ca_path}: {e}")

    # Build per-vehicle maximum Sybil probability
    veh_test_groups = preds_df.groupby(['seed_id', 'Vehicle ID'])
    blacklist_rows = []

    for (sid, vid), group in veh_test_groups:
        max_idx = group['Prediction Probability'].idxmax()
        max_row = group.loc[max_idx]
        max_prob = float(max_row['Prediction Probability'])

        if max_prob >= best_threshold:
            pub_key, cert_id = ca_registry_map.get(str(vid), ('04' + f'{hash(vid)&0xffffffffffffffff:016x}', f'CERT_{vid}'))
            blacklist_rows.append({
                'Vehicle ID': vid,
                'Public Key': pub_key,
                'Certificate ID': cert_id,
                'Detection Time': max_row['Timestamp'],
                'Fog Node ID': 'fogNode[0]',
                'Detection Probability': f"{max_prob:.6f}",
                'Reason for Blacklisting': f"Sybil probability {max_prob:.4f} >= threshold T={best_threshold:.2f}"
            })

    blacklist_df = pd.DataFrame(blacklist_rows)
    blacklist_df.to_csv('blacklist_table.csv', index=False)
    os.makedirs('examples/veins', exist_ok=True)
    blacklist_df.to_csv('examples/veins/blacklist_table.csv', index=False)
    print(f"Saved blacklist table to blacklist_table.csv and examples/veins/blacklist_table.csv ({len(blacklist_df)} entries).")

    # Save model and trust scores
    model_save_path = 'cnn_lstm_model.keras'
    model.save(model_save_path)
    print(f"Saved trained Keras model to {model_save_path}")

    # Generate trust_scores.csv for DQN routing environment
    # TrustScore = 1.0 - Sybil Probability
    all_trust_rows = []
    # Compute on the full dataset for DQN environment lookup
    print("Computing trust scores for DQN environment...")
    # Scale df features for trust evaluation
    df_eval = df.copy()
    med_ta_full = df_eval['VDF Solve Time (T_a)'].median()
    df_eval['T_a_missing'] = df_eval['VDF Solve Time (T_a)'].isna().astype(float)
    df_eval['VDF Solve Time (T_a)'] = df_eval['VDF Solve Time (T_a)'].fillna(med_ta_full)
    rad_full = np.radians(df_eval['Direction'].astype(float))
    df_eval['Direction_sin'] = np.sin(rad_full)
    df_eval['Direction_cos'] = np.cos(rad_full)
    df_eval['Lane ID'] = df_eval['Lane ID'].map(lane_map).fillna(0).astype(int)
    df_eval[feature_cols] = scaler.transform(df_eval[feature_cols])

    X_all, _, m_all = create_sequences_by_vehicle(df_eval, feature_cols, target_col, window_size)
    all_probs = model.predict(X_all, batch_size=512, verbose=0).flatten()
    m_all['TrustScore'] = np.clip(1.0 - all_probs, 0.0, 1.0)
    trust_df = m_all[['Vehicle ID', 'Timestamp', 'TrustScore']]
    trust_df.to_csv('trust_scores.csv', index=False)
    print(f"Saved trust scores to trust_scores.csv ({len(trust_df)} rows)")

    # 16. Write Full Markdown Summary
    summary_md = f"""# CNN-LSTM Sybil Detection Training Results Summary

## Dataset & Split Configuration
- **Canonical Dataset**: `{canon_path}` ({len(df)} rows)
- **Train Split**: {len(train_vids)} physical vehicles ({len(train_df)} rows, {X_train.shape[0]} windows)
- **Validation Split**: {len(val_vids)} physical vehicles ({len(val_df)} rows, {X_val.shape[0]} windows)
- **Test Split**: {len(test_vids)} physical vehicles ({len(test_df)} rows, {X_test.shape[0]} windows)
- **Imputation**: Training median $T_a = {med_ta:.4f}$ with binary indicator feature `T_a_missing`
- **Encoding**: Lane ID ({len(lane_map)} train categories), Direction ($\sin, \cos$)
- **Input Dimension**: {len(feature_cols)} features, window length $W = {window_size}$

## Training Parameters & Optimization
- **Epochs Run**: {epochs_run} (Early stopping on validation loss)
- **Tuned Validation Threshold**: $T^* = {best_threshold:.2f}$ (optimized for $F_{{1.5}}$ on validation split: {best_val_fbeta:.4f})

## Test Split Performance Metrics
| Metric | Layer-1 Baseline (Suspicion Score > $T_{{ss}}$) | CNN-LSTM Hybrid ($T^* = {best_threshold:.2f}$) | Paper Baseline |
|---|---|---|---|
| **Accuracy** | {l1_acc * 100.0:.2f}% | **{test_acc * 100.0:.2f}%** | 82.1% |
| **Precision** | {l1_prec * 100.0:.2f}% | **{test_prec * 100.0:.2f}%** | — |
| **Recall** | {l1_rec * 100.0:.2f}% | **{test_rec * 100.0:.2f}%** | — |
| **F1-Score** | {l1_f1 * 100.0:.2f}% | **{test_f1 * 100.0:.2f}%** | 69.3% |
| **ROC-AUC** | {l1_auc:.4f} | **{test_auc:.4f}** | — |
| **PR-AUC** | {l1_prauc:.4f} | **{test_prauc:.4f}** | — |

### Test Confusion Matrix
```
[[{cm[0][0]:5d} {cm[0][1]:5d}]
 [{cm[1][0]:5d} {cm[1][1]:5d}]]
```
*(Row 0: Genuine, Row 1: Sybil; Col 0: Pred Genuine, Col 1: Pred Sybil)*

## Per-Attack-Profile Recall Table
| Attack Profile | Total Test Windows | Detected Sybil | Recall (%) |
|---|---|---|---|
"""
    for _, r in df_prof.iterrows():
        summary_md += f"| {r['Attack Profile']} | {r['Total Windows']} | {r['Detected Sybil']} | {r['Recall (%)']:.2f}% |\n"

    summary_md += """
## Per-Density Performance Table (N = 50 to 300)
| Density (N) | Windows | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) |
|---|---|---|---|---|---|
"""
    for _, r in df_dens.iterrows():
        summary_md += f"| {r['Density (N)']} | {r['Windows']} | {r['Accuracy (%)']:.2f}% | {r['Precision (%)']:.2f}% | {r['Recall (%)']:.2f}% | {r['F1-Score (%)']:.2f}% |\n"

    summary_md += f"""
## Blacklist Output Summary
- **Blacklisted Vehicle Entities**: {len(blacklist_df)}
- **Output Files**: `blacklist_table.csv`, `examples/veins/blacklist_table.csv`
- **Trained Model**: `cnn_lstm_model.keras`
- **Fitted Scaler**: `scaler.joblib`
"""

    with open('training_results.md', 'w', encoding='utf-8') as f:
        f.write(summary_md)
    print("\nWrote summary report to training_results.md")

    print("\n" + "=" * 70)
    print("=== CNN-LSTM CLASSIFICATION & BLACKLISTING COMPLETE ===")
    print("=" * 70)


if __name__ == '__main__':
    main()
