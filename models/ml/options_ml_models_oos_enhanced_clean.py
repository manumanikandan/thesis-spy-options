"""
Options ML Models with Out-of-Sample Testing - XGBoost & Random Forest
Uses full options dataset with proper time-series cross-validation
"""

import pandas as pd
import numpy as np
import os
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import r2_score, mean_squared_error, accuracy_score, roc_auc_score
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

class OptionsMLModelsOOS:
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.feature_columns = None
        self.min_slice_size = 45  # Minimum dates per slice for stable metrics
        
    def load_options_data(self):
        """Load the full options dataset with memory-efficient approach"""
        print("Loading options dataset with memory-efficient approach...")
        
        try:
            # Essential columns (removed unused categoricals/IDs for memory efficiency)
            essential_cols = [
                'Snapshot_Date', 'Expiration', 'Strike',
                'Implied Volatility_Call', 'Implied Volatility_Put',
                'Delta_Call', 'Delta_Put', 'Gamma_Call', 'Gamma_Put',
                'Vega_Call', 'Vega_Put', 'Theta_Call', 'Theta_Put',
                'Call_Price', 'Put_Price', 'Underlying_Price', 'Moneyness', 'Log_Moneyness',
                'Time_to_Expiration_Days', 'Time_Sqrt', 'Call_Spread_Ratio', 'Put_Spread_Ratio',
                'VIX_Level', 'VIX_Change_1d', 'VIX_Change_5d', 'VIX_MA_5d', 'VIX_MA_21d',
                'VIX_Percentile_21d',
                # VIX–IV links (one ratio + one diff)
                'VIX_IV_Ratio', 'VIX_IV_Diff',
                # Surface/term (normalized pref)
                'IV_Surface_ATM', 'IV_Surface_Skew_Normalized', 'IV_Surface_Curvature',
                'IV_Surface_Level', 'IV_Surface_Std', 'IV_Surface_Width_Normalized',
                'IV_Surface_Kurtosis', 'IV_Surface_Skewness',
                'IV_Term_Slope_Normalized', 'IV_Short_Term', 'IV_Long_Term',
                # Optional engineered
                'IV_Moneyness_Time', 'Moneyness_Vol_Interaction', 'Delta_Gamma_Product',
                'Vega_Theta_Ratio', 'IV_Rank', 'Distance_ATM',
                # Diagnostics (not features)
                'VIX_Regime', 'Expiry_Bucket',
                # Targets
                'SPY_Vol_1d', 'SPY_Vol_5d', 'SPY_Vol_21d',
                'SPY_Var_1d', 'SPY_Var_5d', 'SPY_Var_21d',
                'SPY_Return_1d', 'SPY_Return_5d',
                'SPY_Direction_1d', 'SPY_Direction_5d'
            ]
            
            # Load only essential columns
            print(f"Loading {len(essential_cols)} essential columns...")
            df = pd.read_parquet('options_ml_dataset_with_volatility_surface.parquet', 
                               columns=essential_cols)
            
            # Ensure Snapshot_Date is datetime
            df['Snapshot_Date'] = pd.to_datetime(df['Snapshot_Date'])
            
            print(f"Loaded {len(df):,} records with {len(df.columns)} columns")
            print(f"Date range: {df['Snapshot_Date'].min()} to {df['Snapshot_Date'].max()}")
            print(f"Unique dates: {df['Snapshot_Date'].nunique()}")
            
            # Downcast data types for memory efficiency
            print("Downcasting data types for memory efficiency...")
            for col in df.select_dtypes(include=['float64']).columns:
                df[col] = pd.to_numeric(df[col], downcast='float')
            for col in df.select_dtypes(include=['int64']).columns:
                df[col] = pd.to_numeric(df[col], downcast='integer')
            
            print(f"Memory usage after downcasting: {df.memory_usage(deep=True).sum() / 1024**2:.1f} MB")
            
            return df
            
        except MemoryError:
            print("❌ Memory error loading full dataset. Trying with sample...")
            # Fallback: load a sample
            df = pd.read_parquet('options_ml_dataset_with_volatility_surface.parquet', 
                               columns=essential_cols)
            df = df.sample(frac=0.1, random_state=42)  # 10% sample
            df['Snapshot_Date'] = pd.to_datetime(df['Snapshot_Date'])
            print(f"Loaded sample: {len(df):,} records")
            return df
    
    def get_feature_columns(self, df):
        base_numeric = [
            'Implied Volatility_Call', 'Implied Volatility_Put',
            'Delta_Call', 'Delta_Put', 'Gamma_Call', 'Gamma_Put',
            'Vega_Call', 'Vega_Put', 'Theta_Call', 'Theta_Put',
            'Call_Price', 'Put_Price', 'Underlying_Price',
            'Moneyness', 'Log_Moneyness', 'Time_to_Expiration_Days', 'Time_Sqrt',
            'Call_Spread_Ratio', 'Put_Spread_Ratio',
            'VIX_Level', 'VIX_Change_1d', 'VIX_Change_5d', 'VIX_MA_5d', 'VIX_MA_21d',
            'VIX_Percentile_21d', 'VIX_IV_Ratio', 'VIX_IV_Diff',
            'IV_Surface_ATM', 'IV_Surface_Skew_Normalized', 'IV_Surface_Curvature',
            'IV_Surface_Level', 'IV_Surface_Std', 'IV_Surface_Width_Normalized',
            'IV_Surface_Kurtosis', 'IV_Surface_Skewness',
            'IV_Term_Slope_Normalized', 'IV_Short_Term', 'IV_Long_Term',
            'Distance_ATM', 'IV_Moneyness_Time', 'Moneyness_Vol_Interaction',
            'Delta_Gamma_Product', 'Vega_Theta_Ratio', 'IV_Rank'
        ]
        base_numeric = [c for c in base_numeric if c in df.columns]

        cat_specs = {
            'VIX_Regime': ['Low', 'Medium', 'High', 'Extreme'],
            'Expiry_Bucket': ['1d', '1w', '2w', '1m', '3m', '6m', '1y'],
            'Moneyness_Bucket': ['OTM', 'ATM', 'ITM'],  # we'll derive from Moneyness per fold
        }
        key_numeric = [c for c in [
            'VIX_Level', 'IV_Surface_Level', 'IV_Term_Slope_Normalized',
            'IV_Surface_Skew_Normalized', 'Implied Volatility_Call'
        ] if c in df.columns]

        return base_numeric, cat_specs, key_numeric

    def _build_X(self, df_small, base_numeric, cat_specs, key_numeric):
        """Build design matrix on a small frame"""
        from pandas.api.types import CategoricalDtype
        
        # work on a clean, aligned index
        df_small = df_small.copy().reset_index(drop=True)

        # derive moneyness bucket on the slice
        if 'Moneyness' in df_small.columns and 'Moneyness_Bucket' not in df_small.columns:
            df_small['Moneyness_Bucket'] = pd.cut(
                df_small['Moneyness'], bins=[0, 0.95, 1.05, np.inf], labels=['OTM', 'ATM', 'ITM']
            )

        # base numerics
        X = df_small[[c for c in base_numeric if c in df_small.columns]].astype(np.float32).reset_index(drop=True)

        # one-hots with the SAME index as df_small
        for col, cats in cat_specs.items():
            if col in df_small.columns:
                cat_type = CategoricalDtype(categories=cats, ordered=False)
                s = df_small[col].astype(cat_type)               # <-- preserves index
                d = pd.get_dummies(s, prefix=col, dtype=np.uint8)
                X = pd.concat([X, d.reset_index(drop=True)], axis=1)

        # interactions (safe: same index, same rows)
        cat_cols = [c for c in X.columns if c.startswith(('VIX_Regime_', 'Expiry_Bucket_', 'Moneyness_Bucket_'))]
        for num in key_numeric:
            if num in X.columns:
                for cat in cat_cols:
                    X[f'{cat}__x__{num}'] = X[cat].astype(np.float32) * X[num].astype(np.float32)

        # sanity guard
        assert len(X) == len(df_small), f"Design matrix row mismatch: {len(X)} vs {len(df_small)}"
        return X

    
    def _qlike(self, v_true, v_pred, eps=1e-12):
        """QLIKE loss function for variance/volatility prediction (textbook form)"""
        v_true = np.clip(v_true, eps, None)
        v_pred = np.clip(v_pred, eps, None)
        r = v_true / v_pred
        return np.mean(r - np.log(r) - 1.0)

    def _non_overlap_mask(self, n, horizon):
        """Create non-overlapping mask for multi-day horizons"""
        if horizon <= 1: 
            return np.ones(n, dtype=bool)
        idx = np.arange(n)
        return (idx % horizon) == (horizon - 1)
    
    def _align_list(self, s_by_date, ref_dates, keep_idx):
        """Helper to align diagnostics lists and prevent misalignment errors"""
        aligned = s_by_date.reindex(ref_dates)
        keep_idx = keep_idx[:len(aligned)]
        idx = np.where(keep_idx)[0]
        return aligned.iloc[idx].tolist()
    
    def _per_date_sample(self, g, k):
        """Helper for configurable per-date sampling (k=None means no cap)"""
        return g if (k is None) else g.sample(min(len(g), k), random_state=42)
    
    def purged_expanding_splits(self, df, n_splits=5, test_frac=0.20, gap_days=21, start_frac=0.20, horizon=1):
        """
        Date-based expanding-window CV with a purge gap - horizon-aware.
        Returns list of (train_mask, test_mask) boolean arrays for df rows.
        """
        dates = np.array(sorted(df['Snapshot_Date'].unique()))
        n_dates = len(dates)
        if n_dates < 200:
            print(f"Too few dates for CV: {n_dates}")
            return []

        # Ensure enough evaluation points per fold: at least ~15 non-overlapping windows
        min_eval = 15
        min_test_days = max(30, horizon * min_eval)
        test_days = max(min_test_days, int(n_dates * test_frac / max(1, n_splits)))
        
        cursor = int(n_dates * start_frac)                         # start testing after 20% of data

        splits = []
        while len(splits) < n_splits:
            test_start = cursor + gap_days
            test_end   = min(test_start + test_days, n_dates)
            if test_end - test_start < min_test_days: 
                break

            # purge gap before test
            train_end = max(0, test_start - gap_days)
            if train_end < 30: 
                break  # not enough train days

            train_dates = set(dates[:train_end])
            test_dates  = set(dates[test_start:test_end])

            train_mask = df['Snapshot_Date'].isin(train_dates).values
            test_mask  = df['Snapshot_Date'].isin(test_dates).values

            # sanity
            if train_mask.sum() > 1000 and test_mask.sum() > 200:
                splits.append((train_mask, test_mask))

            cursor = test_end
            if test_end >= n_dates: 
                break

        print(f"Created {len(splits)} purged expanding splits "
              f"(horizon={horizon}, test_days≈{test_days})")
        return splits
    
    
    def run_cv_evaluation(self, df, target, horizon=1, model_type='rf'):
        """
        Memory-efficient CV that builds features only on small sampled frames.
        """
        # Reset feature schema per target/model
        self.feature_columns = None
        
        # Get feature specifications (no large allocations)
        base_numeric, cat_specs, key_numeric = self.get_feature_columns(df)
        
        # Keep only essential columns to minimize memory
        need = list(set(base_numeric + ['Snapshot_Date', target, 'VIX_Regime', 'Expiry_Bucket', 'Moneyness']) & set(df.columns))
        
        # Add return column for direction filtering
        ret_for_dir = None
        if 'dir' in target.lower():
            ret_for_dir = 'SPY_Return_1d' if horizon == 1 else 'SPY_Return_5d'
            if ret_for_dir in df.columns:
                need = list(set(need + [ret_for_dir]))
        
        df_clean = (df.dropna(subset=[target])[need]
                      .sort_values('Snapshot_Date')
                      .reset_index(drop=True))

        if len(df_clean) < 5000:
            print(f"Insufficient rows for {target}: {len(df_clean)}")
            return None

        splits = self.purged_expanding_splits(df_clean, n_splits=5, test_frac=0.20, gap_days=21, start_frac=0.20, horizon=horizon)
        required = 3
        if len(splits) < required:
            print(f"Insufficient CV splits for {target}: {len(splits)} (need ≥{required})")
            return None

        fold_results = []
        fold_diagnostics = []
        
        for fold, (train_mask, test_mask) in enumerate(splits):
            # Build small train/test frames first
            train_df = df_clean.loc[train_mask, :].copy()
            test_df = df_clean.loc[test_mask, :].copy()

            # Sample per-date (train) - configurable caps
            K_TRAIN_PER_DATE = getattr(self, "_K_TRAIN_PER_DATE", 500 if any(k in target.lower() for k in ['vol','var']) else 200)
            train_df = (train_df.groupby('Snapshot_Date', group_keys=False)
                        .apply(lambda g: self._per_date_sample(g, K_TRAIN_PER_DATE))
                        .reset_index(drop=True))

            # Sample test per-date to reduce memory/compute - configurable caps
            K_TEST_PER_DATE = getattr(self, "_K_TEST_PER_DATE", 400)
            test_df = (test_df.groupby('Snapshot_Date', group_keys=False)
                      .apply(lambda g: self._per_date_sample(g, K_TEST_PER_DATE))
                      .reset_index(drop=True))

            # Filter direction labels for training (ignore near-zero moves)
            if 'dir' in target.lower():
                ret_col = 'SPY_Return_1d' if horizon == 1 else 'SPY_Return_5d'
                if ret_col in train_df.columns:
                    thresh = 0.001  # 10 bps threshold
                    keep = (train_df[ret_col].abs() >= thresh)
                    train_df = train_df.loc[keep].reset_index(drop=True)
                    print(f"  Filtered direction training: {len(train_df):,} rows (threshold={thresh})")

            # Sample weights (unchanged)
            w_train = None
            if 'VIX_Level' in train_df.columns:
                vix = train_df['VIX_Level'].values
                w_train = np.ones(len(train_df), dtype=np.float32)
                w_train[vix > 25] *= 3.0
                w_train[vix > 35] *= 6.0

            # Build design matrices on the SMALL frames
            X_train_df = self._build_X(train_df, base_numeric, cat_specs, key_numeric)
            X_test_df = self._build_X(test_df, base_numeric, cat_specs, key_numeric)

            # Ensure the feature schema can grow across folds
            all_cols = X_train_df.columns.union(X_test_df.columns)
            if not hasattr(self, 'feature_columns') or self.feature_columns is None:
                self.feature_columns = all_cols
            else:
                self.feature_columns = self.feature_columns.union(all_cols)

            # Align columns (test gets any missing columns filled with 0)
            X_train_df = X_train_df.reindex(columns=self.feature_columns, fill_value=0.0)
            X_test_df = X_test_df.reindex(columns=self.feature_columns, fill_value=0.0)

            X_train = X_train_df.to_numpy(dtype=np.float32)
            X_test = X_test_df.to_numpy(dtype=np.float32)
            
            # Log-transform volatility/variance targets (trees love it)
            use_log = ('vol' in target.lower()) or ('var' in target.lower())
            y_train_raw = train_df[target].to_numpy(dtype=np.float32)
            y_test_raw = test_df[target].to_numpy(dtype=np.float32)
            
            if use_log:
                y_train = np.log(np.clip(y_train_raw, 1e-12, None))
                y_test = np.log(np.clip(y_test_raw, 1e-12, None))
                print(f"  Using log transformation for {target}")
            else:
                y_train, y_test = y_train_raw, y_test_raw
            
            # Cast labels to int for classifiers (cleaner)
            spw = None
            if 'dir' in target.lower():
                y_train = y_train.astype(np.int32)
                y_test = y_test.astype(np.int32)
                
                # Calculate class imbalance weight for XGB
                pos = int(y_train.sum())
                neg = int(len(y_train) - pos)
                spw = float(neg / max(pos, 1))

            # Sanity checks
            assert len(X_train_df) == len(train_df) == len(y_train), f"Train shape mismatch: X={len(X_train_df)}, df={len(train_df)}, y={len(y_train)}"
            assert len(X_test_df) == len(test_df) == len(y_test), f"Test shape mismatch: X={len(X_test_df)}, df={len(test_df)}, y={len(y_test)}"

            print(f"  Fold {fold}: {len(X_train):,} train, {len(X_test):,} test rows, {X_train.shape[1]} features")

            # Build fresh model per fold
            max_samples = 0.25
            
            if model_type == 'rf':
                if 'dir' in target.lower():
                    model = RandomForestClassifier(
                        n_estimators=100, max_depth=8, max_features='sqrt',
                        min_samples_split=100, min_samples_leaf=50,
                        bootstrap=True, max_samples=max_samples,
                        class_weight='balanced', n_jobs=-1, random_state=42
                    )
                else:
                    model = RandomForestRegressor(
                        n_estimators=200,    # was 50
                        max_depth=8,         # was 6
                        max_features='sqrt',
                        min_samples_split=100,
                        min_samples_leaf=40, # was 50
                        bootstrap=True, 
                        max_samples=max_samples,
                        n_jobs=-1, random_state=42
                    )
            elif model_type == 'xgb':
                if 'dir' in target.lower():
                    model = xgb.XGBClassifier(
                        objective='binary:logistic',
                        n_estimators=2000,
                        learning_rate=0.03,
                        max_depth=6,
                        min_child_weight=3,        # was 10
                        subsample=0.8,
                        colsample_bytree=0.8,
                        reg_lambda=0.5,            # was 1.0
                        tree_method='hist',
                        eval_metric='auc',         # was logloss
                        random_state=42,
                        n_jobs=-1
                    )
                    if spw is not None:
                        model.set_params(scale_pos_weight=spw)  # set AFTER model exists
                else:
                    model = xgb.XGBRegressor(
                        objective='reg:squarederror',
                        n_estimators=2000, learning_rate=0.05,
                        max_depth=6, min_child_weight=5,
                        subsample=0.8, colsample_bytree=0.8,
                        reg_lambda=1.0, reg_alpha=0.0,
                        tree_method='hist', eval_metric='rmse',
                        random_state=42, n_jobs=-1
                    )
            else:
                raise ValueError(f"Unknown model_type: {model_type}")

            # Filter non-finite values
            train_ok = np.isfinite(X_train).all(axis=1) & np.isfinite(y_train)
            test_ok = np.isfinite(X_test).all(axis=1) & np.isfinite(y_test)
            X_train, y_train = X_train[train_ok], y_train[train_ok]
            X_test, y_test = X_test[test_ok], y_test[test_ok]
            
            if w_train is not None:
                w_train = w_train[train_ok]
            
            if len(X_train) < 100 or len(X_test) < 10:
                continue

            # Report class balance for direction targets
            if 'dir' in target.lower():
                pos_rate = y_train.mean()
                print(f"  Class balance: {pos_rate:.3f} positive (fold {fold})")

            # Initialize threshold
            best_thresh = 0.5  # default

            # Fit
            if isinstance(model, (RandomForestRegressor, RandomForestClassifier)):
                model.fit(X_train, y_train, sample_weight=w_train)
            elif isinstance(model, (xgb.XGBRegressor, xgb.XGBClassifier)):
                # XGBoost with early stopping
                n_val = max(100, len(X_train) // 5)
                X_train_fit, X_val = X_train[:-n_val], X_train[-n_val:]
                y_train_fit, y_val = y_train[:-n_val], y_train[-n_val:]
                
                early_rounds = 200  # Less trigger-happy
                if w_train is not None:
                    w_train_fit = w_train[:-n_val]
                    model.fit(X_train_fit, y_train_fit, 
                             eval_set=[(X_val, y_val)], 
                             sample_weight=w_train_fit,
                             early_stopping_rounds=early_rounds, verbose=False)
                else:
                    model.fit(X_train_fit, y_train_fit, 
                             eval_set=[(X_val, y_val)], 
                             early_stopping_rounds=early_rounds, verbose=False)
                
                if hasattr(model, 'best_iteration'):
                    print(f"  XGBoost early stopping: best iteration {model.best_iteration}/{model.n_estimators}")
                
                # Threshold calibration only for XGB classifier (where X_val exists)
                if 'dir' in target.lower() and isinstance(model, xgb.XGBClassifier):
                    try:
                        from sklearn.metrics import roc_curve
                        y_val_proba = model.predict_proba(X_val)[:, 1]
                        fpr, tpr, thr = roc_curve(y_val, y_val_proba)
                        j = tpr - fpr
                        best_thresh = float(thr[np.argmax(j)])
                        print(f"  Calibrated threshold: {best_thresh:.3f} (fold {fold})")
                    except Exception as e:
                        print(f"  Threshold calibration failed: {e}, using 0.5")
                        best_thresh = 0.5
            else:
                model.fit(X_train, y_train)

            # Predictions per row
            y_pred_row = model.predict(X_test)
            
            # Back-transform log predictions for vol/var
            if use_log:
                y_pred_row = np.exp(y_pred_row)
            
            if ('var' in target.lower()) or ('vol' in target.lower()):
                y_pred_row = np.clip(y_pred_row, 1e-12, None)

            # Aggregate by date with bias-corrected aggregation for log models
            test_df_filtered = test_df.iloc[test_ok].copy()
            
            if use_log:
                # For log models: aggregate in log-space with bias correction
                test_df_filtered['_pred_log'] = np.log(np.clip(y_pred_row, 1e-12, None))
                
                # Compute mean and variance in log-space per date
                log_agg = (test_df_filtered.groupby('Snapshot_Date')['_pred_log']
                           .agg(['mean', 'var'])
                           .reset_index())
                
                # Bias-corrected back-transformation: exp(mean + 0.5 * var)
                log_agg['pred'] = np.exp(log_agg['mean'] + 0.5 * log_agg['var'].clip(lower=0.0))
                
                # Get actual values (first per date)
                actual_by_date = (test_df_filtered.groupby('Snapshot_Date')[target]
                                 .first().reset_index().rename(columns={target: 'actual'}))
                
                # Merge and sort
                by_date = actual_by_date.merge(log_agg[['Snapshot_Date', 'pred']], on='Snapshot_Date')
                by_date = by_date.sort_values('Snapshot_Date')
            else:
                # For non-log models: simple mean aggregation
                test_df_filtered['_pred'] = y_pred_row
                by_date = (test_df_filtered.groupby('Snapshot_Date')
                           .agg(actual=(target, 'first'), pred=('_pred', 'mean'))
                           .reset_index()
                           .sort_values('Snapshot_Date'))

            # --- add slice labels per date (mode) ---
            # ensure moneyness bucket exists on test rows
            if 'Moneyness' in test_df_filtered.columns and 'Moneyness_Bucket' not in test_df_filtered.columns:
                test_df_filtered['Moneyness_Bucket'] = pd.cut(
                    test_df_filtered['Moneyness'], bins=[0, 0.95, 1.05, np.inf], labels=['OTM', 'ATM', 'ITM']
                )

            def _mode_safe(s):
                m = s.mode()
                return m.iat[0] if not m.empty else np.nan

            slice_labels = (test_df_filtered.groupby('Snapshot_Date')
                .agg(vix_regime=('VIX_Regime', _mode_safe),
                     expiry_bucket=('Expiry_Bucket', _mode_safe),
                     moneyness_bucket=('Moneyness_Bucket', _mode_safe))
                .reset_index())

            by_date = by_date.merge(slice_labels, on='Snapshot_Date', how='left')

            # Non-overlap on DATE sequence - recompute after merge
            dates = by_date['Snapshot_Date'].to_numpy()
            n_dates = len(dates)
            if horizon <= 1:
                keep_idx = np.ones(n_dates, dtype=bool)
            else:
                idx = np.arange(n_dates)
                keep_idx = (idx % horizon) == (horizon - 1)

            by_date_eval = by_date.loc[keep_idx]
            y_test_eval = by_date_eval['actual'].to_numpy()
            y_pred_eval = by_date_eval['pred'].to_numpy()

            if len(y_test_eval) < 10:
                continue

            # Store diagnostics
            fold_diag = {
                'fold': fold, 'target': target, 'model_type': model_type, 'horizon': horizon,
                'dates': by_date_eval['Snapshot_Date'].tolist(),
                'actual': y_test_eval.tolist(), 'pred': y_pred_eval.tolist(),
                'train_size': len(y_train), 'test_days': int(keep_idx.sum()),
                'class_balance': y_train.mean() if 'dir' in target.lower() else None
            }
            
            # Add slice labels to diagnostics
            fold_diag.update({
                'vix_regime': by_date_eval['vix_regime'].astype(object).where(by_date_eval['vix_regime'].notna(), None).tolist(),
                'expiry_bucket': by_date_eval['expiry_bucket'].astype(object).where(by_date_eval['expiry_bucket'].notna(), None).tolist(),
                'moneyness_bucket': by_date_eval['moneyness_bucket'].astype(object).where(by_date_eval['moneyness_bucket'].notna(), None).tolist(),
            })
            fold_diagnostics.append(fold_diag)

            # Compute metrics
            if 'dir' in target.lower():
                if hasattr(model, "predict_proba"):
                    y_proba_row = model.predict_proba(X_test)[:, 1]
                    test_df_filtered['_proba'] = y_proba_row
                    # Use finalized by_date order for alignment
                    proba_by_date = (test_df_filtered.groupby('Snapshot_Date')['_proba'].mean()
                                     .reindex(by_date['Snapshot_Date'])  # finalized order
                                     .to_numpy()[keep_idx])
                    y_pred_label = (proba_by_date >= best_thresh).astype(int)  # use calibrated threshold
                    acc = accuracy_score(y_test_eval, y_pred_label)
                    try:
                        auc = roc_auc_score(y_test_eval, proba_by_date)
                    except ValueError:
                        auc = 0.5
                    # Store probabilities for slicewise evaluation
                    fold_diag['proba'] = proba_by_date.tolist()
                else:
                    y_pred_label = (y_pred_eval >= best_thresh).astype(int)  # use calibrated threshold
                    acc = accuracy_score(y_test_eval, y_pred_label)
                    try:
                        auc = roc_auc_score(y_test_eval, y_pred_eval)
                    except ValueError:
                        auc = 0.5
                    # Store probabilities for slicewise evaluation (use predictions as probabilities)
                    fold_diag['proba'] = y_pred_eval.tolist()

                fold_results.append({
                    'fold': fold, 'train_size': len(y_train), 'test_size': int(keep_idx.sum()),
                    'accuracy': acc, 'auc': auc
                })
                print(f"Fold {fold}: Acc={acc:.3f}, AUC={auc:.3f}, train={len(y_train)}, test_days={int(keep_idx.sum())}")
            else:
                r2 = r2_score(y_test_eval, y_pred_eval)
                mse = mean_squared_error(y_test_eval, y_pred_eval)
                qlk = None
                if 'var' in target.lower():
                    qlk = self._qlike(y_test_eval, y_pred_eval)

                fold_results.append({
                    'fold': fold, 'train_size': len(y_train), 'test_size': int(keep_idx.sum()),
                    'r2': r2, 'mse': mse, 'qlike': qlk
                })
                qlike_str = f", QLIKE={qlk:.3f}" if qlk is not None else ""
                print(f"Fold {fold}: R²={r2:.3f}, MSE={mse:.6f}{qlike_str}, train={len(y_train)}, test_days={int(keep_idx.sum())}")

            # Memory cleanup
            del X_train, X_test, y_train, y_test
            if 'w_train' in locals():
                del w_train
            import gc
            gc.collect()

        if not fold_results:
            print(f"No valid folds for {target}")
            return None

        # Aggregate results
        if 'dir' in target.lower():
            accs = [f['accuracy'] for f in fold_results]
            aucs = [f['auc'] for f in fold_results]
            return {
                'target': target, 'model_type': model_type, 'n_folds': len(fold_results),
                'accuracy': float(np.mean(accs)), 'accuracy_std': float(np.std(accs)),
                'auc': float(np.mean(aucs)), 'auc_std': float(np.std(aucs)),
                'fold_results': fold_results, 'fold_diagnostics': fold_diagnostics
            }
        else:
            r2s = [f['r2'] for f in fold_results]
            mses = [f['mse'] for f in fold_results]
            qlikes = [f['qlike'] for f in fold_results if f['qlike'] is not None]
            return {
                'target': target, 'model_type': model_type, 'n_folds': len(fold_results),
                'r2': float(np.mean(r2s)), 'r2_std': float(np.std(r2s)),
                'mse': float(np.mean(mses)), 'mse_std': float(np.std(mses)),
                'qlike': (float(np.mean(qlikes)) if qlikes else None),
                'qlike_std': (float(np.std(qlikes)) if qlikes else None),
                'fold_results': fold_results, 'fold_diagnostics': fold_diagnostics
            }
    
    def run_all_models(self):
        """Run all models on all targets"""
        print("🚀 Options ML Models with Out-of-Sample Testing")
        print("=" * 60)
        
        # Load data
        df = self.load_options_data()
        if df is None:
            return None
        
        # Define targets with horizons
        # Full target set to test all improvements
        targets = [
            ('SPY_Vol_1d', 1), ('SPY_Vol_5d', 5), ('SPY_Vol_21d', 21),
            ('SPY_Var_1d', 1), ('SPY_Var_5d', 5), ('SPY_Var_21d', 21),
            ('SPY_Return_1d', 1), ('SPY_Return_5d', 5),
            ('SPY_Direction_1d', 1), ('SPY_Direction_5d', 5)
        ]
        
        # Model types
        model_types = ['rf', 'xgb']
        
        all_results = {}
        
        for model_type in model_types:
            print(f"\n{'='*20} {model_type.upper()} MODELS {'='*20}")
            
            for target, horizon in targets:
                print(f"\n--- {target} (horizon={horizon}) ---")
                results = self.run_cv_evaluation(df, target, horizon, model_type)
                if results:
                    all_results[f"{model_type}_{target}"] = results
                    
                    # Print summary
                    if 'dir' in target.lower():
                        print(f"📊 {model_type.upper()} {target}: Accuracy={results['accuracy']:.3f}±{results['accuracy_std']:.3f}, AUC={results['auc']:.3f}±{results['auc_std']:.3f}")
                    else:
                        qlike_str = f", QLIKE={results['qlike']:.3f}±{results['qlike_std']:.3f}" if results['qlike'] is not None else ""
                        print(f"📊 {model_type.upper()} {target}: R²={results['r2']:.3f}±{results['r2_std']:.3f}, MSE={results['mse']:.6f}±{results['mse_std']:.6f}{qlike_str}")
        
        return all_results
    
    def run_slice_specialist(self, df, slice_mask, targets, model_types=('rf',), 
                             train_cap=None, test_cap=None):
        """
        Run the standard CV but only on df[slice_mask].
        train_cap/test_cap are per-date caps (None = no cap).
        """
        # set caps for this run
        self._K_TRAIN_PER_DATE = train_cap
        self._K_TEST_PER_DATE  = test_cap

        df_s = df.loc[slice_mask].copy()
        all_results = {}
        slice_tag = getattr(slice_mask, 'name', 'custom')
        for mt in model_types:
            for target, horizon in targets:
                print(f"\n[SPECIALIST] {mt.upper()} {target} (h={horizon}) on slice: {slice_tag}")
                res = self.run_cv_evaluation(df_s, target, horizon, mt)
                if res:
                    key = f"{mt}_{target}_SPECIAL__{slice_tag}"
                    all_results[key] = res
        # clean up caps so normal runs use defaults
        if hasattr(self, "_K_TRAIN_PER_DATE"):
            delattr(self, "_K_TRAIN_PER_DATE")
        if hasattr(self, "_K_TEST_PER_DATE"):
            delattr(self, "_K_TEST_PER_DATE")
        return all_results
    
    def set_caps_for_memory(self, df_train_like, n_features, mem_gb=1.0):
        """Memory-aware auto cap to aim for X_train ~ mem_gb"""
        # aim for X_train ~ mem_gb
        rows_budget = int(mem_gb * (1024**3) / (n_features * 4.0))  # float32 = 4 bytes
        n_days = df_train_like['Snapshot_Date'].nunique()
        per_day_cap = max(500, rows_budget // max(n_days, 1))  # lower bound so learning isn't too sparse
        self._K_TRAIN_PER_DATE = per_day_cap
        print(f"Set train cap to {per_day_cap} rows/day for ~{mem_gb}GB memory target")
    
    def save_results(self, results, output_dir='results'):
        """Save results to CSV files"""
        if not results:
            print("❌ No results to save")
            return
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Create summary table
        summary_data = []
        for model_target, result in results.items():
            summary_data.append({
                'model_target': model_target,
                'target': result['target'],
                'model_type': result['model_type'],
                'n_folds': result['n_folds'],
                **{k: v for k, v in result.items() if k not in ['target', 'model_type', 'n_folds', 'fold_results', 'fold_diagnostics']}
            })
        
        summary_df = pd.DataFrame(summary_data)
        summary_file = os.path.join(output_dir, 'options_ml_models_summary.csv')
        summary_df.to_csv(summary_file, index=False)
        print(f"✅ Saved summary to {summary_file}")
        
        # Save individual results
        for model_target, result in results.items():
            target_file = os.path.join(output_dir, f'options_ml_{model_target}_results.csv')
            pd.DataFrame([result]).to_csv(target_file, index=False)
            print(f"✅ Saved {model_target} results to {target_file}")
            
            # Save detailed diagnostics
            if 'fold_diagnostics' in result:
                diag_file = os.path.join(output_dir, f'options_ml_{model_target}_diagnostics.json')
                import json
                with open(diag_file, 'w') as f:
                    json.dump(result['fold_diagnostics'], f, indent=2, default=str)
                print(f"✅ Saved {model_target} diagnostics to {diag_file}")
    
    def summarize_slices(self, results, outdir='results'):
        """Summarize model performance across all slices (VIX regimes, expiry buckets, moneyness buckets)"""
        import numpy as np
        import pandas as pd
        import os
        os.makedirs(os.path.join(outdir, 'slices'), exist_ok=True)

        summaries = []
        for key, res in results.items():
            tgt, mdl = res['target'], res['model_type']
            rows = []
            for fd in res.get('fold_diagnostics', []):
                df = pd.DataFrame({
                    'date': fd['dates'],
                    'actual': fd['actual'],
                    'pred': fd['pred'],
                    'vix_regime': fd.get('vix_regime', [None]*len(fd['dates'])),
                    'expiry_bucket': fd.get('expiry_bucket', [None]*len(fd['dates'])),
                    'moneyness_bucket': fd.get('moneyness_bucket', [None]*len(fd['dates'])),
                })
                if 'dir' in tgt.lower():
                    # probability for AUC
                    df['proba'] = fd.get('proba', df['pred'])
                rows.append(df)
            if not rows: 
                continue
            df_all = pd.concat(rows, ignore_index=True)

            def _safe_qlike(a, p):
                a = np.clip(np.asarray(a), 1e-12, None)
                p = np.clip(np.asarray(p), 1e-12, None)
                r = a / p
                return float(np.mean(r - np.log(r) - 1.0))

            # evaluate for each slice column
            for gcol in ['vix_regime', 'expiry_bucket', 'moneyness_bucket']:
                if gcol not in df_all.columns: 
                    continue
                for g, d in df_all.groupby(gcol, dropna=True):
                    n = len(d)
                    if n < self.min_slice_size:   # configurable guardrail: need enough dates
                        continue
                    if 'dir' in tgt.lower():
                        # classification: Acc & AUC using 0.5 threshold on proba
                        proba = d['proba'].astype(float).to_numpy()
                        label = d['actual'].astype(int).to_numpy()
                        yhat = (proba >= 0.5).astype(int)
                        acc = (yhat == label).mean()
                        # safe AUC
                        try:
                            from sklearn.metrics import roc_auc_score
                            auc = float(roc_auc_score(label, proba))
                        except Exception:
                            auc = 0.5
                        summaries.append({
                            'model_target': key, 'target': tgt, 'model_type': mdl,
                            'slice_type': gcol, 'slice_value': g, 'n_dates': n,
                            'metric': 'accuracy', 'value': float(acc)
                        })
                        summaries.append({
                            'model_target': key, 'target': tgt, 'model_type': mdl,
                            'slice_type': gcol, 'slice_value': g, 'n_dates': n,
                            'metric': 'auc', 'value': float(auc)
                        })
                    else:
                        # regression: R2, MSE, QLIKE (if var/vol)
                        a = d['actual'].astype(float).to_numpy()
                        p = d['pred'].astype(float).to_numpy()
                        from sklearn.metrics import r2_score, mean_squared_error
                        summaries.append({
                            'model_target': key, 'target': tgt, 'model_type': mdl,
                            'slice_type': gcol, 'slice_value': g, 'n_dates': n,
                            'metric': 'r2', 'value': float(r2_score(a, p))
                        })
                        summaries.append({
                            'model_target': key, 'target': tgt, 'model_type': mdl,
                            'slice_type': gcol, 'slice_value': g, 'n_dates': n,
                            'metric': 'mse', 'value': float(mean_squared_error(a, p))
                        })
                        if any(k in tgt.lower() for k in ['var','vol']):
                            summaries.append({
                                'model_target': key, 'target': tgt, 'model_type': mdl,
                                'slice_type': gcol, 'slice_value': g, 'n_dates': n,
                                'metric': 'qlike', 'value': _safe_qlike(a, p)
                            })

        if not summaries:
            print("❌ No slice summaries generated")
            return None

        out = pd.DataFrame(summaries)
        out_file = os.path.join(outdir, 'slices', 'slice_perf_all_targets.csv')
        out.to_csv(out_file, index=False)
        print(f"✅ Saved slice metrics to {out_file}")

        # Save easy-to-scan pivot tables per metric
        for met in ['r2','mse','qlike','accuracy','auc']:
            d = out[out['metric']==met]
            if not d.empty:
                piv = d.pivot_table(index=['target','model_type','slice_type'],
                                    columns='slice_value', values='value', aggfunc='mean')
                piv_file = os.path.join(outdir, 'slices', f'pivot_{met}.csv')
                piv.to_csv(piv_file)
                print(f"✅ Saved {met} pivot table to {piv_file}")

        # quick human-readable top/bottom per metric
        def _top(df, metric, k=5):
            d = df[df['metric']==metric].sort_values('value', ascending=(metric=='mse' or metric=='qlike'))
            return d.groupby(['target','model_type','slice_type']).head(k)

        for met in ['r2','mse','qlike','accuracy','auc']:
            if met in out['metric'].values:
                tbl = _top(out, met, k=5)
                print(f"\nTop slices by {met}:")
                print(tbl[['target','model_type','slice_type','slice_value','n_dates','value']].to_string(index=False))

        return out
    
    def create_diagnostic_plots(self, results, output_dir='results'):
        """Create diagnostic plots from saved results"""
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
            from datetime import datetime
            
            os.makedirs(os.path.join(output_dir, 'plots'), exist_ok=True)
            
            for model_target, result in results.items():
                if 'fold_diagnostics' not in result:
                    continue
                    
                target = result['target']
                model_type = result['model_type']
                
                # Flatten all fold diagnostics
                all_dates = []
                all_actual = []
                all_pred = []
                all_folds = []
                all_vix_regime = []
                all_expiry_bucket = []
                all_moneyness_bucket = []
                
                for fold_diag in result['fold_diagnostics']:
                    n_points = len(fold_diag['dates'])
                    all_dates.extend(fold_diag['dates'])
                    all_actual.extend(fold_diag['actual'])
                    all_pred.extend(fold_diag['pred'])
                    all_folds.extend([fold_diag['fold']] * n_points)
                    
                    if 'vix_regime' in fold_diag:
                        all_vix_regime.extend(fold_diag['vix_regime'])
                    if 'expiry_bucket' in fold_diag:
                        all_expiry_bucket.extend(fold_diag['expiry_bucket'])
                    if 'moneyness_bucket' in fold_diag:
                        all_moneyness_bucket.extend(fold_diag['moneyness_bucket'])
                
                # Create diagnostic plots
                fig, axes = plt.subplots(2, 2, figsize=(15, 12))
                fig.suptitle(f'{model_type.upper()} - {target} Diagnostics', fontsize=16)
                
                # 1. Pred vs Actual scatter
                axes[0, 0].scatter(all_actual, all_pred, alpha=0.6, s=20)
                axes[0, 0].plot([min(all_actual), max(all_actual)], [min(all_actual), max(all_actual)], 'r--', lw=2)
                axes[0, 0].set_xlabel('Actual')
                axes[0, 0].set_ylabel('Predicted')
                axes[0, 0].set_title('Predicted vs Actual')
                axes[0, 0].grid(True, alpha=0.3)
                
                # 2. Time series overlay
                dates = pd.to_datetime(all_dates)
                df_plot = pd.DataFrame({
                    'date': dates,
                    'actual': all_actual,
                    'pred': all_pred,
                    'fold': all_folds
                }).sort_values('date')
                
                for fold in df_plot['fold'].unique():
                    fold_data = df_plot[df_plot['fold'] == fold]
                    axes[0, 1].plot(fold_data['date'], fold_data['actual'], 'b-', alpha=0.7, label='Actual' if fold == 0 else "")
                    axes[0, 1].plot(fold_data['date'], fold_data['pred'], 'r--', alpha=0.7, label='Predicted' if fold == 0 else "")
                
                axes[0, 1].set_xlabel('Date')
                axes[0, 1].set_ylabel('Value')
                axes[0, 1].set_title('Time Series Overlay')
                axes[0, 1].legend()
                axes[0, 1].grid(True, alpha=0.3)
                
                # 3. Residuals by VIX regime (if available)
                if all_vix_regime and len(set(all_vix_regime)) > 1:
                    residuals = np.array(all_pred) - np.array(all_actual)
                    vix_df = pd.DataFrame({'residual': residuals, 'vix_regime': all_vix_regime})
                    sns.boxplot(data=vix_df, x='vix_regime', y='residual', ax=axes[1, 0])
                    axes[1, 0].set_title('Residuals by VIX Regime')
                    axes[1, 0].grid(True, alpha=0.3)
                else:
                    axes[1, 0].text(0.5, 0.5, 'VIX Regime data not available', 
                                   ha='center', va='center', transform=axes[1, 0].transAxes)
                    axes[1, 0].set_title('Residuals by VIX Regime')
                
                # 4. Residuals by Expiry Bucket (if available)
                if all_expiry_bucket and len(set(all_expiry_bucket)) > 1:
                    residuals = np.array(all_pred) - np.array(all_actual)
                    expiry_df = pd.DataFrame({'residual': residuals, 'expiry_bucket': all_expiry_bucket})
                    sns.boxplot(data=expiry_df, x='expiry_bucket', y='residual', ax=axes[1, 1])
                    axes[1, 1].set_title('Residuals by Expiry Bucket')
                    axes[1, 1].grid(True, alpha=0.3)
                else:
                    axes[1, 1].text(0.5, 0.5, 'Expiry Bucket data not available', 
                                   ha='center', va='center', transform=axes[1, 1].transAxes)
                    axes[1, 1].set_title('Residuals by Expiry Bucket')
                
                plt.tight_layout()
                plot_file = os.path.join(output_dir, 'plots', f'{model_target}_diagnostics.png')
                plt.savefig(plot_file, dpi=300, bbox_inches='tight')
                plt.close()
                print(f"✅ Saved diagnostic plots to {plot_file}")
                
        except ImportError:
            print("⚠️ Matplotlib/Seaborn not available for plotting")
        except Exception as e:
            print(f"⚠️ Error creating plots: {e}")

if __name__ == "__main__":
    model = OptionsMLModelsOOS()
    results = model.run_all_models()
    
    if results:
        model.save_results(results)
        model.create_diagnostic_plots(results)
        
        # Run slicewise evaluation
        print(f"\n🔍 Running slicewise evaluation across all targets...")
        slice_results = model.summarize_slices(results)
        
        print(f"\n🎉 Options ML models completed successfully!")
        print(f"📊 Results summary:")
        for model_target, result in results.items():
            if 'dir' in result['target'].lower():
                print(f"  {model_target}: Accuracy={result['accuracy']:.3f}, AUC={result['auc']:.3f}")
            else:
                qlike_str = f", QLIKE={result['qlike']:.3f}" if result['qlike'] is not None else ""
                print(f"  {model_target}: R²={result['r2']:.3f}{qlike_str}")
    else:
        print("❌ Options ML models failed to produce results")
