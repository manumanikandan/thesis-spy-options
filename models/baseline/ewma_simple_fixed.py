"""
Simple EWMA Volatility Benchmark - Minimal Implementation with Proper OOS Testing
Just the basics: EWMA variance feature + simple linear regression + purged CV
"""

import pandas as pd
import numpy as np
import os
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import r2_score, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

class EWMASimple:
    def __init__(self):
        self.model = None
        
    def load_data(self):
        """Load SPY data"""
        spy_file = 'data_collection/raw/sp500_data.csv'
        if not os.path.exists(spy_file):
            print(f"SPY data file not found: {spy_file}")
            return None
            
        spy_df = pd.read_csv(spy_file, skiprows=3, header=None)
        spy_df = spy_df[[0, 1]].copy()
        spy_df.columns = ['Date', 'SPY_Close']
        spy_df['Date'] = pd.to_datetime(spy_df['Date'])
        spy_df = spy_df.sort_values('Date').reset_index(drop=True)
        
        print(f"Loaded {len(spy_df)} SPY records from {spy_df['Date'].min()} to {spy_df['Date'].max()}")
        return spy_df
    
    def create_targets(self, df):
        """Create forward-looking SPY variance targets (methodologically correct)"""
        # Daily close-to-close returns
        ret = df['SPY_Close'].pct_change(1)
        
        # FUTURE returns (shift -1) to avoid overlap/leakage
        fwd_ret = ret.shift(-1)
        
        # Realized VARIANCE targets (preferred for modeling)
        df['SPY_Var_1d'] = (fwd_ret ** 2)
        df['SPY_Var_5d'] = (fwd_ret ** 2).rolling(5).mean()
        df['SPY_Var_21d'] = (fwd_ret ** 2).rolling(21).mean()
        
        # (Optional) Vol targets just for reporting
        df['SPY_Vol_1d'] = np.sqrt(df['SPY_Var_1d'])
        df['SPY_Vol_5d'] = np.sqrt(df['SPY_Var_5d'])
        df['SPY_Vol_21d'] = np.sqrt(df['SPY_Var_21d'])
        
        return df
    
    def create_ewma_feature(self, df, lag_days=1):
        """Create EWMA variance features with λ grid"""
        # Daily returns
        df['SPY_Return'] = df['SPY_Close'].pct_change(1)
        
        # Squared returns (variance proxy)
        df['Return_Squared'] = df['SPY_Return'] ** 2
        
        # EWMA of squared returns with single λ (RiskMetrics standard)
        lambda_val = 0.94  # RiskMetrics standard decay rate
        df[f'EWMA_Var_{lambda_val}'] = df['Return_Squared'].ewm(alpha=1-lambda_val, adjust=False).mean()
        df[f'EWMA_Var_{lambda_val}_lag{lag_days}'] = df[f'EWMA_Var_{lambda_val}'].shift(lag_days)
        
        return df
    
    def qlike_loss(self, v_true, v_pred, eps=1e-12):
        """QLIKE loss for variance (lower is better)"""
        v_pred = np.maximum(v_pred, eps)
        v_true = np.maximum(v_true, eps)
        ratio = v_true / v_pred
        return np.mean(ratio - np.log(ratio) - 1)
    
    def purged_expanding_splits(self, n_samples, n_splits=5, test_frac=0.30, gap=21):
        """Expanding train, fixed-length test, with a purge gap before test."""
        idx = np.arange(n_samples)
        test_size = int(n_samples * test_frac / n_splits)  # spread total test fraction over folds
        test_size = max(test_size, 120)  # larger test blocks for stability

        splits = []
        cursor = int(n_samples * 0.4)  # start testing after we have enough training (e.g., 40%)
        for _ in range(n_splits):
            test_start = cursor + gap
            test_end   = min(test_start + test_size, n_samples)
            if test_end - test_start < 50:  # minimum test size
                break

            train_end  = max(0, test_start - gap)
            train_idx  = idx[:train_end]
            test_idx   = idx[test_start:test_end]
            if len(train_idx) and len(test_idx):
                splits.append((train_idx, test_idx))
            cursor = test_end
        return splits
    
    def score_non_overlapping(self, y_true, y_pred, horizon):
        """Apply non-overlap scoring only during evaluation, preserving training data"""
        if horizon == 1:
            return y_true, y_pred
        
        # Align with window end (horizon-1) instead of window start (0)
        idx = np.arange(len(y_true))
        keep = (idx % horizon) == (horizon - 1)  # align with window end
        return y_true[keep], y_pred[keep]
    
    def purged_cv_evaluation(self, df, target, horizon=1, gap=21, test_frac=0.20):
        """Purged expanding CV evaluation with proper out-of-sample testing"""
        # Prepare data with single EWMA feature
        ewma_features = ['EWMA_Var_0.94_lag1']  # Single RiskMetrics standard feature
        df_clean = df.dropna(subset=ewma_features + [target])
        if len(df_clean) < 1000:
            print(f"❌ Insufficient data: {len(df_clean)} records")
            return None
        
        X = df_clean[ewma_features].values
        y = df_clean[target].values
        
        # Create CV splits
        splits = self.purged_expanding_splits(len(X), gap=gap, test_frac=test_frac)
        if len(splits) < 3:
            print(f"❌ Insufficient CV splits: {len(splits)}")
            return None
        
        print(f"Using {len(splits)} CV folds with {len(X)} total samples")
        
        # Cross-validation
        fold_results = []
        
        for fold, (train_idx, test_idx) in enumerate(splits):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            
            # Apply non-overlap scoring for multi-day targets
            y_test_clean, y_pred_clean = self.score_non_overlapping(y_test, y_test, horizon)
            if len(y_test_clean) < 10:  # minimum test size after non-overlap
                print(f"Fold {fold}: Skipped (insufficient test data after non-overlap)")
                continue
            
            # Get corresponding X_test for non-overlap scoring
            test_indices = np.arange(len(y_test))
            keep_indices = (test_indices % horizon) == (horizon - 1)
            X_test_clean = X_test[keep_indices]
            
            # Fit Linear regression (single feature, no multicollinearity)
            model = LinearRegression()
            model.fit(X_train, y_train)
            
            # Predict and clamp negative predictions
            y_pred = model.predict(X_test_clean)
            y_pred = np.maximum(y_pred, 0.0)
            
            # Step-ahead carry baseline (proper random walk)
            naive_pred = np.empty_like(y_test_clean)
            last = y_train[-1]
            for i in range(len(y_test_clean)):
                naive_pred[i] = last
                last = y_test_clean[i]  # update with realized value after scoring that step
            
            # Metrics
            r2 = r2_score(y_test_clean, y_pred)
            naive_r2 = r2_score(y_test_clean, naive_pred)
            mse = mean_squared_error(y_test_clean, y_pred)
            qlike = self.qlike_loss(y_test_clean, y_pred)
            naive_qlike = self.qlike_loss(y_test_clean, naive_pred)
            
            fold_results.append({
                'fold': fold,
                'r2': r2,
                'naive_r2': naive_r2,
                'mse': mse,
                'qlike': qlike,
                'naive_qlike': naive_qlike,
                'train_size': len(X_train),
                'test_size': len(y_test_clean),
                'coefficient': model.coef_.tolist(),
                'intercept': float(model.intercept_)
            })
            
            print(f"Fold {fold}: R²={r2:.3f} (vs naive {naive_r2:.3f}), QLIKE={qlike:.1f}")
        
        if not fold_results:
            print(f"❌ No valid folds for {target}")
            return None
        
        # Aggregate results
        results = {
            'target': target,
            'n_folds': len(fold_results),
            'r2': np.mean([f['r2'] for f in fold_results]),
            'r2_std': np.std([f['r2'] for f in fold_results]),
            'naive_r2': np.mean([f['naive_r2'] for f in fold_results]),
            'mse': np.mean([f['mse'] for f in fold_results]),
            'qlike': np.mean([f['qlike'] for f in fold_results]),
            'qlike_std': np.std([f['qlike'] for f in fold_results]),
            'naive_qlike': np.mean([f['naive_qlike'] for f in fold_results]),
            'fold_results': fold_results
        }
        
        print(f"\n📊 FINAL RESULTS for {target}:")
        print(f"R²: {results['r2']:.3f} ± {results['r2_std']:.3f} (vs naive {results['naive_r2']:.3f})")
        print(f"QLIKE: {results['qlike']:.1f} ± {results['qlike_std']:.1f} (vs naive {results['naive_qlike']:.1f})")
        print(f"MSE: {results['mse']:.6f}")
        
        return results

    def convert_variance_to_volatility(self, df, var_target, vol_target, horizon, gap=21, test_frac=0.20):
        """Convert variance predictions to volatility using purged CV"""
        try:
            # Get the same data as the variance model
            ewma_features = ['EWMA_Var_0.94_lag1']  # Single RiskMetrics standard feature
            df_clean = df.dropna(subset=ewma_features + [var_target, vol_target])
            if len(df_clean) < 1000:
                return None

            X = df_clean[ewma_features].values
            y_var = df_clean[var_target].values
            y_vol = df_clean[vol_target].values  # Actual volatility

            # Create CV splits (same as variance model)
            splits = self.purged_expanding_splits(len(X), gap=gap, test_frac=test_frac)
            if len(splits) < 3:
                return None

            # Cross-validation for volatility
            fold_results = []
            
            for fold, (train_idx, test_idx) in enumerate(splits):
                X_train, X_test = X[train_idx], X[test_idx]
                y_var_train, y_var_test = y_var[train_idx], y_var[test_idx]
                y_vol_train, y_vol_test = y_vol[train_idx], y_vol[test_idx]

                # Apply non-overlap scoring for multi-day targets
                y_vol_test_clean, _ = self.score_non_overlapping(y_vol_test, y_vol_test, horizon)
                if len(y_vol_test_clean) < 10:
                    continue
                
                # Get corresponding X_test for non-overlap scoring
                test_indices = np.arange(len(y_vol_test))
                keep_indices = (test_indices % horizon) == (horizon - 1)
                X_test_clean = X_test[keep_indices]

                # Fit Linear regression (single feature, no multicollinearity)
                model = LinearRegression()
                model.fit(X_train, y_var_train)
                
                # Predict variance
                var_pred = model.predict(X_test_clean)
                var_pred = np.maximum(var_pred, 0.0)  # Clamp negative predictions
                
                # Convert to volatility
                vol_pred = np.sqrt(var_pred)
                
                # Step-ahead carry baseline for volatility
                naive_vol_pred = np.empty_like(y_vol_test_clean)
                last = y_vol_train[-1]
                for i in range(len(y_vol_test_clean)):
                    naive_vol_pred[i] = last
                    last = y_vol_test_clean[i]

                # Metrics for volatility
                r2 = r2_score(y_vol_test_clean, vol_pred)
                naive_r2 = r2_score(y_vol_test_clean, naive_vol_pred)
                mse = mean_squared_error(y_vol_test_clean, vol_pred)
                
                # QLIKE for volatility (different formula)
                def qlike_vol(v_true, v_pred, eps=1e-12):
                    v_pred = np.maximum(v_pred, eps)
                    v_true = np.maximum(v_true, eps)
                    ratio = v_true / v_pred
                    return np.mean(ratio - np.log(ratio) - 1)
                
                qlike = qlike_vol(y_vol_test_clean, vol_pred)
                naive_qlike = qlike_vol(y_vol_test_clean, naive_vol_pred)

                fold_results.append({
                    'fold': fold,
                    'r2': r2,
                    'naive_r2': naive_r2,
                    'mse': mse,
                    'qlike': qlike,
                    'naive_qlike': naive_qlike,
                    'train_size': len(X_train),
                    'test_size': len(y_vol_test_clean),
                    'coefficient': model.coef_.tolist(),
                    'intercept': float(model.intercept_)
                })

            if not fold_results:
                return None

            # Aggregate results
            results = {
                'target': vol_target,
                'n_folds': len(fold_results),
                'r2': np.mean([f['r2'] for f in fold_results]),
                'r2_std': np.std([f['r2'] for f in fold_results]),
                'naive_r2': np.mean([f['naive_r2'] for f in fold_results]),
                'mse': np.mean([f['mse'] for f in fold_results]),
                'qlike': np.mean([f['qlike'] for f in fold_results]),
                'qlike_std': np.std([f['qlike'] for f in fold_results]),
                'naive_qlike': np.mean([f['naive_qlike'] for f in fold_results]),
                'fold_results': fold_results
            }

            print(f"\n📊 VOLATILITY INTERPRETATION for {vol_target}:")
            print(f"R²: {results['r2']:.3f} ± {results['r2_std']:.3f} (vs naive {results['naive_r2']:.3f})")
            print(f"QLIKE: {results['qlike']:.1f} ± {results['qlike_std']:.1f} (vs naive {results['naive_qlike']:.1f})")
            print(f"MSE: {results['mse']:.6f}")

            return results
            
        except Exception as e:
            print(f"❌ Error converting {var_target} to {vol_target}: {e}")
            return None

    def run_all_targets(self):
        """Run simple EWMA on all targets with methodologically correct setup"""
        print("🚀 Simple EWMA Volatility Benchmark - Methodologically Correct")
        
        # Load and prepare data
        df = self.load_data()
        if df is None:
            return None
            
        df = self.create_targets(df)
        df = self.create_ewma_feature(df)
        
        # Target list with horizons (variance targets for modeling - convert to volatility for interpretation)
        targets = [
            ('SPY_Var_1d', 1),
            ('SPY_Var_5d', 5),
            ('SPY_Var_21d', 21),
        ]
        
        all_results = {}
        
        for target, horizon in targets:
            results = self.purged_cv_evaluation(df, target, horizon=horizon)
            if results:
                all_results[target] = results
                
                # Convert variance to volatility for interpretation
                if target.startswith('SPY_Var_'):
                    vol_target = target.replace('SPY_Var_', 'SPY_Vol_')
                    vol_results = self.convert_variance_to_volatility(df, target, vol_target, horizon)
                    if vol_results:
                        all_results[vol_target] = vol_results

        return all_results

    def save_results(self, results, output_dir='results'):
        """Save results to CSV files"""
        if not results:
            print("❌ No results to save")
            return
            
        os.makedirs(output_dir, exist_ok=True)
        
        # Create summary table
        summary_data = []
        for target, result in results.items():
            # Handle both old simple results and new CV results
            if 'r2_std' in result:
                # New CV results with standard deviations
                summary_data.append({
                    'target': target,
                    'r2': result['r2'],
                    'r2_std': result['r2_std'],
                    'naive_r2': result['naive_r2'],
                    'mse': result['mse'],
                    'qlike': result['qlike'],
                    'qlike_std': result['qlike_std'],
                    'naive_qlike': result['naive_qlike'],
                    'n_folds': result['n_folds'],
                    'coefficient': result.get('coefficient', 'N/A'),
                    'intercept': result.get('intercept', 'N/A')
                })
            else:
                # Old simple results (for volatility conversion)
                summary_data.append({
                    'target': target,
                    'r2': result['r2'],
                    'r2_std': 'N/A',
                    'naive_r2': result['naive_r2'],
                    'mse': result['mse'],
                    'qlike': result['qlike'],
                    'qlike_std': 'N/A',
                    'naive_qlike': result['naive_qlike'],
                    'n_folds': 'N/A',
                    'coefficient': result.get('coefficient', 'N/A'),
                    'intercept': result.get('intercept', 'N/A')
                })
        
        summary_df = pd.DataFrame(summary_data)
        summary_file = os.path.join(output_dir, 'ewma_model_summary.csv')
        summary_df.to_csv(summary_file, index=False)
        print(f"✅ Saved summary to {summary_file}")
        
        # Save individual target results
        for target, result in results.items():
            target_file = os.path.join(output_dir, f'ewma_model_{target}_results.csv')
            pd.DataFrame([result]).to_csv(target_file, index=False)
            print(f"✅ Saved {target} results to {target_file}")

if __name__ == "__main__":
    model = EWMASimple()
    results = model.run_all_targets()
    
    if results:
        model.save_results(results)
        print(f"\n🎉 EWMA model completed successfully!")
        print(f"📊 Results summary:")
        for target, result in results.items():
            print(f"  {target}: R² = {result['r2']:.3f}")
    else:
        print("❌ EWMA model failed to produce results")
