"""
Options-Specific ML Feature Engineering
Focuses on option-specific interactive features for ML models
Keeps baselines (EWMA, PDV, VIX) as separate benchmarks
"""

import pandas as pd
import numpy as np
from scipy.stats import skew, kurtosis
import warnings
warnings.filterwarnings('ignore')

class OptionsMLFeatureEngineer:
    def __init__(self):
        self.risk_free_rate = 0.02
        
    def load_master_dataset(self):
        """Load the existing master dataset"""
        print("Loading master dataset...")
        
        # Load the parquet file
        df = pd.read_parquet('master_options_dataset.parquet')
        
        print(f"Loaded {len(df):,} records with {len(df.columns)} columns")
        print(f"Date range: {df['Snapshot_Date'].min()} to {df['Snapshot_Date'].max()}")
        
        return df
    
    def create_greeks_interactions(self, df):
        """Create interactive features from Greeks"""
        print("Creating Greeks interaction features...")
        
        # Delta interactions
        df['Delta_Call_Put_Diff'] = df['Delta_Call'] - df['Delta_Put']
        df['Delta_Call_Put_Ratio'] = df['Delta_Call'] / (df['Delta_Put'] + 1e-8)
        df['Delta_Abs_Sum'] = np.abs(df['Delta_Call']) + np.abs(df['Delta_Put'])
        
        # Gamma interactions
        df['Gamma_Call_Put_Diff'] = df['Gamma_Call'] - df['Gamma_Put']
        df['Gamma_Call_Put_Ratio'] = df['Gamma_Call'] / (df['Gamma_Put'] + 1e-8)
        df['Gamma_Total'] = df['Gamma_Call'] + df['Gamma_Put']
        
        # Vega interactions
        df['Vega_Call_Put_Diff'] = df['Vega_Call'] - df['Vega_Put']
        df['Vega_Call_Put_Ratio'] = df['Vega_Call'] / (df['Vega_Put'] + 1e-8)
        df['Vega_Total'] = df['Vega_Call'] + df['Vega_Put']
        
        # Theta interactions
        df['Theta_Call_Put_Diff'] = df['Theta_Call'] - df['Theta_Put']
        df['Theta_Call_Put_Ratio'] = df['Theta_Call'] / (df['Theta_Put'] + 1e-8)
        df['Theta_Total'] = df['Theta_Call'] + df['Theta_Put']
        
        # Cross-Greek interactions
        df['Delta_Gamma_Interaction'] = df['Delta_Call'] * df['Gamma_Call']
        df['Vega_Gamma_Interaction'] = df['Vega_Call'] * df['Gamma_Call']
        df['Theta_Gamma_Interaction'] = df['Theta_Call'] * df['Gamma_Call']
        
        return df
    
    def create_iv_surface_features(self, df):
        """Create IV surface and term structure features"""
        print("Creating IV surface features...")
        
        # IV differences and ratios
        df['IV_Call_Put_Diff'] = df['Implied Volatility_Call'] - df['Implied Volatility_Put']
        df['IV_Call_Put_Ratio'] = df['Implied Volatility_Call'] / (df['Implied Volatility_Put'] + 1e-8)
        df['IV_Average'] = (df['Implied Volatility_Call'] + df['Implied Volatility_Put']) / 2
        
        # IV vs VIX relationships
        df['IV_Call_VIX_Ratio'] = df['Implied Volatility_Call'] / (df['VIX_Level'] + 1e-8)
        df['IV_Put_VIX_Ratio'] = df['Implied Volatility_Put'] / (df['VIX_Level'] + 1e-8)
        df['IV_Average_VIX_Ratio'] = df['IV_Average'] / (df['VIX_Level'] + 1e-8)
        
        # IV premiums
        df['IV_Call_VIX_Premium'] = df['Implied Volatility_Call'] - df['VIX_Level']
        df['IV_Put_VIX_Premium'] = df['Implied Volatility_Put'] - df['VIX_Level']
        df['IV_Average_VIX_Premium'] = df['IV_Average'] - df['VIX_Level']
        
        return df
    
    def create_moneyness_features(self, df):
        """Create moneyness-based features"""
        print("Creating moneyness features...")
        
        # Moneyness interactions with time
        df['Moneyness_Time_Interaction'] = df['Moneyness'] * df['Time_to_Expiration_Days']
        df['Log_Moneyness_Time_Interaction'] = df['Log_Moneyness'] * df['Time_to_Expiration_Days']
        
        # Moneyness squared (non-linear effects)
        df['Moneyness_Squared'] = df['Moneyness'] ** 2
        df['Log_Moneyness_Squared'] = df['Log_Moneyness'] ** 2
        
        # Distance from ATM interactions
        df['Distance_ATM_Time_Interaction'] = df['Distance_ATM'] * df['Time_to_Expiration_Days']
        df['Distance_ATM_Squared'] = df['Distance_ATM'] ** 2
        
        # Moneyness buckets
        df['Moneyness_Bucket_ITM'] = (df['Moneyness'] > 1.05).astype(int)
        df['Moneyness_Bucket_ATM'] = ((df['Moneyness'] >= 0.95) & (df['Moneyness'] <= 1.05)).astype(int)
        df['Moneyness_Bucket_OTM'] = (df['Moneyness'] < 0.95).astype(int)
        
        return df
    
    def create_expiry_features(self, df):
        """Create expiry-based features"""
        print("Creating expiry features...")
        
        # Time to expiry interactions
        df['Time_to_Expiry_Squared'] = df['Time_to_Expiration_Days'] ** 2
        df['Time_to_Expiry_Log'] = np.log(df['Time_to_Expiration_Days'] + 1)
        
        # Expiry bucket interactions
        expiry_bucket_dummies = pd.get_dummies(df['Expiry_Bucket'], prefix='Expiry')
        df = pd.concat([df, expiry_bucket_dummies], axis=1)
        
        # Time decay features
        df['Time_Decay_Rate'] = df['Time_to_Expiration_Days'] / 365.25
        df['Time_Decay_Squared'] = df['Time_Decay_Rate'] ** 2
        
        return df
    
    def create_price_features(self, df):
        """Create option price-based features"""
        print("Creating price features...")
        
        # Price differences and ratios
        df['Call_Put_Price_Diff'] = df['Call_Price'] - df['Put_Price']
        df['Call_Put_Price_Ratio'] = df['Call_Price'] / (df['Put_Price'] + 1e-8)
        
        # Bid-Ask spreads
        df['Call_Bid_Ask_Spread'] = df['Ask_Call'] - df['Bid_Call']
        df['Put_Bid_Ask_Spread'] = df['Ask_Put'] - df['Bid_Put']
        df['Call_Bid_Ask_Spread_Pct'] = df['Call_Bid_Ask_Spread'] / (df['Call_Price'] + 1e-8)
        df['Put_Bid_Ask_Spread_Pct'] = df['Put_Bid_Ask_Spread'] / (df['Put_Price'] + 1e-8)
        
        # Price vs underlying relationships
        df['Call_Price_Underlying_Ratio'] = df['Call_Price'] / (df['Underlying_Price'] + 1e-8)
        df['Put_Price_Underlying_Ratio'] = df['Put_Price'] / (df['Underlying_Price'] + 1e-8)
        
        # Intrinsic value
        df['Call_Intrinsic_Value'] = np.maximum(df['Underlying_Price'] - df['Strike'], 0)
        df['Put_Intrinsic_Value'] = np.maximum(df['Strike'] - df['Underlying_Price'], 0)
        df['Call_Time_Value'] = df['Call_Price'] - df['Call_Intrinsic_Value']
        df['Put_Time_Value'] = df['Put_Price'] - df['Put_Intrinsic_Value']
        
        return df
    
    def create_cross_sectional_features(self, df):
        """Create cross-sectional features by grouping by date"""
        print("Creating cross-sectional features...")
        
        # Create daily features step by step to avoid column issues
        daily_features = df.groupby('Snapshot_Date').agg({
            'Implied Volatility_Call': ['mean', 'std', 'min', 'max'],
            'Implied Volatility_Put': ['mean', 'std', 'min', 'max'],
            'Moneyness': ['mean', 'std', 'min', 'max'],
            'Time_to_Expiration_Days': ['mean', 'std', 'min', 'max'],
            'Delta_Call': ['mean', 'std', 'min', 'max'],
            'Delta_Put': ['mean', 'std', 'min', 'max'],
            'Gamma_Call': ['mean', 'std', 'min', 'max'],
            'Vega_Call': ['mean', 'std', 'min', 'max'],
            'Call_Price': ['mean', 'std', 'min', 'max'],
            'Put_Price': ['mean', 'std', 'min', 'max']
        })
        
        # Flatten column names
        daily_features.columns = [f'{col[0]}_{col[1]}' for col in daily_features.columns]
        daily_features = daily_features.reset_index()
        
        # Add skewness and kurtosis separately
        for col in ['Implied Volatility_Call', 'Implied Volatility_Put']:
            skew_vals = df.groupby('Snapshot_Date')[col].skew().reset_index()
            skew_vals.columns = ['Snapshot_Date', f'{col}_skew']
            daily_features = daily_features.merge(skew_vals, on='Snapshot_Date', how='left')
            
            kurt_vals = df.groupby('Snapshot_Date')[col].apply(lambda x: x.kurtosis()).reset_index()
            kurt_vals.columns = ['Snapshot_Date', f'{col}_kurtosis']
            daily_features = daily_features.merge(kurt_vals, on='Snapshot_Date', how='left')
        
        # Merge back to main dataset
        df = df.merge(daily_features, on='Snapshot_Date', how='left', suffixes=('', '_daily'))
        
        return df
    
    def create_volatility_smile_features(self, df):
        """Create volatility smile/skew features"""
        print("Creating volatility smile features...")
        
        # Volatility smile curvature
        df['IV_Smile_Curvature'] = df['Implied Volatility_Call'] - df['Implied Volatility_Put']
        
        # Moneyness-adjusted IV
        df['IV_Call_Moneyness_Adj'] = df['Implied Volatility_Call'] / (df['Moneyness'] + 1e-8)
        df['IV_Put_Moneyness_Adj'] = df['Implied Volatility_Put'] / (df['Moneyness'] + 1e-8)
        
        # Volatility skew (difference between OTM and ITM)
        df['IV_Skew'] = df['Implied Volatility_Put'] - df['Implied Volatility_Call']
        
        # Term structure slope (if we had multiple expiries, this would be more meaningful)
        # For now, create a proxy using time to expiry
        df['IV_Term_Structure_Proxy'] = df['Implied Volatility_Call'] / (df['Time_to_Expiration_Days'] + 1e-8)
        
        return df
    
    def create_targets(self, df):
        """Create forward-looking targets (methodologically correct)"""
        print("Creating targets...")
        
        # Get daily data for target calculation
        daily_data = df.groupby('Snapshot_Date').agg({
            'Underlying_Price': 'first'
        }).reset_index()
        
        # Calculate daily returns
        daily_data['SPY_Return'] = daily_data['Underlying_Price'].pct_change(1)
        
        # Forward returns (shift -1 for true future)
        daily_data['SPY_Return_1d'] = daily_data['SPY_Return'].shift(-1)
        daily_data['SPY_Return_5d'] = daily_data['SPY_Return'].rolling(5).sum().shift(-5)
        
        # Forward variance targets (for modeling)
        daily_data['SPY_Var_1d'] = daily_data['SPY_Return_1d'] ** 2
        daily_data['SPY_Var_5d'] = daily_data['SPY_Return'].rolling(5).apply(lambda x: (x ** 2).mean()).shift(-5)
        daily_data['SPY_Var_21d'] = daily_data['SPY_Return'].rolling(21).apply(lambda x: (x ** 2).mean()).shift(-21)
        
        # Forward volatility targets (for interpretation)
        daily_data['SPY_Vol_1d'] = np.sqrt(daily_data['SPY_Var_1d'])
        daily_data['SPY_Vol_5d'] = np.sqrt(daily_data['SPY_Var_5d'])
        daily_data['SPY_Vol_21d'] = np.sqrt(daily_data['SPY_Var_21d'])
        
        # Direction targets
        daily_data['SPY_Direction_1d'] = (daily_data['SPY_Return_1d'] > 0).astype(int)
        daily_data['SPY_Direction_5d'] = (daily_data['SPY_Return_5d'] > 0).astype(int)
        
        # Merge back to main dataset
        df = df.merge(daily_data, on='Snapshot_Date', how='left', suffixes=('', '_target'))
        
        return df
    
    def create_lagged_features(self, df, lag_days=1):
        """Create lagged features to prevent data leakage"""
        print(f"Creating lagged features (lag={lag_days} days)...")
        
        # Get daily data for lagged features
        daily_data = df.groupby('Snapshot_Date').agg({
            'Underlying_Price': 'first',
            'VIX_Level': 'first'
        }).reset_index()
        
        # Calculate daily returns
        daily_data['SPY_Return'] = daily_data['Underlying_Price'].pct_change(1)
        daily_data['VIX_Return'] = daily_data['VIX_Level'].pct_change(1)
        
        # Create lagged versions of key features
        lag_features = ['SPY_Return', 'VIX_Return', 'Underlying_Price', 'VIX_Level']
        for feature in lag_features:
            daily_data[f'{feature}_lag{lag_days}'] = daily_data[feature].shift(lag_days)
        
        # Merge back to main dataset
        df = df.merge(daily_data, on='Snapshot_Date', how='left', suffixes=('', '_lag'))
        
        return df
    
    def clean_data(self, df):
        """Clean and prepare data for ML"""
        print("Cleaning data...")
        
        # Remove rows with missing values in key columns
        initial_rows = len(df)
        
        # Keep only rows with valid targets
        target_cols = ['SPY_Var_1d', 'SPY_Var_5d', 'SPY_Var_21d', 'SPY_Vol_1d', 'SPY_Vol_5d', 'SPY_Vol_21d']
        df = df.dropna(subset=target_cols)
        
        final_rows = len(df)
        print(f"Removed {initial_rows - final_rows:,} rows with missing targets")
        print(f"Final dataset size: {len(df):,} observations")
        
        return df
    
    def get_feature_columns(self, df):
        """Get list of feature columns for ML"""
        # Exclude target columns and metadata
        exclude_cols = ['Snapshot_Date', 'Expiration', 'Strike', 'SYMBOL', 'Source_File',
                       'SPY_Return_1d', 'SPY_Return_5d', 
                       'SPY_Var_1d', 'SPY_Var_5d', 'SPY_Var_21d',
                       'SPY_Vol_1d', 'SPY_Vol_5d', 'SPY_Vol_21d',
                       'SPY_Direction_1d', 'SPY_Direction_5d']
        
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        return feature_cols
    
    def process_data(self, lag_days=1):
        """Main processing pipeline"""
        print("🚀 Starting Options-Specific ML Feature Engineering...")
        
        # Load master dataset
        df = self.load_master_dataset()
        
        # Create option-specific features
        df = self.create_greeks_interactions(df)
        df = self.create_iv_surface_features(df)
        df = self.create_moneyness_features(df)
        df = self.create_expiry_features(df)
        df = self.create_price_features(df)
        df = self.create_cross_sectional_features(df)
        df = self.create_volatility_smile_features(df)
        df = self.create_targets(df)
        df = self.create_lagged_features(df, lag_days)
        
        # Clean data
        df = self.clean_data(df)
        
        # Get feature columns
        feature_cols = self.get_feature_columns(df)
        
        print(f"\n✅ Options-Specific ML Feature Engineering Complete!")
        print(f"📊 Total features created: {len(feature_cols)}")
        print(f"📅 Date range: {df['Snapshot_Date'].min()} to {df['Snapshot_Date'].max()}")
        print(f"📈 Sample features: {feature_cols[:10]}")
        
        return df, feature_cols

if __name__ == "__main__":
    # Initialize feature engineer
    engineer = OptionsMLFeatureEngineer()
    
    # Process data
    df, feature_cols = engineer.process_data(lag_days=1)
    
    # Save enhanced dataset
    output_file = 'options_ml_dataset.parquet'
    df.to_parquet(output_file, index=False)
    print(f"\n💾 Saved options ML dataset to {output_file}")
    
    # Save feature list
    feature_df = pd.DataFrame({'feature': feature_cols})
    feature_df.to_csv('options_ml_feature_list.csv', index=False)
    print(f"💾 Saved feature list to options_ml_feature_list.csv")
    
    print(f"\n🎉 Options-Specific ML Feature Engineering Complete!")
    print(f"📊 Ready for machine learning models with {len(feature_cols)} option-specific features")
    print(f"📈 Dataset size: {len(df):,} records")
