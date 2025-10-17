#!/usr/bin/env python3
"""
Memory-Efficient Volatility Surface Analysis
Processes data in chunks to avoid memory issues
"""

import pandas as pd
import numpy as np
from scipy.stats import skew, kurtosis
import warnings
warnings.filterwarnings('ignore')

class EfficientVolatilitySurfaceAnalyzer:
    def __init__(self):
        self.min_options_per_date = 10
        self.chunk_size = 200000  # Process in smaller chunks
        
    def create_volatility_surface_features_efficient(self, input_file, output_file):
        """Create volatility surface features efficiently using streaming"""
        print("🔍 Creating volatility surface features (memory-efficient)...")
        
        import pyarrow.parquet as pq
        
        # Read the parquet file in streaming mode
        parquet_file = pq.ParquetFile(input_file)
        
        # First pass: collect unique dates and their record counts
        print("📊 Analyzing data structure...")
        date_counts = {}
        total_records = 0
        
        for batch in parquet_file.iter_batches(batch_size=self.chunk_size):
            batch_df = batch.to_pandas()
            total_records += len(batch_df)
            
            # Count records per date
            date_counts_batch = batch_df['Snapshot_Date'].value_counts()
            for date, count in date_counts_batch.items():
                date_counts[date] = date_counts.get(date, 0) + count
        
        print(f"Total records: {total_records:,}")
        print(f"Unique dates: {len(date_counts)}")
        
        # Filter dates with sufficient data
        valid_dates = {date: count for date, count in date_counts.items() 
                      if count >= self.min_options_per_date}
        print(f"Dates with sufficient data: {len(valid_dates)}")
        
        # Second pass: process data in chunks and create surface features
        print("🔄 Processing data in chunks...")
        all_surface_features = []
        
        for batch in parquet_file.iter_batches(batch_size=self.chunk_size):
            batch_df = batch.to_pandas()
            
            # Process only dates with sufficient data
            batch_df = batch_df[batch_df['Snapshot_Date'].isin(valid_dates.keys())]
            
            if len(batch_df) == 0:
                continue
            
            # Create surface features for this batch
            batch_surface_features = self._process_batch_for_surface_features(batch_df)
            all_surface_features.append(batch_surface_features)
        
        # Combine all surface features
        if all_surface_features:
            combined_surface_features = pd.concat(all_surface_features, ignore_index=True)
            
            # Aggregate by date (in case same date appears in multiple chunks)
            surface_features_aggregated = combined_surface_features.groupby('Snapshot_Date').agg({
                'IV_Surface_ATM': 'mean',
                'IV_Surface_Skew': 'mean',
                'IV_Surface_Skew_Normalized': 'mean',
                'IV_Surface_Curvature': 'mean',
                'IV_Surface_Asymmetry': 'mean',
                'IV_OTM_Level': 'mean',
                'IV_ITM_Level': 'mean',
                'IV_Term_Slope': 'mean',
                'IV_Term_Slope_Normalized': 'mean',
                'IV_Term_Curvature': 'mean',
                'IV_Short_Term': 'mean',
                'IV_Long_Term': 'mean',
                'IV_Surface_Level': 'mean',
                'IV_Surface_Std': 'mean',
                'IV_Surface_Width': 'mean',
                'IV_Surface_Width_Normalized': 'mean',
                'IV_Surface_Kurtosis': 'mean',
                'IV_Surface_Skewness': 'mean',
                'IV_Surface_VIX_Ratio': 'mean',
                'IV_Surface_VIX_Spread': 'mean',
                'IV_Surface_Regime': lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else 'Unknown',
                'IV_Surface_Stress': 'mean'
            }).reset_index()
        else:
            # Create empty dataframe with correct structure
            surface_features_aggregated = pd.DataFrame(columns=[
                'Snapshot_Date', 'IV_Surface_ATM', 'IV_Surface_Skew', 'IV_Surface_Skew_Normalized',
                'IV_Surface_Curvature', 'IV_Surface_Asymmetry', 'IV_OTM_Level', 'IV_ITM_Level',
                'IV_Term_Slope', 'IV_Term_Slope_Normalized', 'IV_Term_Curvature', 'IV_Short_Term',
                'IV_Long_Term', 'IV_Surface_Level', 'IV_Surface_Std', 'IV_Surface_Width',
                'IV_Surface_Width_Normalized', 'IV_Surface_Kurtosis', 'IV_Surface_Skewness',
                'IV_Surface_VIX_Ratio', 'IV_Surface_VIX_Spread', 'IV_Surface_Regime', 'IV_Surface_Stress'
            ])
        
        # Third pass: merge surface features back to original data
        print("🔗 Merging surface features back to dataset...")
        final_chunks = []
        
        for batch in parquet_file.iter_batches(batch_size=self.chunk_size):
            batch_df = batch.to_pandas()
            
            # Merge with surface features
            batch_with_surface = batch_df.merge(surface_features_aggregated, on='Snapshot_Date', how='left')
            final_chunks.append(batch_with_surface)
        
        # Combine all chunks
        print("📦 Combining final dataset...")
        final_df = pd.concat(final_chunks, ignore_index=True)
        
        # Save the enhanced dataset
        print(f"💾 Saving enhanced dataset to {output_file}...")
        final_df.to_parquet(output_file, index=False)
        
        print(f"✅ Enhanced dataset saved!")
        print(f"Final dataset: {len(final_df):,} rows, {len(final_df.columns)} columns")
        
        # Show new surface features
        surface_cols = [col for col in final_df.columns if 'Surface' in col or 'Term' in col]
        print(f"\n📊 New Volatility Surface Features ({len(surface_cols)}):")
        for col in surface_cols:
            print(f"  - {col}")
        
        return final_df
    
    def _process_batch_for_surface_features(self, batch_df):
        """Process a batch of data to create surface features"""
        surface_features = []
        
        # Process each date in the batch
        for date in batch_df['Snapshot_Date'].unique():
            date_data = batch_df[batch_df['Snapshot_Date'] == date]
            
            if len(date_data) < self.min_options_per_date:
                continue
            
            # Create surface features for this date
            date_features = self._analyze_volatility_surface(date_data)
            surface_features.append(date_features)
        
        if surface_features:
            return pd.concat(surface_features, ignore_index=True)
        else:
            return pd.DataFrame()
    
    def _analyze_volatility_surface(self, date_data):
        """Analyze volatility surface for a single date"""
        date = date_data['Snapshot_Date'].iloc[0]
        
        # 1. IV Smile Analysis
        smile_features = self._analyze_iv_smile(date_data)
        
        # 2. Term Structure Analysis
        term_features = self._analyze_term_structure(date_data)
        
        # 3. Surface Level and Shape
        level_features = self._analyze_surface_level(date_data)
        
        # 4. Surface Dynamics
        dynamics_features = self._analyze_surface_dynamics(date_data)
        
        # Combine all features
        features = pd.DataFrame({
            'Snapshot_Date': [date],
            **smile_features,
            **term_features,
            **level_features,
            **dynamics_features
        })
        
        return features
    
    def _analyze_iv_smile(self, date_data):
        """Analyze IV smile/smirk patterns (optimized for 0.7-1.3 moneyness range)"""
        # ATM IV (closest to moneyness = 1)
        atm_data = date_data.iloc[(date_data['Moneyness'] - 1.0).abs().argsort()[:5]]
        atm_iv = atm_data['Implied Volatility_Call'].mean()
        
        # OTM vs ITM IV (optimized for 0.7-1.3 range)
        otm_data = date_data[date_data['Moneyness'] < 0.98]
        itm_data = date_data[date_data['Moneyness'] > 1.02]
        
        otm_iv = otm_data['Implied Volatility_Call'].mean() if len(otm_data) > 0 else np.nan
        itm_iv = itm_data['Implied Volatility_Call'].mean() if len(itm_data) > 0 else np.nan
        
        # Smile measures
        iv_skew = otm_iv - itm_iv if not np.isnan(otm_iv) and not np.isnan(itm_iv) else np.nan
        iv_skew_normalized = iv_skew / atm_iv if not np.isnan(iv_skew) and not np.isnan(atm_iv) else np.nan
        
        # Smile curvature and asymmetry
        smile_curvature = self._calculate_smile_curvature(date_data)
        smile_asymmetry = self._calculate_smile_asymmetry(date_data)
        
        return {
            'IV_Surface_ATM': atm_iv,
            'IV_Surface_Skew': iv_skew,
            'IV_Surface_Skew_Normalized': iv_skew_normalized,
            'IV_Surface_Curvature': smile_curvature,
            'IV_Surface_Asymmetry': smile_asymmetry,
            'IV_OTM_Level': otm_iv,
            'IV_ITM_Level': itm_iv
        }
    
    def _analyze_term_structure(self, date_data):
        """Analyze IV term structure"""
        # Term structure slope (short vs long term)
        short_term = date_data[date_data['Time_to_Expiration_Days'] <= 30]
        long_term = date_data[date_data['Time_to_Expiration_Days'] > 60]
        
        short_iv = short_term['Implied Volatility_Call'].mean() if len(short_term) > 0 else np.nan
        long_iv = long_term['Implied Volatility_Call'].mean() if len(long_term) > 0 else np.nan
        
        term_slope = long_iv - short_iv if not np.isnan(long_iv) and not np.isnan(short_iv) else np.nan
        term_slope_normalized = term_slope / short_iv if not np.isnan(term_slope) and not np.isnan(short_iv) else np.nan
        
        # Term structure curvature
        term_curvature = self._calculate_term_curvature(date_data)
        
        return {
            'IV_Term_Slope': term_slope,
            'IV_Term_Slope_Normalized': term_slope_normalized,
            'IV_Term_Curvature': term_curvature,
            'IV_Short_Term': short_iv,
            'IV_Long_Term': long_iv
        }
    
    def _analyze_surface_level(self, date_data):
        """Analyze overall surface level and characteristics"""
        # Overall surface level
        surface_level = date_data['Implied Volatility_Call'].mean()
        surface_std = date_data['Implied Volatility_Call'].std()
        
        # Surface width (range of IVs)
        surface_width = date_data['Implied Volatility_Call'].max() - date_data['Implied Volatility_Call'].min()
        surface_width_normalized = surface_width / surface_level if surface_level > 0 else np.nan
        
        # Surface kurtosis and skewness
        iv_values = date_data['Implied Volatility_Call'].dropna()
        if len(iv_values) > 3:
            surface_kurtosis = kurtosis(iv_values)
            surface_skewness = skew(iv_values)
        else:
            surface_kurtosis = np.nan
            surface_skewness = np.nan
        
        return {
            'IV_Surface_Level': surface_level,
            'IV_Surface_Std': surface_std,
            'IV_Surface_Width': surface_width,
            'IV_Surface_Width_Normalized': surface_width_normalized,
            'IV_Surface_Kurtosis': surface_kurtosis,
            'IV_Surface_Skewness': surface_skewness
        }
    
    def _analyze_surface_dynamics(self, date_data):
        """Analyze surface dynamics and regime classification"""
        # VIX vs IV surface relationship
        vix_level = date_data['VIX_Level'].iloc[0] if 'VIX_Level' in date_data.columns else np.nan
        surface_level = date_data['Implied Volatility_Call'].mean()
        
        vix_iv_ratio = vix_level / surface_level if not np.isnan(vix_level) and surface_level > 0 else np.nan
        vix_iv_spread = vix_level - surface_level if not np.isnan(vix_level) else np.nan
        
        # Surface regime classification
        surface_regime = self._classify_surface_regime(date_data, vix_level)
        
        # Surface stress indicators
        surface_stress = self._calculate_surface_stress(date_data)
        
        return {
            'IV_Surface_VIX_Ratio': vix_iv_ratio,
            'IV_Surface_VIX_Spread': vix_iv_spread,
            'IV_Surface_Regime': surface_regime,
            'IV_Surface_Stress': surface_stress
        }
    
    def _calculate_smile_curvature(self, date_data):
        """Calculate smile curvature using second derivative approximation"""
        try:
            # Sort by moneyness
            sorted_data = date_data.sort_values('Moneyness')
            if len(sorted_data) < 5:
                return np.nan
            
            # ATM IV (closest to moneyness = 1)
            atm_idx = np.argmin(np.abs(sorted_data['Moneyness'] - 1.0))
            atm_iv = sorted_data['Implied Volatility_Call'].iloc[atm_idx]
            
            # OTM and ITM IV
            otm_data = sorted_data[sorted_data['Moneyness'] < 0.98]
            itm_data = sorted_data[sorted_data['Moneyness'] > 1.02]
            
            otm_iv = otm_data['Implied Volatility_Call'].mean() if len(otm_data) > 0 else np.nan
            itm_iv = itm_data['Implied Volatility_Call'].mean() if len(itm_data) > 0 else np.nan
            
            if np.isnan(otm_iv) or np.isnan(itm_iv):
                return np.nan
            
            # Curvature as deviation from linear
            linear_iv = (otm_iv + itm_iv) / 2
            curvature = (atm_iv - linear_iv) / atm_iv if atm_iv > 0 else np.nan
            
            return curvature
        except:
            return np.nan
    
    def _calculate_smile_asymmetry(self, date_data):
        """Calculate smile asymmetry (put-call skew)"""
        try:
            # Put-call IV difference
            put_call_diff = date_data['Implied Volatility_Put'].mean() - date_data['Implied Volatility_Call'].mean()
            call_iv = date_data['Implied Volatility_Call'].mean()
            
            asymmetry = put_call_diff / call_iv if call_iv > 0 else np.nan
            return asymmetry
        except:
            return np.nan
    
    def _calculate_term_curvature(self, date_data):
        """Calculate term structure curvature"""
        try:
            # Group by time buckets and calculate mean IV
            time_buckets = [7, 30, 60, 90, 180]
            bucket_ivs = []
            
            for bucket in time_buckets:
                bucket_data = date_data[
                    (date_data['Time_to_Expiration_Days'] >= bucket * 0.8) & 
                    (date_data['Time_to_Expiration_Days'] <= bucket * 1.2)
                ]
                if len(bucket_data) > 0:
                    bucket_ivs.append(bucket_data['Implied Volatility_Call'].mean())
                else:
                    bucket_ivs.append(np.nan)
            
            # Calculate curvature as deviation from linear trend
            valid_ivs = [iv for iv in bucket_ivs if not np.isnan(iv)]
            if len(valid_ivs) < 3:
                return np.nan
            
            # Simple curvature: middle point vs average of endpoints
            if len(valid_ivs) >= 3:
                mid_iv = valid_ivs[len(valid_ivs)//2]
                end_avg = (valid_ivs[0] + valid_ivs[-1]) / 2
                curvature = (mid_iv - end_avg) / end_avg if end_avg > 0 else np.nan
                return curvature
            
            return np.nan
        except:
            return np.nan
    
    def _classify_surface_regime(self, date_data, vix_level):
        """Classify surface regime based on VIX and surface characteristics"""
        try:
            surface_level = date_data['Implied Volatility_Call'].mean()
            surface_skew = self._calculate_smile_asymmetry(date_data)
            
            # Regime classification
            if np.isnan(vix_level) or np.isnan(surface_level):
                return 'Unknown'
            
            if vix_level < 15:
                if surface_skew > 0.1:
                    return 'Low_Vol_Put_Skew'
                else:
                    return 'Low_Vol_Normal'
            elif vix_level < 25:
                if surface_skew > 0.15:
                    return 'Medium_Vol_Put_Skew'
                else:
                    return 'Medium_Vol_Normal'
            else:
                if surface_skew > 0.2:
                    return 'High_Vol_Put_Skew'
                else:
                    return 'High_Vol_Normal'
        except:
            return 'Unknown'
    
    def _calculate_surface_stress(self, date_data):
        """Calculate surface stress indicators"""
        try:
            # Multiple stress indicators
            surface_std = date_data['Implied Volatility_Call'].std()
            surface_level = date_data['Implied Volatility_Call'].mean()
            
            # Relative standard deviation
            rel_std = surface_std / surface_level if surface_level > 0 else np.nan
            
            # Extreme IV values
            extreme_iv_ratio = np.sum(date_data['Implied Volatility_Call'] > surface_level * 1.5) / len(date_data)
            
            # Combined stress score
            stress_score = rel_std + extreme_iv_ratio
            
            return stress_score
        except:
            return np.nan

def add_volatility_surface_efficient():
    """Add volatility surface analysis efficiently"""
    print("🔍 Adding Volatility Surface Analysis (Memory-Efficient)...")
    
    input_file = 'options_ml_dataset_option_level_full_forward_targets.parquet'
    output_file = 'options_ml_dataset_with_volatility_surface.parquet'
    
    # Create analyzer
    analyzer = EfficientVolatilitySurfaceAnalyzer()
    
    # Process data
    enhanced_df = analyzer.create_volatility_surface_features_efficient(input_file, output_file)
    
    return enhanced_df

if __name__ == "__main__":
    add_volatility_surface_efficient()
