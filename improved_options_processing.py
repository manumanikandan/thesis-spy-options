"""
Improved Options Data Processing with VIX Integration
Processes options data with moneyness calculation and VIX features
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class ImprovedOptionsProcessor:
    def __init__(self):
        self.processed_files = []
        
    def load_vix_data(self):
        """Load VIX data from the raw data file"""
        vix_file = 'data_collection/raw/vix_data.csv'
        if not os.path.exists(vix_file):
            print(f"VIX data file not found: {vix_file}")
            return None
        
        # Load VIX data (skip first 3 rows, use first column as Date and second as VIX_Level)
        vix_df = pd.read_csv(vix_file, skiprows=3, header=None)
        vix_df = vix_df[[0, 1]].copy()  # First two columns
        vix_df.columns = ['Date', 'VIX_Level']
        vix_df['Date'] = pd.to_datetime(vix_df['Date'])
        vix_df = vix_df.sort_values('Date').reset_index(drop=True)
        
        # Create VIX-based features
        vix_df['VIX_Change_1d'] = vix_df['VIX_Level'].pct_change(1)
        vix_df['VIX_Change_5d'] = vix_df['VIX_Level'].pct_change(5)
        vix_df['VIX_Change_21d'] = vix_df['VIX_Level'].pct_change(21)
        
        # Moving averages
        vix_df['VIX_MA_5d'] = vix_df['VIX_Level'].rolling(5).mean()
        vix_df['VIX_MA_21d'] = vix_df['VIX_Level'].rolling(21).mean()
        
        # Volatility of VIX
        vix_df['VIX_Vol_5d'] = vix_df['VIX_Change_1d'].rolling(5).std()
        vix_df['VIX_Vol_21d'] = vix_df['VIX_Change_1d'].rolling(21).std()
        
        # Rolling z-scores
        vix_df['VIX_Z_21d'] = (vix_df['VIX_Level'] - vix_df['VIX_Level'].rolling(21).mean()) / vix_df['VIX_Level'].rolling(21).std(ddof=0)
        vix_df['VIX_Z_63d'] = (vix_df['VIX_Level'] - vix_df['VIX_Level'].rolling(63).mean()) / vix_df['VIX_Level'].rolling(63).std(ddof=0)
        
        # Regime indicators
        vix_df['VIX_Low'] = (vix_df['VIX_Level'] < 15).astype(int)
        vix_df['VIX_Medium'] = ((vix_df['VIX_Level'] >= 15) & (vix_df['VIX_Level'] < 25)).astype(int)
        vix_df['VIX_High'] = ((vix_df['VIX_Level'] >= 25) & (vix_df['VIX_Level'] < 35)).astype(int)
        vix_df['VIX_Extreme'] = (vix_df['VIX_Level'] >= 35).astype(int)
        
        return vix_df
    
    def calculate_moneyness(self, df):
        """Calculate moneyness and related features"""
        print("Calculating moneyness features...")
        
        # Basic moneyness calculations
        df['Moneyness'] = df['Underlying_Price'] / df['Strike_Price']
        df['Log_Moneyness'] = np.log(df['Moneyness'])
        df['Distance_ATM'] = np.abs(df['Log_Moneyness'])
        
        # Time to expiration
        df['Time_to_Expiry'] = (pd.to_datetime(df['Expiry_Date']) - pd.to_datetime(df['Snapshot_Date'])).dt.days
        
        # Expiry bucketing
        def categorize_expiry(days):
            if days <= 1:
                return '1d'
            elif days <= 7:
                return '1w'
            elif days <= 14:
                return '2w'
            elif days <= 30:
                return '1m'
            elif days <= 90:
                return '3m'
            elif days <= 180:
                return '6m'
            else:
                return '1y'
        
        df['Expiry_Bucket'] = df['Time_to_Expiry'].apply(categorize_expiry)
        
        print("✓ Moneyness features calculated")
        return df
    
    def create_iv_features(self, df):
        """Create implied volatility features"""
        print("Creating implied volatility features...")
        
        # Group by date and expiry bucket to create IV surface features
        iv_features = []
        
        for date in df['Snapshot_Date'].unique():
            date_data = df[df['Snapshot_Date'] == date]
            
            for bucket in date_data['Expiry_Bucket'].unique():
                bucket_data = date_data[date_data['Expiry_Bucket'] == bucket]
                
                if len(bucket_data) < 3:  # Need at least 3 options for meaningful features
                    continue
                
                # ATM IV (closest to moneyness = 1)
                atm_data = bucket_data.iloc[(bucket_data['Distance_ATM']).argsort()[:1]]
                atm_iv = atm_data['Implied_Volatility'].iloc[0] if len(atm_data) > 0 else np.nan
                
                # ITM and OTM IV
                itm_data = bucket_data[bucket_data['Moneyness'] > 1.02]  # ITM
                otm_data = bucket_data[bucket_data['Moneyness'] < 0.98]  # OTM
                
                itm_iv = itm_data['Implied_Volatility'].mean() if len(itm_data) > 0 else np.nan
                otm_iv = otm_data['Implied_Volatility'].mean() if len(otm_data) > 0 else np.nan
                
                # IV Skew (OTM - ITM)
                iv_skew = otm_iv - itm_iv if not np.isnan(otm_iv) and not np.isnan(itm_iv) else np.nan
                
                # Term structure (short vs long term)
                short_term = bucket_data[bucket_data['Time_to_Expiry'] <= 30]
                long_term = bucket_data[bucket_data['Time_to_Expiry'] > 30]
                
                short_iv = short_term['Implied_Volatility'].mean() if len(short_term) > 0 else np.nan
                long_iv = long_term['Implied_Volatility'].mean() if len(long_term) > 0 else np.nan
                term_structure = long_iv - short_iv if not np.isnan(long_iv) and not np.isnan(short_iv) else np.nan
                
                # Add features to the bucket data
                bucket_data = bucket_data.copy()
                bucket_data['IV_ATM'] = atm_iv
                bucket_data['IV_ITM'] = itm_iv
                bucket_data['IV_OTM'] = otm_iv
                bucket_data['IV_Skew'] = iv_skew
                bucket_data['IV_Term_Structure'] = term_structure
                
                iv_features.append(bucket_data)
        
        if iv_features:
            df_with_iv = pd.concat(iv_features, ignore_index=True)
            print("✓ IV surface features created")
        else:
            df_with_iv = df.copy()
            df_with_iv['IV_ATM'] = np.nan
            df_with_iv['IV_ITM'] = np.nan
            df_with_iv['IV_OTM'] = np.nan
            df_with_iv['IV_Skew'] = np.nan
            df_with_iv['IV_Term_Structure'] = np.nan
            print("⚠️  No IV surface features created (insufficient data)")
        
        return df_with_iv
    
    def add_time_series_features(self, df):
        """Add time series features for IV and VIX"""
        print("Adding time series features...")
        
        # Sort by date for time series calculations
        df = df.sort_values(['Snapshot_Date', 'Expiry_Bucket']).reset_index(drop=True)
        
        # IV time series features
        for col in ['IV_ATM', 'IV_ITM', 'IV_OTM', 'IV_Skew', 'IV_Term_Structure']:
            if col in df.columns:
                df[f'{col}_Change_1d'] = df.groupby('Expiry_Bucket')[col].pct_change(1)
                df[f'{col}_Change_5d'] = df.groupby('Expiry_Bucket')[col].pct_change(5)
                df[f'{col}_Change_21d'] = df.groupby('Expiry_Bucket')[col].pct_change(21)
                df[f'{col}_MA_5d'] = df.groupby('Expiry_Bucket')[col].rolling(5).mean().reset_index(0, drop=True)
                df[f'{col}_MA_21d'] = df.groupby('Expiry_Bucket')[col].rolling(21).mean().reset_index(0, drop=True)
                df[f'{col}_Vol_5d'] = df.groupby('Expiry_Bucket')[f'{col}_Change_1d'].rolling(5).std().reset_index(0, drop=True)
                df[f'{col}_Vol_21d'] = df.groupby('Expiry_Bucket')[f'{col}_Change_1d'].rolling(21).std().reset_index(0, drop=True)
        
        print("✓ Time series features added")
        return df
    
    def merge_vix_data(self, df, vix_df):
        """Merge VIX data with options data"""
        print("Merging VIX data...")
        
        # Convert dates to datetime for merging
        df['Snapshot_Date'] = pd.to_datetime(df['Snapshot_Date'])
        vix_df['Date'] = pd.to_datetime(vix_df['Date'])
        
        # Merge on date
        merged_df = pd.merge(df, vix_df, left_on='Snapshot_Date', right_on='Date', how='left')
        
        # Create VIX-IV comparison features
        merged_df['VIX_IV_Ratio'] = merged_df['VIX_Level'] / merged_df['IV_ATM']
        merged_df['VIX_IV_Diff'] = merged_df['VIX_Level'] - merged_df['IV_ATM']
        merged_df['VIX_IV_Spread'] = merged_df['VIX_Level'] - merged_df['IV_ATM']
        
        # Drop the duplicate Date column
        merged_df = merged_df.drop('Date', axis=1)
        
        print("✓ VIX data merged")
        return merged_df
    
    def apply_filters(self, df):
        """Apply data quality filters"""
        print("Applying data quality filters...")
        
        initial_count = len(df)
        
        # Filter for valid moneyness range
        df = df[(df['Moneyness'] >= 0.7) & (df['Moneyness'] <= 1.3)]
        
        # Filter for valid underlying prices
        df = df[df['Underlying_Price'] > 0]
        
        # Filter for valid expiry buckets
        valid_buckets = ['1d', '1w', '2w', '1m', '3m', '6m', '1y']
        df = df[df['Expiry_Bucket'].isin(valid_buckets)]
        
        # Filter for valid time to expiry
        df = df[(df['Time_to_Expiry'] >= 1) & (df['Time_to_Expiry'] <= 365)]
        
        # Add data quality flags instead of removing
        df['Has_Valid_Moneyness'] = ((df['Moneyness'] >= 0.7) & (df['Moneyness'] <= 1.3)).astype(int)
        df['Has_Valid_Underlying'] = (df['Underlying_Price'] > 0).astype(int)
        df['Has_Valid_Expiry'] = df['Expiry_Bucket'].isin(valid_buckets).astype(int)
        
        final_count = len(df)
        print(f"✓ Filters applied: {initial_count:,} → {final_count:,} records ({final_count/initial_count:.1%} retained)")
        
        return df
    
    def process_chunk(self, chunk, vix_df):
        """Process a single chunk of data"""
        print(f"Processing chunk with {len(chunk):,} records...")
        
        # Calculate moneyness
        chunk = self.calculate_moneyness(chunk)
        
        # Create IV features
        chunk = self.create_iv_features(chunk)
        
        # Add time series features
        chunk = self.add_time_series_features(chunk)
        
        # Merge VIX data
        chunk = self.merge_vix_data(chunk, vix_df)
        
        # Apply filters
        chunk = self.apply_filters(chunk)
        
        return chunk
    
    def process_file(self, input_file, output_file, chunk_size=50000):
        """Process a single options file with chunking"""
        print(f"Processing {input_file}...")
        
        # Load VIX data once
        vix_df = self.load_vix_data()
        if vix_df is None:
            print("Failed to load VIX data, processing without VIX features")
            vix_df = pd.DataFrame()
        
        # Process file in chunks
        processed_chunks = []
        
        try:
            for chunk in pd.read_csv(input_file, chunksize=chunk_size):
                print(f"  Processing chunk with {len(chunk):,} records...")
                
                # Process chunk
                processed_chunk = self.process_chunk(chunk, vix_df)
                
                if len(processed_chunk) > 0:
                    processed_chunks.append(processed_chunk)
                
                print(f"  ✓ Chunk processed: {len(processed_chunk):,} valid records")
        
        except Exception as e:
            print(f"Error processing {input_file}: {e}")
            return False
        
        # Combine all processed chunks
        if processed_chunks:
            final_df = pd.concat(processed_chunks, ignore_index=True)
            
            # Sort by date
            final_df = final_df.sort_values('Snapshot_Date').reset_index(drop=True)
            
            # Save processed data
            final_df.to_csv(output_file, index=False)
            
            print(f"✓ File processed: {len(final_df):,} records saved to {output_file}")
            self.processed_files.append(output_file)
            
            return True
        else:
            print(f"✗ No valid data processed from {input_file}")
            return False
    
    def process_all_files(self):
        """Process all options files"""
        print("IMPROVED OPTIONS DATA PROCESSING WITH VIX INTEGRATION")
        print("="*80)
        
        # Define input and output files
        input_files = [
            'options_10y_part1.csv',
            'options_10y_part2.csv',
            'options_10y_part3.csv',
            'options_10y_part4.csv',
            'options_10y_part5.csv',
            'options_10y_part6.csv'
        ]
        
        output_files = [
            'improved_processed_options_part1.csv',
            'improved_processed_options_part2.csv',
            'improved_processed_options_part3.csv',
            'improved_processed_options_part4.csv',
            'improved_processed_options_part5.csv',
            'improved_processed_options_part6.csv'
        ]
        
        successful_files = []
        
        for input_file, output_file in zip(input_files, output_files):
            if os.path.exists(input_file):
                success = self.process_file(input_file, output_file)
                if success:
                    successful_files.append(output_file)
            else:
                print(f"Input file not found: {input_file}")
        
        print(f"\n{'='*80}")
        print("PROCESSING COMPLETE")
        print(f"{'='*80}")
        print(f"Successfully processed {len(successful_files)} files:")
        for file in successful_files:
            print(f"  ✓ {file}")
        
        return successful_files

def run_improved_options_processing():
    """Run improved options data processing"""
    processor = ImprovedOptionsProcessor()
    processor.process_all_files()

if __name__ == "__main__":
    run_improved_options_processing()
