"""
Create Master Dataset from Processed Options Files
Combines all 6 processed files into a single master dataset
"""

import pandas as pd
import numpy as np
import os
import pyarrow as pa
import pyarrow.parquet as pq
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class MasterDatasetCreator:
    def __init__(self):
        self.master_df = None
        
    def optimize_dtypes(self, df):
        """Optimize data types for memory efficiency"""
        print("Optimizing data types...")
        
        # Convert float64 to float32 where possible
        float_cols = df.select_dtypes(include=['float64']).columns
        for col in float_cols:
            if col not in ['Underlying_Price', 'Strike_Price', 'Implied_Volatility']:
                df[col] = pd.to_numeric(df[col], downcast='float')
        
        # Convert int64 to int32 where possible
        int_cols = df.select_dtypes(include=['int64']).columns
        for col in int_cols:
            if col not in ['Time_to_Expiry']:
                df[col] = pd.to_numeric(df[col], downcast='integer')
        
        # Convert object columns to category where appropriate
        obj_cols = df.select_dtypes(include=['object']).columns
        for col in obj_cols:
            if col in ['Expiry_Bucket', 'Option_Type']:
                df[col] = df[col].astype('category')
        
        print("✓ Data types optimized")
        return df
    
    def load_and_combine_files(self, file_list, chunk_size=100000):
        """Load and combine files in chunks to manage memory"""
        print(f"Loading and combining {len(file_list)} files...")
        
        combined_chunks = []
        total_records = 0
        
        for i, file_path in enumerate(file_list):
            if not os.path.exists(file_path):
                print(f"File not found: {file_path}")
                continue
            
            print(f"Loading {file_path}...")
            
            try:
                # Load file in chunks
                file_chunks = []
                for chunk in pd.read_csv(file_path, chunksize=chunk_size):
                    file_chunks.append(chunk)
                    total_records += len(chunk)
                
                # Combine chunks from this file
                if file_chunks:
                    file_df = pd.concat(file_chunks, ignore_index=True)
                    combined_chunks.append(file_df)
                    print(f"  ✓ Loaded {len(file_df):,} records")
                
            except Exception as e:
                print(f"  ✗ Error loading {file_path}: {e}")
                continue
        
        if not combined_chunks:
            print("No files loaded successfully")
            return None
        
        # Combine all files
        print("Combining all files...")
        self.master_df = pd.concat(combined_chunks, ignore_index=True)
        
        print(f"✓ Combined dataset: {len(self.master_df):,} records")
        return self.master_df
    
    def clean_and_validate(self, df):
        """Clean and validate the combined dataset"""
        print("Cleaning and validating dataset...")
        
        initial_count = len(df)
        
        # Remove duplicates
        df = df.drop_duplicates()
        
        # Sort by date
        df['Snapshot_Date'] = pd.to_datetime(df['Snapshot_Date'])
        df = df.sort_values('Snapshot_Date').reset_index(drop=True)
        
        # Remove rows with critical missing values
        critical_cols = ['Snapshot_Date', 'Underlying_Price', 'Strike_Price', 'Implied_Volatility']
        df = df.dropna(subset=critical_cols)
        
        # Remove rows with invalid values
        df = df[df['Underlying_Price'] > 0]
        df = df[df['Strike_Price'] > 0]
        df = df[df['Implied_Volatility'] > 0]
        
        final_count = len(df)
        print(f"✓ Dataset cleaned: {initial_count:,} → {final_count:,} records ({final_count/initial_count:.1%} retained)")
        
        return df
    
    def create_summary_stats(self, df):
        """Create summary statistics for the master dataset"""
        print("Creating summary statistics...")
        
        summary = {
            'total_records': len(df),
            'date_range': {
                'start': df['Snapshot_Date'].min(),
                'end': df['Snapshot_Date'].max()
            },
            'unique_dates': df['Snapshot_Date'].nunique(),
            'unique_expiry_buckets': df['Expiry_Bucket'].nunique(),
            'expiry_bucket_counts': df['Expiry_Bucket'].value_counts().to_dict(),
            'underlying_price_stats': {
                'mean': df['Underlying_Price'].mean(),
                'std': df['Underlying_Price'].std(),
                'min': df['Underlying_Price'].min(),
                'max': df['Underlying_Price'].max()
            },
            'implied_volatility_stats': {
                'mean': df['Implied_Volatility'].mean(),
                'std': df['Implied_Volatility'].std(),
                'min': df['Implied_Volatility'].min(),
                'max': df['Implied_Volatility'].max()
            },
            'moneyness_stats': {
                'mean': df['Moneyness'].mean(),
                'std': df['Moneyness'].std(),
                'min': df['Moneyness'].min(),
                'max': df['Moneyness'].max()
            }
        }
        
        # Save summary to CSV
        summary_df = pd.DataFrame([summary])
        summary_df.to_csv('master_dataset_summary.csv', index=False)
        
        print("✓ Summary statistics created and saved")
        return summary
    
    def save_master_dataset(self, df, output_file='master_options_dataset.parquet'):
        """Save the master dataset in Parquet format"""
        print(f"Saving master dataset to {output_file}...")
        
        try:
            # Save as Parquet for efficiency
            df.to_parquet(output_file, index=False, compression='snappy')
            
            # Also save as CSV for compatibility
            csv_file = output_file.replace('.parquet', '.csv')
            df.to_csv(csv_file, index=False)
            
            print(f"✓ Master dataset saved:")
            print(f"  Parquet: {output_file}")
            print(f"  CSV: {csv_file}")
            
            # Check file sizes
            parquet_size = os.path.getsize(output_file) / (1024**3)  # GB
            csv_size = os.path.getsize(csv_file) / (1024**3)  # GB
            
            print(f"  Parquet size: {parquet_size:.2f} GB")
            print(f"  CSV size: {csv_size:.2f} GB")
            print(f"  Compression ratio: {csv_size/parquet_size:.1f}x")
            
            return True
            
        except Exception as e:
            print(f"✗ Error saving dataset: {e}")
            return False
    
    def create_master_dataset(self):
        """Create the master dataset from all processed files"""
        print("CREATING MASTER OPTIONS DATASET")
        print("="*80)
        
        # Define input files
        input_files = [
            'improved_processed_options_part1.csv',
            'improved_processed_options_part2.csv',
            'improved_processed_options_part3.csv',
            'improved_processed_options_part4.csv',
            'improved_processed_options_part5.csv',
            'improved_processed_options_part6.csv'
        ]
        
        # Check which files exist
        existing_files = [f for f in input_files if os.path.exists(f)]
        
        if not existing_files:
            print("No processed files found. Please run improved_options_processing.py first.")
            return False
        
        print(f"Found {len(existing_files)} processed files:")
        for file in existing_files:
            print(f"  ✓ {file}")
        
        # Load and combine files
        master_df = self.load_and_combine_files(existing_files)
        
        if master_df is None:
            print("Failed to load files")
            return False
        
        # Clean and validate
        master_df = self.clean_and_validate(master_df)
        
        # Optimize data types
        master_df = self.optimize_dtypes(master_df)
        
        # Create summary statistics
        summary = self.create_summary_stats(master_df)
        
        # Save master dataset
        success = self.save_master_dataset(master_df)
        
        if success:
            print(f"\n{'='*80}")
            print("MASTER DATASET CREATION COMPLETE")
            print(f"{'='*80}")
            print(f"Total records: {len(master_df):,}")
            print(f"Date range: {master_df['Snapshot_Date'].min()} to {master_df['Snapshot_Date'].max()}")
            print(f"Unique dates: {master_df['Snapshot_Date'].nunique():,}")
            print(f"Expiry buckets: {master_df['Expiry_Bucket'].nunique()}")
            print(f"Files processed: {len(existing_files)}")
            
            return True
        else:
            print("Failed to save master dataset")
            return False

def run_master_dataset_creation():
    """Run master dataset creation"""
    creator = MasterDatasetCreator()
    creator.create_master_dataset()

if __name__ == "__main__":
    run_master_dataset_creation()
