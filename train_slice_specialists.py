"""
Train Slice Specialists - Focused models for promising slices
Based on baseline slice diagnostics, train specialists for:
- VIX Low regime (Vol/Var 5d with RF, Direction 5d with XGB)
- Expiry 1m bucket (Vol 1d/5d with RF)  
- OTM moneyness (Vol/Var 5d with RF)
"""

import pandas as pd
import numpy as np
from models.ml.options_ml_models_oos_enhanced_clean import OptionsMLModelsOOS

def main():
    print("🎯 Training Slice Specialists")
    print("=" * 50)
    
    # Load the model and data
    model = OptionsMLModelsOOS()
    df = model.load_options_data()
    
    if df is None:
        print("❌ Failed to load data")
        return
    
    print(f"📊 Loaded {len(df):,} records")
    print(f"📅 Date range: {df['Snapshot_Date'].min()} to {df['Snapshot_Date'].max()}")
    
    # Check slice availability
    print(f"\n🔍 Slice availability:")
    print(f"  VIX Low: {df['VIX_Regime'].value_counts().get('Low', 0):,} records")
    print(f"  Expiry 1m: {df['Expiry_Bucket'].value_counts().get('1m', 0):,} records") 
    print(f"  OTM (Moneyness < 0.95): {(df['Moneyness'] < 0.95).sum():,} records")
    
    all_specialists = {}
    
    # ---- S1: VIX Low specialists ----
    print(f"\n{'='*20} VIX LOW SPECIALISTS {'='*20}")
    mask_vix_low = (df['VIX_Regime'] == 'Low')
    mask_vix_low.name = 'VIX_Low'
    
    # Vol/Var with RF (uncapped for slice)
    print(f"\n--- RF Vol/Var specialists on VIX Low ---")
    res_vix_rf = model.run_slice_specialist(
        df, mask_vix_low, 
        targets=[('SPY_Vol_5d', 5), ('SPY_Var_5d', 5)],
        model_types=('rf',),
        train_cap=None,  # uncapped for slice
        test_cap=None
    )
    all_specialists.update(res_vix_rf)
    
    # Direction with XGB (uncapped for slice)
    print(f"\n--- XGB Direction specialist on VIX Low ---")
    res_vix_xgb = model.run_slice_specialist(
        df, mask_vix_low,
        targets=[('SPY_Direction_5d', 5)],
        model_types=('xgb',),
        train_cap=None,  # uncapped for slice
        test_cap=None
    )
    all_specialists.update(res_vix_xgb)
    
    # ---- S2: Expiry 1m specialists ----
    print(f"\n{'='*20} EXPIRY 1M SPECIALISTS {'='*20}")
    mask_exp_1m = (df['Expiry_Bucket'] == '1m')
    mask_exp_1m.name = 'Expiry_1m'
    
    print(f"\n--- RF Vol specialists on Expiry 1m ---")
    res_exp_rf = model.run_slice_specialist(
        df, mask_exp_1m,
        targets=[('SPY_Vol_1d', 1), ('SPY_Vol_5d', 5)],
        model_types=('rf',),
        train_cap=2000,  # reasonable cap for 1m slice
        test_cap=None
    )
    all_specialists.update(res_exp_rf)
    
    # ---- S3: OTM specialists ----
    print(f"\n{'='*20} OTM SPECIALISTS {'='*20}")
    mask_otm = (df['Moneyness'] < 0.95)
    mask_otm.name = 'OTM'
    
    print(f"\n--- RF Vol/Var specialists on OTM ---")
    res_otm_rf = model.run_slice_specialist(
        df, mask_otm,
        targets=[('SPY_Vol_5d', 5), ('SPY_Var_5d', 5)],
        model_types=('rf',),
        train_cap=None,  # uncapped for slice
        test_cap=None
    )
    all_specialists.update(res_otm_rf)
    
    # Save all specialist results
    print(f"\n{'='*20} SAVING RESULTS {'='*20}")
    if all_specialists:
        model.save_results(all_specialists, output_dir='results_specialists')
        model.summarize_slices(all_specialists, outdir='results_specialists')
        model.create_diagnostic_plots(all_specialists, output_dir='results_specialists')
        
        print(f"\n🎉 Slice specialists completed successfully!")
        print(f"📊 Trained {len(all_specialists)} specialist models:")
        for model_name, result in all_specialists.items():
            if 'dir' in result['target'].lower():
                print(f"  {model_name}: Accuracy={result['accuracy']:.3f}, AUC={result['auc']:.3f}")
            else:
                qlike_str = f", QLIKE={result['qlike']:.3f}" if result['qlike'] is not None else ""
                print(f"  {model_name}: R²={result['r2']:.3f}{qlike_str}")
        
        print(f"\n📁 Results saved to 'results_specialists/' directory")
        print(f"🔍 Compare with baseline slice metrics to identify winners")
    else:
        print("❌ No specialist models were successfully trained")

if __name__ == "__main__":
    main()
