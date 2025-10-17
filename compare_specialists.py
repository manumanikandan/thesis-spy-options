"""
Compare Slice Specialists vs Baseline
Identifies winning specialists based on performance improvements
"""

import pandas as pd
import numpy as np
import os

def load_slice_metrics(filepath):
    """Load slice performance metrics from CSV"""
    if not os.path.exists(filepath):
        print(f"❌ File not found: {filepath}")
        return None
    return pd.read_csv(filepath)

def compare_specialists(baseline_file='results/slices/slice_perf_all_targets.csv',
                       specialists_file='results_specialists/slices/slice_perf_all_targets.csv',
                       improvement_thresholds={'r2': 0.05, 'accuracy': 0.02, 'auc': 0.02}):
    """
    Compare specialist performance vs baseline on the same slices
    
    Args:
        baseline_file: Path to baseline slice metrics
        specialists_file: Path to specialist slice metrics  
        improvement_thresholds: Minimum improvements to consider a specialist a winner
    """
    print("🔍 Comparing Slice Specialists vs Baseline")
    print("=" * 50)
    
    # Load metrics
    baseline_df = load_slice_metrics(baseline_file)
    specialists_df = load_slice_metrics(specialists_file)
    
    if baseline_df is None or specialists_df is None:
        return
    
    print(f"📊 Baseline metrics: {len(baseline_df)} records")
    print(f"📊 Specialist metrics: {len(specialists_df)} records")
    
    winners = []
    
    for metric, threshold in improvement_thresholds.items():
        print(f"\n--- Analyzing {metric.upper()} improvements ---")
        base_m = baseline_df[baseline_df['metric'] == metric].copy()
        spec_m = specialists_df[specialists_df['metric'] == metric].copy()
        if base_m.empty or spec_m.empty:
            print(f"  No {metric} data found")
            continue

        joined = spec_m.merge(
            base_m,
            on=['target','model_type','slice_type','slice_value','metric'],
            suffixes=('_spec','_base'),
            how='inner'
        )

        joined['improvement'] = joined['value_spec'] - joined['value_base']
        winners_m = joined[joined['improvement'] >= threshold].copy()

        for _, row in winners_m.iterrows():
            winner_info = {
                'specialist': row['model_target_spec'],
                'target': row['target'],
                'model_type': row['model_type'],
                'slice_type': row['slice_type'],
                'slice_value': row['slice_value'],
                'metric': metric,
                'baseline_value': row['value_base'],
                'specialist_value': row['value_spec'],
                'improvement': row['improvement'],
                'n_dates': row['n_dates_spec'],
            }
            winners.append(winner_info)
            print(f"  ✅ {row['model_target_spec']}: {metric} {row['value_base']:.3f} → {row['value_spec']:.3f} (+{row['improvement']:.3f})")
        
        # Show non-winners for context
        non_winners = joined[joined['improvement'] < threshold]
        for _, row in non_winners.iterrows():
            print(f"  ❌ {row['model_target_spec']}: {metric} {row['value_base']:.3f} → {row['value_spec']:.3f} (+{row['improvement']:.3f}) [below threshold]")
    
    # Summary
    print(f"\n{'='*20} WINNER SUMMARY {'='*20}")
    if winners:
        winners_df = pd.DataFrame(winners)
        print(f"🏆 Found {len(winners)} winning specialists:")
        
        for _, winner in winners_df.iterrows():
            print(f"  {winner['specialist']}: {winner['metric']} +{winner['improvement']:.3f} ({winner['slice_type']}={winner['slice_value']})")
        
        # Save winners summary
        winners_file = 'results_specialists/specialist_winners.csv'
        winners_df.to_csv(winners_file, index=False)
        print(f"\n📁 Winners saved to {winners_file}")
        
        # Recommend routing strategy
        print(f"\n🎯 Recommended routing strategy:")
        print(f"  1. OTM ∩ VIX Low → OTM specialist (most specific)")
        print(f"  2. VIX Low → VIX Low specialist") 
        print(f"  3. OTM → OTM specialist")
        print(f"  4. Default → Generalist model")
        
    else:
        print("❌ No specialists met the improvement thresholds")
        print("💡 Consider lowering thresholds or training on different slices")
    
    return winners

def main():
    # Check if baseline results exist
    if not os.path.exists('results/slices/slice_perf_all_targets.csv'):
        print("❌ Baseline slice metrics not found. Run the main model first.")
        return
    
    if not os.path.exists('results_specialists/slices/slice_perf_all_targets.csv'):
        print("❌ Specialist slice metrics not found. Run train_slice_specialists.py first.")
        return
    
    winners = compare_specialists()
    
    if winners:
        print(f"\n🎉 Analysis complete! {len(winners)} specialists ready for deployment.")
    else:
        print(f"\n💡 No clear winners found. Consider adjusting thresholds or slice selection.")

if __name__ == "__main__":
    main()
