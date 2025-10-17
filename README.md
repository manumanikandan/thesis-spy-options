# Options Volatility Prediction for SPY Movement

## 📋 Overview
Machine learning pipeline for predicting SPY price movements using options volatility data. Compares traditional time-series models (EWMA, PDV) versus options-derived features on 6.9M+ options records (2015-2025).

**Key Finding**: Econometric models show decent performance, with the novel PDV model showing promising results. Machine learning models based on options-derived features show pockets of predictive signals, but need additional model refining and tuning. Computational restrictions leave us with room to improve.

## 🚀 Quick Start


# EWMA model
python models/baseline/ewma_simple_fixed.py

# PDV model 
python models/baseline/pdv_baseline_model.py

# Options ML pipeline
python models/ml/options_ml_models_oos_enhanced_clean.py

# Specialist models
python train_slice_specialists.py
python compare_specialists.py
```

## 🗂️ Main Files

- `models/baseline/ewma_simple_fixed.py` - EWMA baseline
- `models/baseline/pdv_baseline_model.py` - PDV benchmark 
- `models/ml/options_ml_models_oos_enhanced_clean.py` - Options ML pipeline
- `train_slice_specialists.py` - Specialist model training
- `compare_specialists.py` - Specialist model comparison
- `data_preprocessing/options_ml_features.py` - Feature engineering
- `improved_options_processing.py` - Data processing
- `create_master_dataset.py` - Dataset creation
- `add_volatility_surface_efficient.py` - Volatility surface features

## 📚 Complete Research

Full methodology, results, and analysis available in PDF format. 
