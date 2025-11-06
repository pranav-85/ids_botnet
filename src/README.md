# IDS Botnet Detection - Model Training

This directory contains scripts for training machine learning models to detect botnet traffic in network data.

## 📁 Files Overview

- **`train_models.py`** - Main training script with comprehensive model training pipeline
- **`run_training.py`** - Simple runner script for easy model training
- **`config.json`** - Configuration file for hyperparameters and training settings
- **`requirements.txt`** - Additional dependencies needed for training
- **`README.md`** - This file

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install xgboost lightgbm scikit-learn
```

### 2. Train All Models (Recommended)
```bash
python run_training.py
```

### 3. Fast Training (No Hyperparameter Tuning)
```bash
python run_training.py --fast
```

### 4. Train Specific Models
```bash
python run_training.py --models rf xgb lgb
```

## 🤖 Available Models

1. **Random Forest Classifier**
   - Ensemble method with multiple decision trees
   - Good baseline performance
   - Feature importance available

2. **XGBoost Classifier**
   - Gradient boosting with advanced optimization
   - Often achieves best performance
   - Handles missing values well

3. **LightGBM Classifier**
   - Fast gradient boosting framework
   - Memory efficient
   - Good for large datasets

4. **Support Vector Machine (SVM)**
   - Kernel-based classification
   - Good for high-dimensional data
   - May be slower on large datasets

5. **Gradient Boosting Classifier**
   - Traditional gradient boosting
   - Good interpretability
   - Solid baseline performance

## 📊 Model Evaluation

Each model is evaluated using:
- **Accuracy**: Overall classification accuracy
- **Precision**: Positive predictive value
- **Recall**: Sensitivity/True positive rate
- **F1-Score**: Harmonic mean of precision and recall
- **ROC AUC**: Area under ROC curve
- **Cross-Validation**: K-fold CV scores

## 📁 Output Structure

After training, the following files are created:

```
../models/
├── random_forest_model.pkl
├── xgboost_model.pkl
├── lightgbm_model.pkl
├── svm_model.pkl
└── gradient_boosting_model.pkl

../results/
├── random_forest_classification_report.txt
├── xgboost_classification_report.txt
├── lightgbm_classification_report.txt
├── svm_classification_report.txt
├── gradient_boosting_classification_report.txt
├── model_comparison_summary.txt
└── model_results.json
```

## ⚙️ Configuration

Edit `config.json` to customize:

### Training Parameters
```json
{
  "training": {
    "cv_folds": 5,           // Cross-validation folds
    "random_state": 42,      // Reproducibility
    "n_jobs": -1,           // Parallel processing
    "scoring": "f1"         // Optimization metric
  }
}
```

### Hyperparameter Grids
```json
{
  "hyperparameters": {
    "random_forest": {
      "n_estimators": [100, 200, 300],
      "max_depth": [10, 20, 30, null],
      "min_samples_split": [2, 5, 10]
    }
  }
}
```

## 🔧 Advanced Usage

### Command Line Options

```bash
# Use custom configuration
python run_training.py --config my_config.json

# Use custom data directory
python run_training.py --data-dir /path/to/data

# Skip dependency check
python run_training.py --no-deps-check

# Get help
python run_training.py --help
```

### Direct Script Usage

```bash
# Train all models with hyperparameter tuning
python train_models.py

# Train specific models without grid search
python train_models.py --models rf xgb --no-grid-search

# Use custom configuration
python train_models.py --config custom_config.json
```

### Programmatic Usage

```python
from train_models import ModelTrainer

# Initialize trainer
trainer = ModelTrainer()

# Load data
trainer.load_data('../data/processed')

# Train specific model
model, results = trainer.train_random_forest()

# Train all models
all_results = trainer.train_all_models()

# Get best model
best_name, best_model, best_results = trainer.get_best_model()
```

## 📈 Performance Tips

### For Fast Training:
- Use `--fast` flag to skip hyperparameter tuning
- Train only Random Forest and XGBoost: `--models rf xgb`
- Reduce CV folds in config: `"cv_folds": 3`

### For Best Performance:
- Use full hyperparameter tuning (default)
- Include all models
- Increase hyperparameter search space in config

### For Large Datasets:
- Skip SVM (can be slow): `--models rf xgb lgb gb`
- Use RandomizedSearchCV (configured in script)
- Reduce `n_jobs` if memory issues occur

## 🐛 Troubleshooting

### Common Issues:

1. **Missing Dependencies**
   ```bash
   pip install xgboost lightgbm
   ```

2. **Data Not Found**
   - Make sure you've run the preprocessing notebook first
   - Check that `../data/processed/` contains the required files

3. **Memory Issues**
   - Reduce `n_jobs` in config
   - Skip SVM for large datasets
   - Use fast mode: `--fast`

4. **Long Training Times**
   - Use `--fast` for quick results
   - Reduce hyperparameter search space in config
   - Train fewer models: `--models rf xgb`

### Expected Training Times:
- **Fast mode**: 2-5 minutes per model
- **With hyperparameter tuning**: 10-30 minutes per model
- **SVM**: Can take 1+ hours on large datasets

## 📊 Results Interpretation

### Classification Reports
Each model generates a detailed report showing:
- Per-class precision, recall, F1-score
- Macro and weighted averages
- Confusion matrix
- Cross-validation scores

### Model Comparison
The summary file shows:
- Side-by-side performance comparison
- Best performing model highlighted
- Training times for each model

### Best Practices
1. **F1-Score** is usually the best metric for imbalanced datasets
2. **Cross-validation scores** show model stability
3. **ROC AUC** is good for probabilistic interpretation
4. Check **confusion matrix** for class-specific performance

## 🔄 Next Steps

After training:
1. Review the model comparison summary
2. Load the best performing model
3. Use it for predictions on new data
4. Consider ensemble methods combining multiple models

Example:
```python
import joblib

# Load best model (example: XGBoost)
model = joblib.load('../models/xgboost_model.pkl')

# Make predictions
predictions = model.predict(new_data)
probabilities = model.predict_proba(new_data)
```