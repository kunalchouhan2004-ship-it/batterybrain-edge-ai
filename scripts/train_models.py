import os
import time
import joblib
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_score

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor


# Create output folders
os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)


# Load data
train_df = pd.read_csv("data/train_data.csv")
test_df = pd.read_csv("data/test_data.csv")

print(f"Train shape: {train_df.shape}")
print(f"Test shape:  {test_df.shape}")


# Define features and target
FEATURES = [
    "voltage_mean", "voltage_max", "voltage_min", "voltage_range",
    "voltage_std", "current_mean", "temp_mean",
    "temp_max", "voltage_drop_rate", "discharge_duration", 
    "voltage_skew", "temp_rise", "current_std"
]

TARGET = "soh"

X_train = train_df[FEATURES]
y_train = train_df[TARGET]

X_test = test_df[FEATURES]
y_test = test_df[TARGET]

print("Features and target separated successfully.")


# Helper function to evaluate model
def evaluate_model(model, X_train, y_train, X_test, y_test):
    train_pred = model.predict(X_train)
    test_pred  = model.predict(X_test)

    results = {
        "train_r2"  : round(r2_score(y_train, train_pred), 4),
        "test_r2"   : round(r2_score(y_test, test_pred), 4),
        "test_rmse" : round(np.sqrt(mean_squared_error(y_test, test_pred)), 4),
        "test_mae"  : round(mean_absolute_error(y_test, test_pred), 4),
        "test_mse"  : round(mean_squared_error(y_test, test_pred), 4),
    }
    return results


# Train Random Forest
print("\nTraining Random Forest...")
start = time.time()

rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

rf_time = round(time.time() - start, 2)
rf_results = evaluate_model(rf_model, X_train, y_train, X_test, y_test)

print(f"Done in {rf_time}s | Test R²: {rf_results['test_r2']}")


# Train XGBoost
print("\nTraining XGBoost...")
start = time.time()

xgb_model = XGBRegressor(max_depth=5, random_state=42, verbosity=0)
xgb_model.fit(X_train, y_train)

xgb_time = round(time.time() - start, 2)
xgb_results = evaluate_model(xgb_model, X_train, y_train, X_test, y_test)

print(f"Done in {xgb_time}s | Test R²: {xgb_results['test_r2']}")



# Train LightGBM
print("\nTraining LightGBM...")
start = time.time()

lgbm_model = LGBMRegressor(max_depth=5, random_state=42, verbose=-1)
lgbm_model.fit(X_train, y_train)

lgbm_time = round(time.time() - start, 2)
lgbm_results = evaluate_model(lgbm_model, X_train, y_train, X_test, y_test)

print(f"Done in {lgbm_time}s | Test R²: {lgbm_results['test_r2']}")


# Save all models
joblib.dump(rf_model,   "models/random_forest_model.pkl")
joblib.dump(xgb_model,  "models/xgboost_model.pkl")
joblib.dump(lgbm_model, "models/lightgbm_model.pkl")

print("\nAll 3 models saved to models/ folder.")


# Get model file sizes in MB
rf_size   = round(os.path.getsize("models/random_forest_model.pkl")  / 1e6, 2)
xgb_size  = round(os.path.getsize("models/xgboost_model.pkl")        / 1e6, 2)
lgbm_size = round(os.path.getsize("models/lightgbm_model.pkl")       / 1e6, 2)

print(f"\nModel sizes:")
print(f"  Random Forest : {rf_size} MB")
print(f"  XGBoost       : {xgb_size} MB")
print(f"  LightGBM      : {lgbm_size} MB")


# Print comparison table
print("\n" + "="*65)
print(f"{'Model':<20} {'TrainR2':>8} {'TestR2':>8} {'RMSE':>8} {'MAE':>8} {'Size(MB)':>10}")
print("="*65)
print(f"{'Random Forest':<20} {rf_results['train_r2']:>8} {rf_results['test_r2']:>8} {rf_results['test_rmse']:>8} {rf_results['test_mae']:>8} {rf_size:>10}")
print(f"{'XGBoost':<20} {xgb_results['train_r2']:>8} {xgb_results['test_r2']:>8} {xgb_results['test_rmse']:>8} {xgb_results['test_mae']:>8} {xgb_size:>10}")
print(f"{'LightGBM':<20} {lgbm_results['train_r2']:>8} {lgbm_results['test_r2']:>8} {lgbm_results['test_rmse']:>8} {lgbm_results['test_mae']:>8} {lgbm_size:>10}")
print("="*65)


# Select best model based on test R² and size < 10 MB
candidates = {
    "Random Forest" : (rf_results["test_r2"],  rf_size,   rf_model),
    "XGBoost"       : (xgb_results["test_r2"], xgb_size,  xgb_model),
    "LightGBM"      : (lgbm_results["test_r2"],lgbm_size, lgbm_model),
}

best_name  = max(candidates, key=lambda k: candidates[k][0] if candidates[k][1] < 10 else -1)
best_r2    = candidates[best_name][0]
best_size  = candidates[best_name][1]
best_model = candidates[best_name][2]

print(f"\nBest Model: {best_name}")
print(f"  Test R² : {best_r2}")
print(f"  Size    : {best_size} MB")


# 5-Fold Cross Validation on best model
print(f"\nRunning 5-Fold Cross Validation on {best_name}...")

cv_scores = cross_val_score(best_model, X_train, y_train, cv=5, scoring="r2")

cv_mean = round(cv_scores.mean(), 4)
cv_std  = round(cv_scores.std(), 4)

print(f"  CV Scores : {np.round(cv_scores, 4)}")
print(f"  Mean R²   : {cv_mean} ± {cv_std}")



# Feature importance from best model
print(f"\nTop 10 Feature Importances ({best_name}):")

importances = best_model.feature_importances_
feat_imp_df = pd.DataFrame({
    "Feature"   : FEATURES,
    "Importance": importances
}).sort_values("Importance", ascending=False).reset_index(drop=True)

top10 = feat_imp_df.head(10)
print(top10.to_string(index=False))


# Save feature importance to file
with open("reports/feature_importance.txt", "w") as f:
    f.write(f"Top 10 Feature Importances - {best_name}\n")
    f.write("="*40 + "\n")
    for i, row in top10.iterrows():
        f.write(f"{i+1:>2}. {row['Feature']:<25} {round(row['Importance'], 4)}\n")

print("\nFeature importance saved to reports/feature_importance.txt")


# Save model comparison report
with open("reports/model_comparison.md", "w") as f:
    f.write("# Model Comparison Report\n\n")
    f.write("| Model | Train R² | Test R² | RMSE | MAE | Size (MB) |\n")
    f.write("|-------|----------|---------|------|-----|----------|\n")
    f.write(f"| Random Forest | {rf_results['train_r2']} | {rf_results['test_r2']} | {rf_results['test_rmse']} | {rf_results['test_mae']} | {rf_size} |\n")
    f.write(f"| XGBoost       | {xgb_results['train_r2']} | {xgb_results['test_r2']} | {xgb_results['test_rmse']} | {xgb_results['test_mae']} | {xgb_size} |\n")
    f.write(f"| LightGBM      | {lgbm_results['train_r2']} | {lgbm_results['test_r2']} | {lgbm_results['test_rmse']} | {lgbm_results['test_mae']} | {lgbm_size} |\n")
    f.write(f"\n## Best Model: {best_name}\n")
    f.write(f"- Test R²  : {best_r2}\n")
    f.write(f"- CV Mean  : {cv_mean} ± {cv_std}\n")
    f.write(f"- Size     : {best_size} MB\n")

print("Model comparison saved to reports/model_comparison.md")



# Save best model info
with open("models/BEST_MODEL_INFO.txt", "w") as f:
    f.write(f"BEST MODEL: {best_name}\n")
    f.write("="*40 + "\n")
    f.write(f"Test R²       : {best_r2}\n")
    f.write(f"Train R²      : {candidates[best_name][0]}\n")
    f.write(f"CV Mean R²    : {cv_mean} ± {cv_std}\n")
    f.write(f"RMSE          : {candidates[best_name][0]}\n")
    f.write(f"Model Size    : {best_size} MB\n")
    f.write(f"\nTop 5 Features:\n")
    for i, row in top10.head(5).iterrows():
        f.write(f"  {i+1}. {row['Feature']:<25} {round(row['Importance'], 4)}\n")

print("Best model info saved to models/BEST_MODEL_INFO.txt")



import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt



# Prediction vs Actual plot
test_pred = best_model.predict(X_test)

plt.figure(figsize=(8, 6))
plt.scatter(y_test, test_pred, alpha=0.7, color="steelblue", edgecolors="k")
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()], "r--", linewidth=2)
plt.xlabel("Actual SOH (%)")
plt.ylabel("Predicted SOH (%)")
plt.title(f"Prediction vs Actual - {best_name}")
plt.tight_layout()
plt.savefig("reports/prediction_vs_actual.png", dpi=150)
plt.close()

print("Prediction vs Actual plot saved to reports/prediction_vs_actual.png")


# Residuals plot
residuals = y_test - test_pred

plt.figure(figsize=(8, 6))
plt.scatter(test_pred, residuals, alpha=0.7, color="coral", edgecolors="k")
plt.axhline(y=0, color="r", linestyle="--", linewidth=2)
plt.xlabel("Predicted SOH (%)")
plt.ylabel("Residuals (%)")
plt.title(f"Residuals Plot - {best_name}")
plt.tight_layout()
plt.savefig("reports/residuals_plot.png", dpi=150)
plt.close()

print("Residuals plot saved to reports/residuals_plot.png")


# Final summary
print("\n" + "="*50)
print("PHASE 2 COMPLETE")
print("="*50)
print(f"Best Model      : {best_name}")
print(f"Test R²         : {best_r2}")
print(f"CV Mean R²      : {cv_mean} ± {cv_std}")
print(f"Model Size      : {best_size} MB")
print("\nFiles saved:")
print("  models/random_forest_model.pkl")
print("  models/xgboost_model.pkl")
print("  models/lightgbm_model.pkl")
print("  models/BEST_MODEL_INFO.txt")
print("  reports/model_comparison.md")
print("  reports/feature_importance.txt")
print("  reports/prediction_vs_actual.png")
print("  reports/residuals_plot.png")
print("="*50)

