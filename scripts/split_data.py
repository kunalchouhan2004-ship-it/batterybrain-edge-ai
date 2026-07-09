import pandas as pd
from sklearn.model_selection import train_test_split

# Load engineered features
df = pd.read_csv('data/features_engineered.csv')

# Drop non-feature columns
drop_cols = ['battery_id', 'cycle_number']
X = df.drop(columns=drop_cols + ['soh'])
y = df['soh']

# 80/20 split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Combine back for saving
train_df = X_train.copy()
train_df['soh'] = y_train

test_df = X_test.copy()
test_df['soh'] = y_test

print(f"Total samples : {len(df)}")
print(f"Train samples : {len(train_df)}")
print(f"Test samples  : {len(test_df)}")
print(f"\nTrain SOH range: {train_df['soh'].min():.2f}% → {train_df['soh'].max():.2f}%")
print(f"Test  SOH range: {test_df['soh'].min():.2f}% → {test_df['soh'].max():.2f}%")



# Save train and test files
train_df.to_csv('data/train_data.csv', index=False)
test_df.to_csv('data/test_data.csv', index=False)

print("\n✅ Saved → data/train_data.csv")
print("✅ Saved → data/test_data.csv")

# Verify files
import os
train_size = os.path.getsize('data/train_data.csv')
test_size  = os.path.getsize('data/test_data.csv')

print(f"\nTrain file size: {train_size/1024:.1f} KB")
print(f"Test  file size: {test_size/1024:.1f} KB")