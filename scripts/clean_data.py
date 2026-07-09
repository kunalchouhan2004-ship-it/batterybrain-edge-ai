import pandas as pd

# Load raw data
df = pd.read_csv('data/raw_battery_data.csv')

print(f"Shape: {df.shape}")
print(f"\nMissing values per column:")
print(df.isnull().sum())
print(f"\nTotal missing values: {df.isnull().sum().sum()}")


# Remove SOH > 100%
initial_rows = len(df)

df = df[df['soh'] <= 100]

final_rows = len(df)

print(f"\nRows before cleaning: {initial_rows}")
print(f"Rows after removing SOH > 100%: {final_rows}")
print(f"Rows removed: {initial_rows - final_rows}")

print(f"\nNew SOH range: {df['soh'].min():.2f}% → {df['soh'].max():.2f}%")


# Save cleaned dataset
df.to_csv('data/cleaned_battery_data.csv', index=False)
print("\n✅ Saved → data/cleaned_battery_data.csv")