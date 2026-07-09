import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('data/features_engineered.csv')

# Plot SOH distribution
plt.figure(figsize=(8, 5))
plt.hist(df['soh'], bins=30, color='steelblue', edgecolor='black')
plt.title('SOH Distribution Across All Batteries')
plt.xlabel('SOH (%)')
plt.ylabel('Frequency')
plt.grid(True)
plt.tight_layout()
plt.savefig('outputs/soh_distribution.png')
plt.show()

print("✅ SOH distribution plot saved → outputs/soh_distribution.png")
print(f"\nSOH Statistics:")
print(df['soh'].describe().round(2))

# Plot SOH degradation per battery
plt.figure(figsize=(10, 6))

colors = {'B0005': 'blue', 'B0006': 'green', 
          'B0007': 'red', 'B0018': 'orange'}

for battery_id, group in df.groupby('battery_id'):
    plt.plot(
        group['cycle_number'],
        group['soh'],
        label=battery_id,
        color=colors[battery_id]
    )

plt.title('SOH Degradation Over Cycles')
plt.xlabel('Cycle Number')
plt.ylabel('SOH (%)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('outputs/soh_degradation.png')
plt.show()

print("✅ SOH degradation plot saved → outputs/soh_degradation.png")


import seaborn as sns
import numpy as np

# Select only numeric columns
numeric_cols = df.select_dtypes(include=np.number).columns
corr_matrix  = df[numeric_cols].corr()

# Plot
plt.figure(figsize=(12, 10))
sns.heatmap(
    corr_matrix,
    annot=True,
    fmt='.2f',
    cmap='coolwarm',
    center=0,
    square=True
)
plt.title('Feature Correlation Matrix')
plt.tight_layout()
plt.savefig('outputs/correlation_matrix.png')
plt.show()

# Print top features correlated with SOH
print("\nCorrelation with SOH (sorted):")
soh_corr = corr_matrix['soh'].drop('soh').sort_values(ascending=False)
print(soh_corr.round(3))


# Statistical summary
print("\n📊 Statistical Summary of All Features:")
print(df.describe().round(3).to_string())

# Save summary to file
df.describe().round(3).to_csv('outputs/statistical_summary.csv')
print("\n✅ Saved → outputs/statistical_summary.csv")