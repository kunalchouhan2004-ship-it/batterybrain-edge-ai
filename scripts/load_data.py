import scipy.io
import numpy as np
import pandas as pd
import os

BATTERIES = ['B0005', 'B0006', 'B0007', 'B0018']
NOMINAL_CAPACITY = 2.0  # Ah (NASA spec)

rows = []

for battery_id in BATTERIES:
    path = f'data/raw/{battery_id}.mat'
    mat  = scipy.io.loadmat(path, simplify_cells=True)
    cycles = mat[battery_id]['cycle']
    
    discharge_num = 0  # count discharge cycles per battery
    
    for cycle in cycles:
        if cycle['type'] != 'discharge':
            continue
        
        discharge_num += 1
        data = cycle['data']
        
        voltage     = np.array(data['Voltage_measured'])
        current     = np.array(data['Current_measured'])
        temperature = np.array(data['Temperature_measured'])
        time        = np.array(data['Time'])
        capacity    = float(data['Capacity'])
        
        # SOH calculation
        soh = (capacity / NOMINAL_CAPACITY) * 100.0
        
        row = {
            'battery_id'    : battery_id,
            'cycle_number'  : discharge_num,
            'capacity_ah'   : capacity,
            'soh'           : soh,
            'ambient_temp'  : cycle['ambient_temperature'],
        }
        rows.append(row)

# Build DataFrame
df = pd.DataFrame(rows)

print(f"Shape: {df.shape}")
print(f"\nFirst 5 rows:")
print(df.head())
print(f"\nSOH range: {df['soh'].min():.2f}% → {df['soh'].max():.2f}%")
print(f"\nCycles per battery:")
print(df.groupby('battery_id')['cycle_number'].max())

# Save raw loaded data
os.makedirs('data', exist_ok=True)
df.to_csv('data/raw_battery_data.csv', index=False)
print("\n✅ Saved → data/raw_battery_data.csv")