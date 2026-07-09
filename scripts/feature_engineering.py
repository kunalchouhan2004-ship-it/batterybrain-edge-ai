import scipy.io
import numpy as np
import pandas as pd

BATTERIES = ['B0005', 'B0006', 'B0007', 'B0018']
NOMINAL_CAPACITY = 2.0

rows = []

for battery_id in BATTERIES:
    mat = scipy.io.loadmat(f'data/raw/{battery_id}.mat', simplify_cells=True)
    cycles = mat[battery_id]['cycle']

    discharge_num = 0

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

        # ---- Voltage Features ----
        voltage_mean  = np.mean(voltage)
        voltage_max   = np.max(voltage)
        voltage_min   = np.min(voltage)
        voltage_range = voltage_max - voltage_min
        voltage_std   = np.std(voltage)

        # ---- Current Features ----
        current_mean     = np.mean(np.abs(current))
        current_integral = np.trapezoid(np.abs(current), time)
 
        # ---- Temperature Features ----
        temp_mean = np.mean(temperature)
        temp_max  = np.max(temperature)

        # ---- Derived Features ----
        duration           = float(time[-1] - time[0])
        voltage_drop_rate  = (voltage[0] - voltage[-1]) / duration if duration > 0 else 0
        discharge_duration = duration
        
        # ---- Additional Features ----
        voltage_skew     = float(pd.Series(voltage).skew())
        temp_rise        = float(temperature[-1] - temperature[0])
        current_std      = float(np.std(current))        

        soh = (capacity / NOMINAL_CAPACITY) * 100

        rows.append({
            'battery_id'      : battery_id,
            'cycle_number'    : discharge_num,
            'voltage_mean'    : voltage_mean,
            'voltage_max'     : voltage_max,
            'voltage_min'     : voltage_min,
            'voltage_range'   : voltage_range,
            'voltage_std'     : voltage_std,
            'current_mean'    : current_mean,
            'current_integral': current_integral,
            'capacity_ah'     : capacity,
            'temp_mean'       : temp_mean,
            'temp_max'        : temp_max,
            'voltage_drop_rate' : voltage_drop_rate,
            'discharge_duration': discharge_duration,
            'voltage_skew' : voltage_skew,
            'temp_rise'    : temp_rise,
            'current_std'  : current_std,
            'soh'             : soh
        })

df = pd.DataFrame(rows)
df = df[df['soh'] <= 100]

print("Shape:", df.shape)
print("\nColumns:")
print(list(df.columns))
print("\nFirst 5 rows:")
print(df.head())

# Save engineered features
df.to_csv('data/features_engineered.csv', index=False)
print("\n✅ Saved → data/features_engineered.csv")