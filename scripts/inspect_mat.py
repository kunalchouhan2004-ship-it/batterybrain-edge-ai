import scipy.io

mat = scipy.io.loadmat('data/raw/B0005.mat', simplify_cells=True)

battery = mat['B0005']
cycles = battery['cycle']

# Count cycle types
discharge_count = 0
charge_count = 0
impedance_count = 0

for cycle in cycles:
    t = cycle['type']
    if t == 'discharge':
        discharge_count += 1
    elif t == 'charge':
        charge_count += 1
    elif t == 'impedance':
        impedance_count += 1

print(f"Total cycles    : {len(cycles)}")
print(f"Discharge cycles: {discharge_count}")
print(f"Charge cycles   : {charge_count}")
print(f"Impedance cycles: {impedance_count}")