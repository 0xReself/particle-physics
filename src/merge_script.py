import pandas as pd
import os

source_path = 'data/matched_events_cvv1.csv'
dest_path = 'data/matched_events_all.csv'

if not os.path.exists(source_path):
    print(f"Error: {source_path} not found.")
    exit(1)

print(f"Reading {source_path}...")
df = pd.read_csv(source_path)

# Set cvv column to 1
df['cvv'] = 1

# Check if destination exists to determine if we write header
header = not os.path.exists(dest_path)

print(f"Appending to {dest_path}...")
df.to_csv(dest_path, mode='a', header=header, index=False)
print("Done.")
