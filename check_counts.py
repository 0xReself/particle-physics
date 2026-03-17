import pandas as pd
df = pd.read_csv('data/matched_events_all.csv')
print("Original counts:")
print(df['cvv'].value_counts().sort_index())

df_filtered = df[df['cvv'] != 1.0]
print("\nFiltered counts (no 1.0):")
print(df_filtered['cvv'].value_counts().sort_index())
