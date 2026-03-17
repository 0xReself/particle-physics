import pandas as pd

try:
    df = pd.read_csv('data/matched_events_all.csv')
    print(f"Total rows: {len(df)}")
    print(f"Unique event_ids: {df['event_id'].nunique()}")
    print(f"Unique cvvs: {df['cvv'].unique()}")
    print(f"CVV value counts:\n{df['cvv'].value_counts()}")
    
    if len(df) == df['event_id'].nunique():
        print("Each row is a unique event_id.")
    else:
        print("event_id is NOT unique per row.")

except Exception as e:
    print(e)
