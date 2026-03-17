import pandas as pd
import pathlib
import os

def clean_dataset():
    input_path = pathlib.Path("data/matched_events_all_6m.csv")
    output_path = pathlib.Path("data/matched_events_all_6m_cleaned.csv")
    
    print(f"Loading dataset from {input_path}...")
    try:
        df = pd.read_csv(input_path)
    except FileNotFoundError:
        print(f"Error: File not found at {input_path}")
        return

    initial_count = len(df)
    print(f"Original row count: {initial_count}")

    # Identify columns to check (all except 'event_id')
    cols_to_check = [c for c in df.columns if c != 'event_id']
    
    # Remove duplicates, keeping the first occurrence
    print("Removing duplicates (ignoring 'event_id')...")
    df_cleaned = df.drop_duplicates(subset=cols_to_check, keep='first')
    
    final_count = len(df_cleaned)
    removed_count = initial_count - final_count
    
    print(f"Final row count: {final_count}")
    print(f"Removed {removed_count} duplicate rows.")

    print(f"Saving cleaned dataset to {output_path}...")
    df_cleaned.to_csv(output_path, index=False)
    print("Done.")

if __name__ == "__main__":
    clean_dataset()
