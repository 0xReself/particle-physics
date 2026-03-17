import pandas as pd
import pathlib

def analyze_dataset():
    file_path = pathlib.Path("/home/reself/git/particle/data/matched_events_cvv1.csv")
    print(f"Loading dataset from {file_path}...")
    
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        print(f"Error: File not found at {file_path}")
        return

    total_events = len(df)
    print(f"\nTotal events: {total_events}")

    print("\nEvents per cvv:")
    if 'cvv' in df.columns:
        counts = df['cvv'].value_counts().sort_index()
        print(counts)
    else:
        print("Column 'cvv' not found in dataset.")

    print("\nChecking for duplicates (ignoring 'event_id')...")
    cols_to_check = [c for c in df.columns if c != 'event_id']
    
    # Check for duplicates using the subset of columns
    # keep=False marks all duplicates as True so we can see all of them
    duplicates_mask = df.duplicated(subset=cols_to_check, keep=False)
    num_duplicates = duplicates_mask.sum()
    
    print(f"Number of duplicate rows (ignoring event_id): {num_duplicates}")
    
    if num_duplicates > 0:
        print("\nDuplicate examples found! Here are some examples (sorted by content):")
        duplicate_rows = df[duplicates_mask].sort_values(by=cols_to_check)
        
        # Take the first few pairs/groups
        # We'll print the first 20 rows of duplicates to show a few groups
        head_duplicates = duplicate_rows.head(20)
        
        # Print with index (line num approx) and event_id
        # We assume the index in dataframe + 2 corresponds roughly to line number in CSV (header is line 1, index 0 is line 2)
        
        print(f"{'Line #':<10} | {'event_id':<20} | {'cvv':<5}")
        print("-" * 50)
        
        for idx, row in head_duplicates.iterrows():
            line_num = idx + 2 # Header is 1
            print(f"{line_num:<10} | {str(row.get('event_id', 'N/A')):<20} | {str(row.get('cvv', 'N/A')):<5}")
            
    else:
        print("No duplicates found.")

if __name__ == "__main__":
    analyze_dataset()
