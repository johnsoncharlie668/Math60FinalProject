import pandas as pd
import numpy as np
import json
from scipy.sparse import coo_matrix, diags, save_npz

# 1. Load the cleaned data into a Pandas DataFrame
# (This is safe now because you filtered out the junk!)
df = pd.read_csv('internal_semantic_navigation_only.tsv', sep='\t',
                 names=['prev', 'curr', 'type', 'n'])

# 2. Get a list of every unique article in the dataset
unique_articles = pd.unique(df[['prev', 'curr']].values.ravel('K'))

# 3. Create mapping dictionaries (String -> Integer, and Integer -> String)
# This is how you translate article titles into matrix row/column indices
title_to_id = {title: idx for idx, title in enumerate(unique_articles)}
id_to_title = {idx: title for title, idx in title_to_id.items()}

# 4. Convert your text columns into integer index columns
df['prev_id'] = df['prev'].map(title_to_id)
df['curr_id'] = df['curr'].map(title_to_id)

print(f"Total unique states (N): {len(unique_articles)}")
print(df[['prev_id', 'curr_id', 'n']].head())

# 1. Setup (Assuming 'df' and 'unique_articles' exist from the previous step)
N = len(unique_articles)
print(f"Building {N}x{N} transition matrix...")

# 2. Build the initial counts matrix
# COO (Coordinate) format is the fastest way to construct a sparse matrix from scratch
row = df['prev_id'].values
col = df['curr_id'].values
data = df['n'].values

# Create the matrix and immediately convert to CSR (Compressed Sparse Row) format
# CSR is required for fast row-based math (like summing and dividing)
counts_matrix = coo_matrix((data, (row, col)), shape=(N, N)).tocsr()

# 3. Handle Terminal States (The Self-Loop)
# Sum across the rows to find how many outbound clicks each article has
row_sums = np.array(counts_matrix.sum(axis=1)).flatten()

# Create an array of 1s where the sum is 0, and 0s elsewhere
terminal_mask = (row_sums == 0).astype(int)

# Add a diagonal matrix of this mask.
# This instantly adds a 1 to the self-loop (diagonal) of every terminal state
counts_matrix = counts_matrix + diags(terminal_mask)

# 4. Normalize to Probabilities
# Recalculate row sums (terminal states now correctly sum to 1)
row_sums = np.array(counts_matrix.sum(axis=1)).flatten()

# To divide a sparse matrix row-by-row, it is computationally much faster to
# multiply by a diagonal matrix of the inverses.
inv_row_sums = 1.0 / row_sums
inv_diag = diags(inv_row_sums)

# Matrix multiplication: P = D^-1 * A
# This yields your final, right-stochastic probability matrix
P = inv_diag.dot(counts_matrix)

# 5. Save to Disk
save_npz('wikipedia_markov_matrix.npz', P)
print("Success! Matrix saved as 'wikipedia_markov_matrix.npz'.")

# 6. Save the Dictionary
print("Saving translation dictionary...")
with open('id_to_title_map.json', 'w', encoding='utf-8') as f:
    json.dump(id_to_title, f)
print("All assets saved and ready for the random walk!")