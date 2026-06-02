import numpy as np
import json
from scipy.sparse import load_npz
from get_wikipedia_intros import gather_summaries

# 1. Load the Probability Matrix and Dictionary
print("Loading stochastic matrix and dictionaries...")
P = load_npz('../wikipedia_markov_matrix.npz')

with open('../id_to_title_map.json', 'r', encoding='utf-8') as f:
    # JSON keys are strictly strings, so we must cast them back to integers
    id_to_title = {int(k): v for k, v in json.load(f).items()}

# Create the reverse lookup for our starting points
title_to_id = {v: k for k, v in id_to_title.items()}

print("Stochastic matrix and dictionaries attained!")


# 2. The O(k) Random Walk Function
def random_walk(start_title, steps):
    if start_title not in title_to_id:
        return f"Error: '{start_title}' not found in the state space."

    current_id = title_to_id[start_title]
    path = [start_title]

    repeated = False

    while True:
        for _ in range(steps):
            # Isolate only the non-zero transitions for the current state using CSR pointers
            start_idx = P.indptr[current_id]
            end_idx = P.indptr[current_id + 1]

            possible_next_ids = P.indices[start_idx:end_idx]
            probabilities = P.data[start_idx:end_idx]

            # Guard against minor floating-point errors from the prior normalization
            probabilities = probabilities / probabilities.sum()

            # Make the stochastic leap
            next_id = np.random.choice(possible_next_ids, p=probabilities)

            if next_id == current_id:
                repeated = True
                break

            # Record the state and step forward
            path.append(id_to_title[next_id])
            current_id = next_id

        if repeated:
            path = [start_title]
            repeated = False
            current_id = title_to_id[start_title]
        else:
            break

    return path


'''
# 3. Generate Sequences
print("\n--- Generating Wikipedia Trajectories ---")

# Let's run a few random walks from different starting nodes
for start_node in ["Apollo_11", "Julius_Caesar", "Neural_network_(machine_learning)", "Pope"]:
    try:
        path = random_walk(start_node, steps=10)

        # Get summaries from path
        path_summaries = gather_summaries(path)
        for i, path_summary in enumerate(path_summaries):
            print(f"---{path[i]}---")
            print(path_summary)
            print("\n")
        
        print(f"\nStart: {start_node}")
        print(" -> ".join(path))
        
    except Exception as e:
        print(f"Could not walk from {start_node}. (Skipped)")
'''