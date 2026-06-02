import numpy as np


def filter_complete_walks(wiki_database, required_steps=9):
    """
    Returns only walks that reached the required step count AND
    did not terminate by hitting an absorbing state (dead end).
    """
    filtered_wiki = {}
    total_original_walks = 0
    total_surviving_walks = 0

    for topic, walks in wiki_database.items():
        valid_walks = []
        for walk in walks:
            total_original_walks += 1

            # 1. Does it have the required number of nodes?
            if len(walk) == required_steps + 1:
                # Ensure nodes are sorted by step order
                walk.sort(key=lambda x: x['step'])

                # 2. Extract the last two embeddings
                v_last = walk[-1]['embedding']
                v_prev = walk[-2]['embedding']

                # 3. Check if the final step was a self-loop (distance ≈ 0)
                distance = np.linalg.norm(v_last - v_prev)
                if distance > 1e-5:
                    valid_walks.append(walk)
                    total_surviving_walks += 1

        if valid_walks:
            filtered_wiki[topic] = valid_walks

    print(
        f"Data Filtered: {total_surviving_walks} out of {total_original_walks} Wikipedia walks successfully completed {required_steps} true transitions.")

    return filtered_wiki