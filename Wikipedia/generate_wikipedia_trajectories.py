import json
import numpy as np
from scipy.sparse import load_npz


def load_simulation_assets(matrix_path, map_path):
    print("Loading transition matrix and translation map...")
    P = load_npz(matrix_path)

    with open(map_path, 'r', encoding='utf-8') as f:
        raw_map = json.load(f)

    id_to_title = {}
    for k, v in raw_map.items():
        # Cast 'v' to a string to catch any floats/NaNs that Pandas snuck in
        clean_title = str(v).replace('\\"', '"').replace('\\', '')

        id_to_title[int(k)] = clean_title

    title_to_id = {v: k for k, v in id_to_title.items()}

    return P, id_to_title, title_to_id


def simulate_walks(P, id_to_title, title_to_id, starting_topics, num_sims=100, max_steps=9):
    all_simulations = []

    for topic in starting_topics:
        if topic not in title_to_id:
            print(f"Warning: '{topic}' not found in index. Skipping.")
            continue

        print(f"Running {num_sims} simulations for topic: {topic}...")

        for sim_id in range(num_sims):
            current_page = topic
            trajectory = [{"step": 0, "page": current_page}]

            for step in range(1, max_steps + 1):
                current_idx = title_to_id[current_page]

                # --- THE MEMORY FIX IS HERE ---
                # Extract ONLY the non-zero elements from the sparse CSR matrix
                row = P[current_idx]
                possible_indices = row.indices
                probabilities = row.data

                # If there are no outgoing links, stop the walk
                if len(possible_indices) == 0:
                    break

                # Sample the INDEX, not the massive string list
                # This uses almost zero memory
                next_idx = np.random.choice(possible_indices, p=probabilities)

                # Translate the index back to the human-readable Wikipedia title
                next_page = id_to_title[next_idx]
                # ------------------------------

                trajectory.append({"step": step, "page": next_page})
                current_page = next_page

                # Optimization: Stop early if we hit an absorbing self-loop
                if trajectory[-1]["page"] == trajectory[-2]["page"]:
                    break

            all_simulations.append({
                "starting_topic": topic,
                "simulation_id": sim_id,
                "trajectory": trajectory
            })

    return all_simulations


# Execution block
if __name__ == "__main__":
    MATRIX_FILE = 'wikipedia_markov_matrix.npz'
    MAP_FILE = 'id_to_title_map.json'
    OUTPUT_FILE = '../wikipedia_simulated_trajectories.json'

    MY_TOPICS = [
        "History_of_cryptography", "Artificial_general_intelligence", "Genetic_engineering",
        "Virtual_reality", "Search_for_extraterrestrial_intelligence", "Quantum_mechanics",
        "Black_hole", "Human_microbiome", "Terraforming_of_Mars", "Linguistic_relativity",
        "Industrial_Revolution", "Free_will", "Game_theory", "Crowd_psychology", "Space_Race",
        "Buddhism"
    ]

    P, id_to_title, title_to_id = load_simulation_assets(MATRIX_FILE, MAP_FILE)

    sim_data = simulate_walks(
        P=P,
        id_to_title=id_to_title,
        title_to_id=title_to_id,
        starting_topics=MY_TOPICS,
        num_sims=100,
        max_steps=9
    )

    print(f"Saving all trajectories to {OUTPUT_FILE}...")
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(sim_data, f, indent=4, ensure_ascii=False)