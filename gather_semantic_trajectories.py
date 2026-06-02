import json
import pickle
from sentence_transformers import SentenceTransformer


def build_vector_database():
    print("Loading all-mpnet-base-v2...")
    model = SentenceTransformer('all-mpnet-base-v2')

    # 1. Initialize your master structure
    database = {
        "AI": {},
        "Wikipedia": {}
    }

    # =========================================================
    # 2. PROCESS AI TRAJECTORIES
    # =========================================================
    print("Loading AI data...")
    with open('all_trajectories_master_cleaned.json', 'r', encoding='utf-8') as f:
        ai_raw_data = json.load(f)

    print("Embedding AI trajectories...")
    # Group raw data by topic first
    ai_temp_group = {}
    for entry in ai_raw_data:
        topic = entry['starting_topic']
        if topic not in ai_temp_group:
            ai_temp_group[topic] = []
        ai_temp_group[topic].append(entry)

    # Sort by step, embed, and lock into the database
    for topic, steps in ai_temp_group.items():
        steps.sort(key=lambda x: x['step'])
        texts = [step['ai_text'] for step in steps]

        # Batch encode the entire trajectory at once for speed
        embeddings = model.encode(texts)

        # Structure: Topic -> List of Steps
        database["AI"][topic] = [
            {"step": step['step'], "embedding": emb}
            for step, emb in zip(steps, embeddings)
        ]

    # =========================================================
    # 3. PROCESS WIKIPEDIA TRAJECTORIES
    # =========================================================
    print("Loading Wikipedia data...")
    with open('wikipedia_simulated_trajectories.json', 'r', encoding='utf-8') as f:
        wiki_walks = json.load(f)

    with open('wikipedia_cleaned_summaries.json', 'r', encoding='utf-8') as f:
        wiki_summaries = json.load(f)

    print("Embedding Wikipedia trajectories...")
    for walk in wiki_walks:
        topic = walk['starting_topic']
        if topic not in database["Wikipedia"]:
            database["Wikipedia"][topic] = []

        texts = []
        valid_steps = []

        for step in walk['trajectory']:
            page = step['page']
            if page in wiki_summaries:
                texts.append(wiki_summaries[page])
                valid_steps.append(step['step'])

        if texts:
            embeddings = model.encode(texts)

            # Structure: Walk -> List of Steps
            walk_data = [
                {"step": s_num, "embedding": emb}
                for s_num, emb in zip(valid_steps, embeddings)
            ]

            # Structure: Topic -> Append the Walk
            database["Wikipedia"][topic].append(walk_data)

    # =========================================================
    # 4. SAVE TO DISK
    # =========================================================
    output_file = 'embedded_trajectories_database.pkl'
    print(f"\nSaving nested database to {output_file}...")

    with open(output_file, 'wb') as f:
        pickle.dump(database, f)

    print("Success! Data is embedded and ready for analysis.")


if __name__ == "__main__":
    build_vector_database()