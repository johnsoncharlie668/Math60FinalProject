import pickle
import numpy as np
import matplotlib.pyplot as plt
from wikipedia_data_utils import filter_complete_walks


def cosine_similarity(v1, v2):
    """Calculates the cosine similarity between two vectors."""
    num = np.dot(v1, v2)
    den = np.linalg.norm(v1) * np.linalg.norm(v2)
    return num / den if den > 0 else 0.0


def test_markov_property(pkl_path):
    print("Loading database...")
    with open(pkl_path, 'rb') as f:
        database = pickle.load(f)

    database["Wikipedia"] = filter_complete_walks(database["Wikipedia"])

    ai_similarities = []
    wiki_similarities = []

    # 1. Calculate Autocorrelation for AI
    for topic, nodes in database["AI"].items():
        nodes.sort(key=lambda x: x['step'])

        step_vectors = []
        for i in range(len(nodes) - 1):
            delta_v = nodes[i + 1]['embedding'] - nodes[i]['embedding']
            step_vectors.append(delta_v)

        for i in range(len(step_vectors) - 1):
            sim = cosine_similarity(step_vectors[i], step_vectors[i + 1])
            ai_similarities.append(sim)

    # 2. Calculate Autocorrelation for Wikipedia Baseline
    for topic, walks in database["Wikipedia"].items():
        for walk in walks:
            walk.sort(key=lambda x: x['step'])

            step_vectors = []
            for i in range(len(walk) - 1):
                delta_v = walk[i + 1]['embedding'] - walk[i]['embedding']
                step_vectors.append(delta_v)

            for i in range(len(step_vectors) - 1):
                sim = cosine_similarity(step_vectors[i], step_vectors[i + 1])
                wiki_similarities.append(sim)

    # 3. Compute statistics
    ai_mean   = np.mean(ai_similarities)
    ai_std    = np.std(ai_similarities, ddof=1)
    ai_sem    = ai_std / np.sqrt(len(ai_similarities))

    wiki_mean = np.mean(wiki_similarities)
    wiki_std  = np.std(wiki_similarities, ddof=1)
    wiki_sem  = wiki_std / np.sqrt(len(wiki_similarities))

    # 4. Terminal output
    print("\n" + "=" * 60)
    print("MARKOV PROPERTY TEST: STEP-VECTOR DIRECTIONAL AUTOCORRELATION")
    print("Cosine similarity between consecutive step vectors.")
    print("Near zero = Markovian. Positive = directional memory.")
    print("Both values expected negative due to high-dim geometry;")
    print("interpret AI relative to Wikipedia baseline.")
    print("=" * 60)
    print(f"{'Source':<12} {'Mean':>8} {'Std Dev':>8} {'SEM':>8} {'N':>6}")
    print("-" * 60)
    print(f"{'AI':<12} {ai_mean:>+8.4f} {ai_std:>8.4f} {ai_sem:>8.4f} {len(ai_similarities):>6}")
    print(f"{'Wikipedia':<12} {wiki_mean:>+8.4f} {wiki_std:>8.4f} {wiki_sem:>8.4f} {len(wiki_similarities):>6}")
    print("-" * 60)
    print(f"{'Difference':<12} {ai_mean - wiki_mean:>+8.4f}")
    print("=" * 60)

    # 5. Plot
    plt.rcParams.update({
        'font.family': 'serif',
        'font.size': 11,
        'figure.dpi': 300
    })

    fig, ax = plt.subplots(figsize=(7, 6))

    means  = [ai_mean, wiki_mean]
    sems   = [ai_sem, wiki_sem]
    labels = ['AI Trajectories', 'Wikipedia Baseline']
    colors = ['#E15759', '#4E79A7']

    x = np.arange(len(labels))
    bars = ax.bar(x, means, yerr=sems, capsize=6, alpha=0.85,
                  edgecolor='black', color=colors, width=0.5,
                  label='±1 SEM')

    # Horizontal reference line at Wikipedia mean to make comparison explicit
    ax.axhline(wiki_mean, color='#4E79A7', linestyle='--', linewidth=1, alpha=0.6,
               label=f'Wikipedia baseline ({wiki_mean:+.4f})')

    ax.set_ylabel('Mean Cosine Similarity Between Adjacent Step-Vectors', fontsize=12)
    ax.set_title('Step-Vector Directional Autocorrelation:\nAI Conversation vs. Wikipedia Baseline',
                 fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(axis='y', linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.savefig('markov.pdf', bbox_inches='tight')
    plt.show()


if __name__ == "__main__":
    test_markov_property('embedded_trajectories_database.pkl')