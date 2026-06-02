import pickle
import numpy as np
import matplotlib.pyplot as plt
from wikipedia_data_utils import filter_complete_walks

def analyze_and_plot_dynamics(pkl_path):
    print("Loading database...")
    with open(pkl_path, 'rb') as f:
        database = pickle.load(f)

    # Apply the strict mathematical filter to Wikipedia
    database["Wikipedia"] = filter_complete_walks(database["Wikipedia"], required_steps=9)

    ai_steps = {}
    wiki_steps = {}

    # 1. EXTRACT AI STEP SIZES
    for topic, nodes in database["AI"].items():
        nodes.sort(key=lambda x: x['step'])
        for i in range(len(nodes) - 1):
            dist = np.linalg.norm(nodes[i + 1]['embedding'] - nodes[i]['embedding'])
            ai_steps.setdefault(i + 1, []).append(dist)

    # 2. EXTRACT WIKIPEDIA STEP SIZES
    for topic, walks in database["Wikipedia"].items():
        for nodes in walks:
            nodes.sort(key=lambda x: x['step'])
            for i in range(len(nodes) - 1):
                dist = np.linalg.norm(nodes[i + 1]['embedding'] - nodes[i]['embedding'])
                wiki_steps.setdefault(i + 1, []).append(dist)

    # 3. OVERALL AGGREGATE STATISTICS
    all_ai = [size for pos in ai_steps for size in ai_steps[pos]]
    all_wiki = [size for pos in wiki_steps for size in wiki_steps[pos]]

    print("\n" + "=" * 50)
    print("OVERALL AGGREGATE STATISTICS")
    print("=" * 50)
    print(f"AI Total Steps:       {len(all_ai)}")
    print(f"AI Overall Mean:      {np.mean(all_ai):.4f}")
    print(f"AI Overall Std Dev:   {np.std(all_ai, ddof=1):.4f}")
    print("-" * 50)
    print(f"Wiki Total Steps:     {len(all_wiki)}")
    print(f"Wiki Overall Mean:    {np.mean(all_wiki):.4f}")
    print(f"Wiki Overall Std Dev: {np.std(all_wiki, ddof=1):.4f}")

    # 4. STEP-BY-STEP BREAKDOWN
    sorted_positions = sorted(list(set(ai_steps.keys()).union(wiki_steps.keys())))

    print("\n" + "=" * 85)
    print("STEP-BY-STEP DYNAMICS (Mean, Std Dev, and SEM)")
    print("=" * 85)
    print(
        f"{'Pos':<5}| {'AI N':<6}{'AI Mean':<10}{'AI Std':<10}{'AI SEM':<10} | {'Wiki N':<8}{'Wiki Mean':<12}{'Wiki Std':<12}{'Wiki SEM':<10}")
    print("-" * 85)

    ai_means, ai_sems = [], []
    wiki_means, wiki_sems = [], []

    for pos in sorted_positions:
        a_sizes = ai_steps.get(pos, [])
        w_sizes = wiki_steps.get(pos, [])

        # Means
        a_m = np.mean(a_sizes) if a_sizes else 0
        w_m = np.mean(w_sizes) if w_sizes else 0

        # Standard Deviations (Spread of the data)
        a_sd = np.std(a_sizes, ddof=1) if len(a_sizes) > 1 else 0
        w_sd = np.std(w_sizes, ddof=1) if len(w_sizes) > 1 else 0

        # Standard Errors (Confidence of the mean)
        a_sem = a_sd / np.sqrt(len(a_sizes)) if len(a_sizes) > 1 else 0
        w_sem = w_sd / np.sqrt(len(w_sizes)) if len(w_sizes) > 1 else 0

        ai_means.append(a_m)
        ai_sems.append(a_sem)
        wiki_means.append(w_m)
        wiki_sems.append(w_sem)

        print(
            f"{pos:<5}| {len(a_sizes):<6}{a_m:<10.4f}{a_sd:<10.4f}{a_sem:<10.4f} | {len(w_sizes):<8}{w_m:<12.4f}{w_sd:<12.4f}{w_sem:<10.4f}")

    # 5. PLOT GRAPH (Using SEM for precision error bars)
    x = np.arange(len(sorted_positions))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.bar(x - width / 2, ai_means, width, yerr=ai_sems,
           label='AI Trajectories (±1 SEM)', capsize=5, alpha=0.85, edgecolor='black', color='#E15759')

    ax.bar(x + width / 2, wiki_means, width, yerr=wiki_sems,
           label='Wikipedia Baseline (±1 SEM)', capsize=5, alpha=0.85, edgecolor='black', color='#4E79A7')

    ax.set_ylabel('Semantic Step Size (Euclidean Distance)', fontsize=12)
    ax.set_xlabel('Trajectory Step Position', fontsize=12)
    ax.set_title('Mean Semantic Step Size: AI Conversation vs. Wikipedia Simulation', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([f"Step {pos}" for pos in sorted_positions])

    # Force the y-axis to start slightly above 0 to emphasize the data differences,
    # but keep it anchored logically.
    plt.ylim(bottom=0)

    ax.legend(fontsize=11)
    ax.grid(axis='y', linestyle='--', alpha=0.5)

    plt.rcParams.update({
        'font.family': 'serif',  # matches LaTeX's default font family
        'font.size': 11,
        'figure.dpi': 300  # high resolution
    })

    plt.savefig('stepsize.pdf', bbox_inches='tight')

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    analyze_and_plot_dynamics('embedded_trajectories_database.pkl')