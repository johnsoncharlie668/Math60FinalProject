from FinalProject.Wikipedia.Deprecated import generate_sequence
from get_wikipedia_intros import gather_summaries

print("\n--- Generating Wikipedia Trajectories ---")

topics = ["History_of_cryptography",
          "Artificial_general_intelligence",
          "Genetic_engineering",
          "Virtual_reality",
          "Search_for_extraterrestrial_intelligence",
          "Quantum_mechanics",
          "Black_hole",
          "Human_microbiome",
          "Terraforming_of_Mars",
          "Silk_Road",
          "Space_Race",
          "Fall_of_the_Western_Roman_Empire",
          "Industrial_Revolution",
          "History_of_money",
          "Linguistic_relativity",
          "Free_will",
          "Crowd_psychology",
          "Evolution_of_morality",
          "Sacral_architecture",
          "Printing_press",
          "Speculative_fiction",
          "Climate_change",
          "Buddhism",
          "Game_theory",
          "Magna_Carta"]


# Let's run a few random walks from different starting nodes
for start_node in topics:
    try:
        path = generate_sequence.random_walk(start_node, steps=10)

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