import matplotlib.pyplot as plt
from FinalProject.Wikipedia.Deprecated import generate_sequence
import wikipediaapi
import numpy as np
import time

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

wiki = wikipediaapi.Wikipedia(
    user_agent='WikipediaKnowledgeExploration/1.0 (johnsoncharles990@gmail.com)',
    language='en'
)

def gather_summaries(article_titles):
    summaries = []
    for title in article_titles:
        page = wiki.page(title)

        if page.exists():
            summaries.append(page.summary)

        # THE CRUCIAL STEP: Pause for 0.1 second before looping back
        time.sleep(0.1)

    return summaries

topic_summaries = {topic: [] for topic in topics}
for i, starting_topic in enumerate(topics):
    path = generate_sequence.random_walk(starting_topic, 10)
    topic_summaries[starting_topic] = gather_summaries(path)
    print(f"Got summaries on path starting with {starting_topic} ({i+1}/25)")

summaries = [summary for path in topic_summaries.values() for summary in path]

lengths = [len(summary.split()) for summary in summaries]

print(f"N: {len(lengths)}")
print(f"Mean: {np.mean(lengths):.2f}")
print(f"Median: {np.median(lengths):.2f}")
print(f"Variance: {np.var(lengths):.2f}")
print(f"Std Dev: {np.std(lengths):.2f}")

print(f"Min: {np.min(lengths)}")
print(f"Q1: {np.percentile(lengths, 25)}")
print(f"Q3: {np.percentile(lengths, 75)}")
print(f"Max: {np.max(lengths)}")

print(f"95th percentile: {np.percentile(lengths, 95)}")
print(f"99th percentile: {np.percentile(lengths, 99)}")

# Plot a histogram of lengths
plt.hist(lengths, bins=50)

plt.xlabel("Summary Length (Words)")
plt.ylabel("Count")
plt.title("Wikipedia Summary Length Distribution")

plt.show()