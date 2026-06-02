import matplotlib.pyplot as plt
import wikipediaapi
import numpy as np
import requests
import time  # Import the time library to use the sleep function

wiki = wikipediaapi.Wikipedia(
    user_agent='WikipediaKnowledgeExploration/1.0 (johnsoncharles990@gmail.com)',
    language='en'
)

def get_random_titles(n):
    url = "https://en.wikipedia.org/w/api.php"

    params = {
        "action": "query",
        "list": "random",
        "rnnamespace": 0,  # Main/article namespace only
        "rnlimit": min(n, 500),
        "format": "json"
    }

    headers = {
        "User-Agent": "WikipediaKnowledgeExploration/1.0 (johnsoncharles990@gmail.com)"
    }

    response = requests.get(url, params=params, headers=headers)

    print(response.status_code)
    print(response.url)
    print(response.text[:500])

    response = response.json()


    return [page["title"] for page in response["query"]["random"]]

def gather_summaries(article_titles):
    summaries = []
    for title in article_titles:
        page = wiki.page(title)

        if page.exists():
            summaries.append(page.summary)

        # THE CRUCIAL STEP: Pause for 0.1 second before looping back
        time.sleep(0.1)

    return summaries

titles = []
N = 10000
for i in range(N // 500):
    titles.append(get_random_titles(500))
summaries = gather_summaries(titles)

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
plt.hist(lengths, bins=100)

plt.xlabel("Summary Length (Words)")
plt.ylabel("Count")
plt.title("Wikipedia Summary Length Distribution")

plt.show()