import json
import time
import wikipediaapi


def extract_raw_summaries(article_titles, user_email):
    wiki = wikipediaapi.Wikipedia(
        user_agent=f'WikipediaKnowledgeExploration {user_email}',
        language='en'
    )

    raw_summaries_dict = {}
    total = len(article_titles)

    print(f"Starting API extraction for {total} unique pages...")

    for i, title in enumerate(article_titles):
        try:
            page = wiki.page(title)

            if page.exists():
                # Grab the exact text without any modification
                raw_summaries_dict[title] = page.summary
            else:
                print(f"Warning: Page not found for '{title}'")

        except Exception as e:
            print(f"Error fetching '{title}': {e}")

        if (i + 1) % 50 == 0:
            print(f"Processed {i + 1}/{total} pages...")

        # The safe 5-requests-per-second limit
        time.sleep(0.2)

    return raw_summaries_dict


# =====================================================================
if __name__ == "__main__":
    print("Loading simulation data...")
    with open('../wikipedia_simulated_trajectories.json', 'r', encoding='utf-8') as f:
        simulations = json.load(f)

    # Isolate unique pages
    unique_pages = set()
    for sim in simulations:
        for step in sim['trajectory']:
            unique_pages.add(step['page'])

    pages_list = list(unique_pages)

    # Run the scraper
    raw_data = extract_raw_summaries(
        article_titles=pages_list,
        user_email='johnsoncharles990@gmail.com'
    )

    # Save the RAW dictionary
    print("Saving RAW summaries...")
    with open('wikipedia_raw_summaries.json', 'w', encoding='utf-8') as f:
        json.dump(raw_data, f, indent=4, ensure_ascii=False)

    print(f"Success! Saved {len(raw_data)} raw summaries.")