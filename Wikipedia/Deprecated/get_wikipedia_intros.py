import wikipediaapi
import time  # Import the time library to use the sleep function

wiki = wikipediaapi.Wikipedia(
    user_agent='WikipediaKnowledgeExploration johnsoncharles990@gmail.com',
    language='en'
)

# Your bulk list of articles
article_titles = ['Python_(programming_language)', 'Artificial_intelligence', 'API']

def gather_summaries(article_titles):
    summaries = []
    for title in article_titles:
        page = wiki.page(title)

        if page.exists():
            summaries.append(page.summary)

        # THE CRUCIAL STEP: Pause for 1 second before looping back
        time.sleep(1)

    return summaries