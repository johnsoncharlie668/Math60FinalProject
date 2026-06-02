import json
import re


def clean_wiki_text(text):
    # Remove HTML math tags and their contents
    text = re.sub(r'<math.*?>.*?</math>', '[MATH]', text, flags=re.DOTALL)

    # Remove loose LaTeX display style brackets
    text = re.sub(r'\{\\displaystyle.*?\}', '[MATH]', text)

    # Clean up standard wiki citations like [1], [2]
    text = re.sub(r'\[\d+\]', '', text)

    # Clean up excess whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    return text


# =====================================================================
if __name__ == "__main__":

    # 1. Load the raw vault
    print("Loading raw summaries...")
    with open('wikipedia_raw_summaries.json', 'r', encoding='utf-8') as f:
        raw_summaries = json.load(f)

    cleaned_summaries = {}

    # 2. Iterate and clean
    print("Cleaning text data...")
    for title, raw_text in raw_summaries.items():
        cleaned_summaries[title] = clean_wiki_text(raw_text)

    # 3. Save to a new, ready-to-embed file
    print("Saving cleaned summaries...")
    with open('../wikipedia_cleaned_summaries.json', 'w', encoding='utf-8') as f:
        json.dump(cleaned_summaries, f, indent=4, ensure_ascii=False)

    print("Cleaning complete! Ready for sentence transformers.")