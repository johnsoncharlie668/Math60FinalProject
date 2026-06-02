import json
import re


def clean_ai_text(text):
    # Remove markdown asterisks and underscores
    text = re.sub(r'[*_]', '', text)

    # Replace newlines and extra spaces with a single space
    text = re.sub(r'\s+', ' ', text).strip()

    return text


# 1. Define your file paths
input_filepath = 'all_trajectories_master.json'
output_filepath = '../all_trajectories_master_cleaned.json'

# 2. Load the raw JSON data
with open(input_filepath, 'r', encoding='utf-8') as file:
    trajectories = json.load(file)

# 3. Iterate and clean
for entry in trajectories:
    if 'ai_text' in entry:
        entry['ai_text'] = clean_ai_text(entry['ai_text'])

# 4. Save the updated list (ensure_ascii is True by default)
with open(output_filepath, 'w', encoding='utf-8') as file:
    json.dump(trajectories, file, indent=4)

print(f"Data cleaned! Saved {len(trajectories)} steps to {output_filepath}.")