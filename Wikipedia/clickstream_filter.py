import sys
import gzip
import csv

# Prevent crashes on malformed rows
csv.field_size_limit(sys.maxsize)

input_file = 'clickstream-enwiki-2026-04.tsv.gz'
output_file = 'internal_semantic_navigation_only.tsv'

# Wikipedia namespaces that do not represent semantic knowledge
invalid_prefixes = (
    'Help:', 'Wikipedia:', 'User:', 'Talk:', 'Category:',
    'Template:', 'File:', 'Portal:', 'Draft:', 'Special:'
)

print("Starting to filter for semantic exploration paths...")

with gzip.open(input_file, 'rt', encoding='utf-8') as infile, \
        open(output_file, 'w', encoding='utf-8', newline='') as outfile:
    reader = csv.reader(infile, delimiter='\t')
    writer = csv.writer(outfile, delimiter='\t')

    kept_rows = 0

    for row in reader:
        # 1. Survive glitches: Ensure the row parsed cleanly into 4 columns
        if len(row) != 4:
            continue

        prev_page, curr_page, link_type, count = row

        # 2. Keep only links and internal searches
        if link_type not in ['link', 'other']:
            continue

        # 3. Filter out the Main Page and empty/broken referrers
        if prev_page in ['Main_Page', '-'] or curr_page in ['Main_Page', '-']:
            continue

        # 4. Filter out administrative and utility namespaces
        if prev_page.startswith(invalid_prefixes) or curr_page.startswith(invalid_prefixes):
            continue

        # If it passes all tests, write it to the clean dataset
        writer.writerow(row)
        kept_rows += 1

print(f"Done! Saved {kept_rows} pure knowledge paths to {output_file}.")