import csv

file_path = 'internal_semantic_navigation_only.tsv'  # Update with your exact filename

with open(file_path, 'r', encoding='utf-8') as f:
    for i in range(100000): # Change this number to see more rows
        print(f.readline().strip())