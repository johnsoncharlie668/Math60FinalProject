import gzip

file_path = '../clickstream-enwiki-2026-04.tsv.gz'  # Update with your exact filename

with gzip.open(file_path, 'rt', encoding='utf-8') as f:
    for i in range(20): # Change this number to see more rows
        print(f.readline().strip())