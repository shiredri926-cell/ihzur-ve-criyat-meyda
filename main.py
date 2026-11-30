import pandas as pd
import spacy
from collections import Counter

# Load the documents
df = pd.read_json("data/all_docs_9.jsonl", lines=True)

# Display the first 5 documents
print(df.head())

# Display the dataset dimensions
print(df.shape)

# Display general information
df.info()# Data quality checks

print("\n--- Data Quality Checks ---")

# Missing values
print("\nMissing values:")
print(df.isnull().sum())

# Empty titles
empty_titles = df["title"].str.strip().eq("").sum()
print("\nEmpty titles:", empty_titles)

# Empty abstracts
empty_abstracts = df["abstract"].str.strip().eq("").sum()
print("Empty abstracts:", empty_abstracts)

# Duplicate document IDs
duplicate_ids = df["doc_id"].duplicated().sum()
print("Duplicate document IDs:", duplicate_ids)
# Examine duplicate document IDs

duplicate_docs = df[df["doc_id"].duplicated(keep=False)]

print("\n--- Duplicate Documents ---")
print(duplicate_docs.to_string(index=False))

# Check identical rows
print("\nIdentical rows:", df.duplicated().sum())
# Remove identical duplicate rows
df = df.drop_duplicates().reset_index(drop=True)

print("\n--- Dataset After Duplicate Removal ---")
print("Total documents:", len(df))
print("Duplicate document IDs:", df["doc_id"].duplicated().sum())
print("Empty abstracts:", df["abstract"].str.strip().eq("").sum())

# Task 2.1 - Tokenization

# Initialize an English tokenizer
nlp = spacy.blank("en")

# Tokenization function
def tokenize(text):
    doc = nlp(text)
    return [token.text for token in doc if not token.is_space]

# Tokenize titles and abstracts separately
df["title_tokens"] = df["title"].apply(tokenize)
df["abstract_tokens"] = df["abstract"].apply(tokenize)

# Display tokenization examples
print("\n--- Tokenization Examples ---")

print("\nOriginal title:")
print(df["title"].iloc[0])

print("\nTitle tokens:")
print(df["title_tokens"].iloc[0])

print("\nOriginal abstract:")
print(df["abstract"].iloc[0])

print("\nAbstract tokens:")
print(df["abstract_tokens"].iloc[0])

# Task 2.1 - Section A
# Total unique tokens in the corpus

unique_title_tokens = set(
    token for tokens in df["title_tokens"]
    for token in tokens
)

unique_abstract_tokens = set(
    token for tokens in df["abstract_tokens"]
    for token in tokens
)

print("\n--- Total Unique Tokens ---")

print("Title:", len(unique_title_tokens))
print("Abstract:", len(unique_abstract_tokens))

# Task 2.1 - Section B
# Average unique tokens per document

df["title_unique_count"] = df["title_tokens"].apply(
    lambda tokens: len(set(tokens))
)

df["abstract_unique_count"] = df["abstract_tokens"].apply(
    lambda tokens: len(set(tokens))
)

avg_title_unique = df["title_unique_count"].mean()
avg_abstract_unique = df["abstract_unique_count"].mean()

print("\n--- Average Unique Tokens Per Document ---")

print("Title:", round(avg_title_unique, 2))
print("Abstract:", round(avg_abstract_unique, 2))


# Task 2.1 - Section C
# Token frequency in the corpus

title_freq = Counter(
    token for tokens in df["title_tokens"]
    for token in tokens
)

abstract_freq = Counter(
    token for tokens in df["abstract_tokens"]
    for token in tokens
)
# Top 20 most frequent tokens

print("\n--- Top 20 Most Frequent Title Tokens ---")

for token, count in title_freq.most_common(20):
    print(f"{token}: {count}")

print("\n--- Top 20 Most Frequent Abstract Tokens ---")

for token, count in abstract_freq.most_common(20):
    print(f"{token}: {count}")

    # Top 20 least frequent tokens

title_rare = sorted(
    title_freq.items(),
    key=lambda x: (x[1], x[0])
)[:20]

abstract_rare = sorted(
    abstract_freq.items(),
    key=lambda x: (x[1], x[0])
)[:20]

print("\n--- Top 20 Least Frequent Title Tokens ---")

for token, count in title_rare:
    print(f"{token}: {count}")

print("\n--- Top 20 Least Frequent Abstract Tokens ---")

for token, count in abstract_rare:
    print(f"{token}: {count}")
    