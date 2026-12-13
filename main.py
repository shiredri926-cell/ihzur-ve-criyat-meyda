import pandas as pd
import spacy
from collections import Counter
import requests
import time
import json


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


    # Task 2.2 - Text Cleaning

def clean_text(text):
    doc = nlp(text)

    clean_tokens = []

    for token in doc:

        if token.is_space:
            continue

        if token.is_stop:
            continue

        if token.is_punct:
            continue

        if token.like_url:
            continue

        if token.like_email:
            continue

        clean_tokens.append(token.text.lower())

    return clean_tokens

# Clean titles and abstracts separately

df["clean_title_tokens"] = df["title"].apply(clean_text)

df["clean_abstract_tokens"] = df["abstract"].apply(clean_text)
# Display cleaning examples

print("\n--- Text Cleaning Examples ---")

print("\nTitle before cleaning:")
print(df["title_tokens"].iloc[0])

print("\nTitle after cleaning:")
print(df["clean_title_tokens"].iloc[0])

print("\nAbstract before cleaning:")
print(df["abstract_tokens"].iloc[0])

print("\nAbstract after cleaning:")
print(df["clean_abstract_tokens"].iloc[0])

# Task 2.2 - Section A
# Total unique tokens after cleaning

unique_clean_title_tokens = set(
    token for tokens in df["clean_title_tokens"]
    for token in tokens
)

unique_clean_abstract_tokens = set(
    token for tokens in df["clean_abstract_tokens"]
    for token in tokens
)

print("\n--- Total Unique Tokens After Cleaning ---")

print("Title:", len(unique_clean_title_tokens))
print("Abstract:", len(unique_clean_abstract_tokens))

# Task 2.2 - Section B
# Average unique tokens per document after cleaning

df["clean_title_unique_count"] = df["clean_title_tokens"].apply(
    lambda tokens: len(set(tokens))
)

df["clean_abstract_unique_count"] = df["clean_abstract_tokens"].apply(
    lambda tokens: len(set(tokens))
)

avg_clean_title_unique = df["clean_title_unique_count"].mean()
avg_clean_abstract_unique = df["clean_abstract_unique_count"].mean()

print("\n--- Average Unique Tokens After Cleaning ---")

print("Title:", round(avg_clean_title_unique, 2))
print("Abstract:", round(avg_clean_abstract_unique, 2))
# Task 2.2 - Section C
# Token frequency after cleaning

clean_title_freq = Counter(
    token for tokens in df["clean_title_tokens"]
    for token in tokens
)

clean_abstract_freq = Counter(
    token for tokens in df["clean_abstract_tokens"]
    for token in tokens
)

# Top 20 most frequent tokens after cleaning

print("\n--- Top 20 Most Frequent Clean Title Tokens ---")

for token, count in clean_title_freq.most_common(20):
    print(f"{token}: {count}")

print("\n--- Top 20 Most Frequent Clean Abstract Tokens ---")

for token, count in clean_abstract_freq.most_common(20):
    print(f"{token}: {count}")

    # Top 20 least frequent tokens after cleaning

clean_title_rare = sorted(
    clean_title_freq.items(),
    key=lambda x: (x[1], x[0])
)[:20]

clean_abstract_rare = sorted(
    clean_abstract_freq.items(),
    key=lambda x: (x[1], x[0])
)[:20]

print("\n--- Top 20 Least Frequent Clean Title Tokens ---")

for token, count in clean_title_rare:
    print(f"{token}: {count}")

print("\n--- Top 20 Least Frequent Clean Abstract Tokens ---")

for token, count in clean_abstract_rare:
    print(f"{token}: {count}")


    # Task 2.3 - Linguistic Processing

# Load the English language model
nlp_model = spacy.load("en_core_web_sm")

# Test lemmatization

sample_text = "The researchers studied cells and genes in patients."

doc = nlp_model(sample_text)

print("\n--- Lemmatization Test ---")

for token in doc:
    print(f"{token.text} -> {token.lemma_}")

    # Words and medical terms that should be preserved
protected_words = {"no", "not", "without", "never"}
protected_abbreviations = {"CA"}
# Preserve medical terms and scientific names
protected_medical_terms = {
    "diabetes",
    "elegans",
    "saccharomyces"
}


# Linguistic processing function
def linguistic_processing(text):

    # Process the original text using the trained language model
    doc = nlp_model(text)

    # Initialize an empty list for processed tokens
    processed_tokens = []

    for token in doc:

        # Remove whitespace and punctuation
        if token.is_space or token.is_punct:
            continue

        # Remove URLs and email addresses
        if token.like_url or token.like_email:
            continue

        # Preserve important medical abbreviations
        if token.text in protected_abbreviations:
            processed_tokens.append(token.text.lower())
            continue

        # Remove stop words while preserving negation words
        if token.is_stop and token.text.lower() not in protected_words:
            continue

        # Preserve medical terms to prevent incorrect lemmatization
        if token.text.lower() in protected_medical_terms:
            lemma = token.text.lower()
        else:
            # Convert the token to its lowercase dictionary form
            lemma = token.lemma_.lower()

        # Add the processed token to the list
        processed_tokens.append(lemma)

    # Return the processed tokens
    return processed_tokens

# Apply linguistic processing
print("\nProcessing titles...", flush=True)

df["lemma_title_tokens"] = df["title"].apply(
    linguistic_processing
)

print("Titles completed.", flush=True)

print("\nProcessing abstracts...", flush=True)

df["lemma_abstract_tokens"] = df["abstract"].apply(
    linguistic_processing
)

print("Abstracts completed.", flush=True)
# Display linguistic processing examples

print("\n--- Linguistic Processing Examples ---")

print("\nTitle after cleaning:")
print(df["clean_title_tokens"].iloc[0])

print("\nTitle after lemmatization:")
print(df["lemma_title_tokens"].iloc[0])

print("\nAbstract after cleaning:")
print(df["clean_abstract_tokens"].iloc[0])

print("\nAbstract after lemmatization:")
print(df["lemma_abstract_tokens"].iloc[0])

# Identify candidate terms for MeSH expansion

# Calculate token frequencies after lemmatization
lemma_title_freq = Counter(
    token
    for tokens in df["lemma_title_tokens"]
    for token in tokens
)

lemma_abstract_freq = Counter(
    token
    for tokens in df["lemma_abstract_tokens"]
    for token in tokens
)

# Select the 100 most frequent alphabetic title tokens
title_candidates = [
    word
    for word, count in lemma_title_freq.most_common()
    if word.isalpha()
    and len(word) > 1
    and word not in protected_words
][:100]

# Select the 100 most frequent alphabetic abstract tokens
abstract_candidates = [
    word
    for word, count in lemma_abstract_freq.most_common()
    if word.isalpha()
    and len(word) > 1
    and word not in protected_words
][:100]

# Combine both lists and remove duplicates
mesh_candidates = sorted(
    set(title_candidates + abstract_candidates)
)

# Display the selected terms
print("\n--- MeSH Candidate Terms ---")

print("Title candidates:", len(title_candidates))
print("Abstract candidates:", len(abstract_candidates))
print("Total unique candidates:", len(mesh_candidates))

print("\nSelected terms:")
print(mesh_candidates)

# Save candidate terms to a JSON file
with open("mesh_candidates.json", "w", encoding="utf-8") as file:
    json.dump(mesh_candidates, file, indent=4)

print("\nMeSH candidate terms saved successfully.")

# Task 2.3 - MeSH Dictionary Normalization

# Load the local MeSH dictionary
with open("mesh_dictionary.json", "r", encoding="utf-8") as file:
    mesh_dictionary = json.load(file)

# Initialize a normalized dictionary
normalized_mesh_dictionary = {}

# Exclude terms with potentially misleading expansions
excluded_terms = {
    "function",
    "family",
    "form",
    "saccharomyces"
}

# Normalize alternative terms
for word, alternatives in mesh_dictionary.items():

    if word not in mesh_candidates:
        continue

    if word in excluded_terms:
        continue

    normalized_alternatives = set()

    for term in alternatives:

        # Skip inverted expressions containing commas
        if "," in term:
            continue

        # Apply linguistic processing
        tokens = linguistic_processing(term)

        # Represent multi-word expressions as a single token
        normalized_term = "_".join(tokens)

        # Exclude empty terms and the original word
        if normalized_term and normalized_term != word:
            normalized_alternatives.add(normalized_term)

    # Store terms that have meaningful alternatives
    if normalized_alternatives:
        normalized_mesh_dictionary[word] = sorted(
            normalized_alternatives
        )


# Remove problematic or redundant alternative terms
excluded_alternatives = {
    "caenorhabditide",
    "epitheliomas",
    "man_taxonomy",
    "modern_man",
    "neoplasms"
}

# Filter the normalized dictionary
for word in list(normalized_mesh_dictionary):

    normalized_mesh_dictionary[word] = [
        term
        for term in normalized_mesh_dictionary[word]
        if term not in excluded_alternatives
    ]

    # Remove entries without remaining alternatives
    if not normalized_mesh_dictionary[word]:
        del normalized_mesh_dictionary[word]

# Task 2.3 - MeSH Vocabulary Expansion

# Expand document tokens using the normalized MeSH dictionary
def expand_with_mesh(tokens):

    # Preserve the original tokens and their frequencies
    expanded_tokens = tokens.copy()

    # Track terms already present in the document
    existing_tokens = set(tokens)

    # Search for alternatives for each original token
    for token in tokens:

        alternatives = normalized_mesh_dictionary.get(token, [])

        for alternative in alternatives:

            # Add each new alternative only once per document field
            if alternative not in existing_tokens:

                expanded_tokens.append(alternative)

                existing_tokens.add(alternative)

    return expanded_tokens


# Apply MeSH expansion to titles
df["mesh_title_tokens"] = df["lemma_title_tokens"].apply(
    expand_with_mesh
)

# Apply MeSH expansion to abstracts
df["mesh_abstract_tokens"] = df["lemma_abstract_tokens"].apply(
    expand_with_mesh
)

# Display examples before and after MeSH expansion
print("\n--- MeSH Vocabulary Expansion Examples ---")

print("\nTitle before expansion:")
print(df["lemma_title_tokens"].iloc[0])

print("\nTitle after expansion:")
print(df["mesh_title_tokens"].iloc[0])

print("\nAbstract before expansion:")
print(df["lemma_abstract_tokens"].iloc[0])

print("\nAbstract after expansion:")
print(df["mesh_abstract_tokens"].iloc[0])

# Display the normalized dictionary
print("\n--- Normalized MeSH Dictionary ---")

for word, alternatives in normalized_mesh_dictionary.items():
    print(f"{word}: {alternatives}")

print("\nTerms before normalization:",
      sum(bool(terms) for terms in mesh_dictionary.values()))

print("Terms after normalization and filtering:",
      len(normalized_mesh_dictionary))

# Task 2.3 - Section A
# Total unique tokens after linguistic processing and MeSH expansion

unique_mesh_title_tokens = set(
    token for tokens in df["mesh_title_tokens"]
    for token in tokens
)

unique_mesh_abstract_tokens = set(
    token for tokens in df["mesh_abstract_tokens"]
    for token in tokens
)

print("\n--- Total Unique Tokens After MeSH Expansion ---")

print("Title:", len(unique_mesh_title_tokens))
print("Abstract:", len(unique_mesh_abstract_tokens))

# Task 2.3 - Section B
# Average unique tokens per document after MeSH expansion

df["mesh_title_unique_count"] = df["mesh_title_tokens"].apply(
    lambda tokens: len(set(tokens))
)

df["mesh_abstract_unique_count"] = df["mesh_abstract_tokens"].apply(
    lambda tokens: len(set(tokens))
)

avg_mesh_title_unique = df["mesh_title_unique_count"].mean()
avg_mesh_abstract_unique = df["mesh_abstract_unique_count"].mean()

print("\n--- Average Unique Tokens After MeSH Expansion ---")

print("Title:", round(avg_mesh_title_unique, 2))
print("Abstract:", round(avg_mesh_abstract_unique, 2))

# Task 2.3 - Section C
# Token frequency after MeSH expansion

mesh_title_freq = Counter(
    token for tokens in df["mesh_title_tokens"]
    for token in tokens
)

mesh_abstract_freq = Counter(
    token for tokens in df["mesh_abstract_tokens"]
    for token in tokens
)

# Top 20 most frequent tokens

print("\n--- Top 20 Most Frequent MeSH Title Tokens ---")

for token, count in mesh_title_freq.most_common(20):
    print(f"{token}: {count}")

print("\n--- Top 20 Most Frequent MeSH Abstract Tokens ---")

for token, count in mesh_abstract_freq.most_common(20):
    print(f"{token}: {count}")


# Top 20 least frequent tokens

mesh_title_rare = sorted(
    mesh_title_freq.items(),
    key=lambda x: (x[1], x[0])
)[:20]

mesh_abstract_rare = sorted(
    mesh_abstract_freq.items(),
    key=lambda x: (x[1], x[0])
)[:20]

print("\n--- Top 20 Least Frequent MeSH Title Tokens ---")

for token, count in mesh_title_rare:
    print(f"{token}: {count}")

print("\n--- Top 20 Least Frequent MeSH Abstract Tokens ---")

for token, count in mesh_abstract_rare:
    print(f"{token}: {count}")


# Intermediate statistics after linguistic processing
print("\n--- Statistics After Lemmatization ---")

# Total unique tokens
print("Unique title tokens:", len(lemma_title_freq))
print("Unique abstract tokens:", len(lemma_abstract_freq))

# Average unique tokens per document
avg_lemma_title = df["lemma_title_tokens"].apply(
    lambda tokens: len(set(tokens))
).mean()

avg_lemma_abstract = df["lemma_abstract_tokens"].apply(
    lambda tokens: len(set(tokens))
).mean()

print("Average unique title tokens:", round(avg_lemma_title, 2))
print("Average unique abstract tokens:", round(avg_lemma_abstract, 2))

# Measure the number of tokens added by MeSH
title_added = (
    df["mesh_title_tokens"].apply(len)
    - df["lemma_title_tokens"].apply(len)
)

abstract_added = (
    df["mesh_abstract_tokens"].apply(len)
    - df["lemma_abstract_tokens"].apply(len)
)

print("\n--- MeSH Expansion Impact ---")

print("Total tokens added to titles:", title_added.sum())
print("Total tokens added to abstracts:", abstract_added.sum())

print("Titles expanded:", (title_added > 0).sum())
print("Abstracts expanded:", (abstract_added > 0).sum())


# # Task 2.3 - MeSH Vocabulary Expansion

# # MeSH API endpoint
# mesh_url = "https://id.nlm.nih.gov/mesh/lookup/descriptor"

# # Search parameters
# params = {
#     "label": "hypertension",
#     "match": "exact",
#     "limit": 10
# }

# # Send a request to the MeSH API
# response = requests.get(mesh_url, params=params, timeout=30)

# # Check if the request was successful
# response.raise_for_status()

# # Convert the response to JSON
# mesh_results = response.json()

# # Display the results
# print("\n--- MeSH API Test ---")
# print(mesh_results)

# # Retrieve MeSH descriptor details

# mesh_details_url = "https://id.nlm.nih.gov/mesh/lookup/details"

# # Extract the descriptor ID from the search result
# descriptor_id = mesh_results[0]["resource"].split("/")[-1]

# # Define request parameters
# details_params = {
#     "descriptor": descriptor_id,
#     "includes": "terms"
# }

# # Send a request to retrieve descriptor details
# details_response = requests.get(
#     mesh_details_url,
#     params=details_params,
#     timeout=30
# )

# # Check if the request was successful
# details_response.raise_for_status()

# # Convert the response to JSON
# mesh_details = details_response.json()

# # Display the descriptor details
# print("\n--- MeSH Descriptor Details ---")
# print(mesh_details)

# # Function to retrieve alternative MeSH terms
# # Function to retrieve alternative MeSH terms
# def get_mesh_terms(word):

#     # Try the request up to three times
#     for attempt in range(3):

#         try:
#             # Search for an exact descriptor match
#             response = requests.get(
#                 mesh_url,
#                 params={
#                     "label": word,
#                     "match": "exact",
#                     "limit": 10
#                 },
#                 timeout=30
#             )

#             response.raise_for_status()
#             results = response.json()

#             # Return an empty list if no descriptor is found
#             if not results:
#                 return []

#             # Extract the descriptor ID
#             descriptor_id = results[0]["resource"].split("/")[-1]

#             # Retrieve descriptor details
#             details_response = requests.get(
#                 mesh_details_url,
#                 params={
#                     "descriptor": descriptor_id,
#                     "includes": "terms"
#                 },
#                 timeout=30
#             )

#             details_response.raise_for_status()
#             details = details_response.json()

#             # Extract alternative terms
#             alternative_terms = []

#             for term in details.get("terms", []):
#                 if not term["preferred"]:
#                     alternative_terms.append(term["label"].lower())

#             return alternative_terms

#         except requests.exceptions.RequestException as error:

#             # Display the connection error
#             print(f"Attempt {attempt + 1} failed for {word}: {error}")

#             # Wait before retrying
#             if attempt < 2:
#                 time.sleep(3)

#     # Return None if all attempts fail
#     return None


# # Test official MeSH descriptor labels
# test_words = [
#     "hypertension",
#     "neoplasms",
#     "diabetes mellitus",
#     "proteins",
#     "ubiquitin"
# ]

# print("\n--- MeSH Expansion Test ---")

# for word in test_words:

#     print(f"Searching for: {word}", flush=True)

#     terms = get_mesh_terms(word)

#     print(f"{word}: {terms}")

#     # Add a delay between requests
#     time.sleep(1)

# Task 2.4 - Unique Token Distribution

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Histogram of unique tokens in titles
plt.figure(figsize=(10, 6))
plt.hist(df["mesh_title_unique_count"],
         bins=range(0, int(df["mesh_title_unique_count"].max()) + 2),
         align="left", edgecolor="black")
plt.title("Distribution of Unique Tokens in Titles")
plt.xlabel("Number of Unique Tokens")
plt.ylabel("Number of Documents")
plt.tight_layout()
plt.savefig("histogram_titles.png", dpi=300)
plt.close()

# Histogram of unique tokens in abstracts
plt.figure(figsize=(10, 6))
plt.hist(df["mesh_abstract_unique_count"],
         bins=range(0, int(df["mesh_abstract_unique_count"].max()) + 2),
         align="left", edgecolor="black")
plt.title("Distribution of Unique Tokens in Abstracts")
plt.xlabel("Number of Unique Tokens")
plt.ylabel("Number of Documents")
plt.tight_layout()
plt.savefig("histogram_abstracts.png", dpi=300)
plt.close()

# Analysis of extreme cases

def analyze_extremes(data, field, label):
    print(f"\n--- {label} ---")

    for _, row in data.iterrows():
        before = set(row[f"lemma_{field}_tokens"])
        after = set(row[f"mesh_{field}_tokens"])

        print("\nDocument ID:", row["doc_id"])
        print("Original text:", row[field])
        print("Unique tokens before MeSH:", len(before))
        print("Unique tokens after MeSH:", len(after))
        print("New unique MeSH tokens:", sorted(after - before))
        print("-" * 60)


analyze_extremes(
    df.nsmallest(5, "mesh_title_unique_count"),
    "title", "Titles with the fewest unique tokens"
)

analyze_extremes(
    df.nlargest(5, "mesh_title_unique_count"),
    "title", "Titles with the most unique tokens"
)

non_empty_abstracts = df[df["mesh_abstract_unique_count"] > 0]

analyze_extremes(
    non_empty_abstracts.nsmallest(5, "mesh_abstract_unique_count"),
    "abstract", "Abstracts with the fewest unique tokens"
)

analyze_extremes(
    df.nlargest(5, "mesh_abstract_unique_count"),
    "abstract", "Abstracts with the most unique tokens"
)

print("\nAbstracts with zero unique tokens:",
      (df["mesh_abstract_unique_count"] == 0).sum())

      # Descriptive statistics for unique token distributions

print("\n--- Title Distribution Statistics ---")
print(df["mesh_title_unique_count"].describe())

print("\n--- Abstract Distribution Statistics ---")
print(df["mesh_abstract_unique_count"].describe())

print("\nMost common title unique token count:")
print(df["mesh_title_unique_count"].mode().tolist())

print("\nMost common non-zero abstract unique token count:")
print(non_empty_abstracts["mesh_abstract_unique_count"].mode().tolist())

# Statistics for abstracts with positive token counts

print("\n--- Non-Empty Abstract Statistics ---")

print("Number of non-empty abstracts:",
      len(non_empty_abstracts))

print("Average unique tokens:",
      round(non_empty_abstracts["mesh_abstract_unique_count"].mean(), 2))

print("Number of originally empty abstracts:",
      df["abstract"].str.strip().eq("").sum())


      # Boolean Retrieval - Evaluation of Preprocessing Stages

# Load queries and relevance judgments
queries_df = pd.read_json("data/queries_9.jsonl", lines=True)
qrel_df = pd.read_json("data/qrel_9.jsonl", lines=True)

# Preprocess queries using the same methods as documents

queries_df["query_tokens"] = queries_df["title"].apply(tokenize)

queries_df["clean_query_tokens"] = queries_df["title"].apply(clean_text)

queries_df["lemma_query_tokens"] = queries_df["title"].apply(
    linguistic_processing
)



# Boolean Retrieval Model

def boolean_retrieval(query_tokens, title_col, abstract_col,
                      operator="AND", use_mesh=False):

    retrieved_docs = set()

    if not query_tokens:
        return retrieved_docs

    # Create groups of query terms and their MeSH alternatives
    query_groups = []

    for token in query_tokens:
        alternatives = {token}

        if use_mesh:
            alternatives.update(
                normalized_mesh_dictionary.get(token, [])
            )

        query_groups.append(alternatives)

    # Search each document
    for _, row in df.iterrows():

        document_tokens = (
            set(row[title_col]) | set(row[abstract_col])
        )

        matches = [
            bool(group & document_tokens)
            for group in query_groups
        ]

        if operator == "AND":
            match = all(matches)
        elif operator == "OR":
            match = any(matches)
        else:
            raise ValueError("Unsupported Boolean operator")

        if match:
            retrieved_docs.add(str(row["doc_id"]))

    return retrieved_docs


    # Evaluation Metrics

def evaluate_retrieval(retrieved_docs, relevant_docs):

    retrieved_docs = set(map(str, retrieved_docs))
    relevant_docs = set(map(str, relevant_docs))

    true_positives = len(retrieved_docs & relevant_docs)

    precision = (
        true_positives / len(retrieved_docs)
        if retrieved_docs else 0
    )

    recall = (
        true_positives / len(relevant_docs)
        if relevant_docs else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0
    )

    return precision, recall, f1


    # Evaluate all preprocessing stages

stages = {
    "Tokenization": (
        "query_tokens",
        "title_tokens",
        "abstract_tokens"
    ),
    "Text Cleaning": (
        "clean_query_tokens",
        "clean_title_tokens",
        "clean_abstract_tokens"
    ),
    "Lemmatization": (
        "lemma_query_tokens",
        "lemma_title_tokens",
        "lemma_abstract_tokens"
    ),
    "MeSH Expansion": (
        "lemma_query_tokens",
        "mesh_title_tokens",
        "mesh_abstract_tokens"
    )
}

results = []

for _, query in queries_df.iterrows():

    query_id = str(query["query_id"])

    relevant_docs = qrel_df.loc[
        qrel_df["query_id"].astype(str) == query_id,
        "rel_docs"
    ].iloc[0]

    for stage, columns in stages.items():

        query_col, title_col, abstract_col = columns

        for operator in ["AND", "OR"]:

            retrieved = boolean_retrieval(
                query[query_col],
                title_col,
                abstract_col,
                operator=operator,
                use_mesh=(stage == "MeSH Expansion")
            )

            precision, recall, f1 = evaluate_retrieval(
                retrieved, relevant_docs
            )

            results.append({
                "Query ID": query_id,
                "Stage": stage,
                "Operator": operator,
                "Retrieved": len(retrieved),
                "Relevant": len(set(relevant_docs)),
                "Precision": precision,
                "Recall": recall,
                "F1-score": f1
            })

results_df = pd.DataFrame(results)

print("\n--- Evaluation Results for All Stages ---")
print(results_df.round(4).to_string(index=False))

# Average evaluation metrics across all queries

summary_df = results_df.groupby(
    ["Stage", "Operator"],
    sort=False
)[["Precision", "Recall", "F1-score"]].mean().reset_index()

print("\n--- Average Evaluation Results ---")
print(summary_df.round(4).to_string(index=False))

