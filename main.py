import pandas as pd

# Load the documents
df = pd.read_json("data/all_docs_9.jsonl", lines=True)

# Display the first 5 documents
print(df.head())

# Display the dataset dimensions
print(df.shape)

# Display general information
df.info()