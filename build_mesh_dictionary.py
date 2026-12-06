import requests
import time
import json
import os 


# MeSH API endpoints
mesh_term_url = "https://id.nlm.nih.gov/mesh/lookup/term"
sparql_url = "https://id.nlm.nih.gov/mesh/sparql"


# Retrieve alternative terms from the same MeSH concept
def get_mesh_concept_terms(word):

    try:
        # Search for an exact MeSH entry term
        response = requests.get(
            mesh_term_url,
            params={
                "label": word,
                "match": "exact",
                "limit": 10
            },
            timeout=30
        )

        response.raise_for_status()
        results = response.json()

        # Return an empty list if no term is found
        if not results:
            return []

        # Skip ambiguous search results
        if len(results) > 1:
            print(f"Multiple matches found for {word}")
            return []

        # Extract the MeSH term ID
        term_id = results[0]["resource"].split("/")[-1]

        # Build a SPARQL query using the term ID
        query = f"""
        PREFIX meshv: <http://id.nlm.nih.gov/mesh/vocab#>
        PREFIX mesh: <http://id.nlm.nih.gov/mesh/>
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

        SELECT DISTINCT ?conceptLabel ?termLabel
        FROM <http://id.nlm.nih.gov/mesh>
        WHERE {{
            ?concept meshv:term mesh:{term_id} .
            ?concept rdfs:label ?conceptLabel .
            ?concept meshv:term ?term .
            ?term rdfs:label ?termLabel .
        }}
        """

        # Retrieve terms associated with the same concept
        response = requests.get(
            sparql_url,
            params={
                "query": query,
                "format": "JSON",
                "inference": "true"
            },
            timeout=30
        )

        response.raise_for_status()
        data = response.json()

        # Extract the query results
        bindings = data["results"]["bindings"]

        # Check for ambiguous concepts
        concepts = {
            row["conceptLabel"]["value"]
            for row in bindings
        }

        if len(concepts) > 1:
            print(f"Multiple concepts found for {word}")
            return []

        # Extract alternative terms in lowercase
        alternative_terms = set()

        for row in bindings:
            term = row["termLabel"]["value"].lower()

            # Exclude the original word
            if term != word.lower():
                alternative_terms.add(term)

        # Return unique alternative terms
        return sorted(alternative_terms)

    except requests.exceptions.RequestException as error:
        print(f"Request failed for {word}: {error}")
        return None


# Load candidate terms
with open("mesh_candidates.json", "r", encoding="utf-8") as file:
    mesh_candidates = json.load(file)

# Load existing dictionary if available
if os.path.exists("mesh_dictionary.json"):
    with open("mesh_dictionary.json", "r", encoding="utf-8") as file:
        mesh_dictionary = json.load(file)
else:
    mesh_dictionary = {}

# Initialize a list for failed requests
failed_terms = []

# Retrieve alternative terms for each candidate
print("\n--- Building MeSH Dictionary ---")

for i, word in enumerate(mesh_candidates, start=1):

    # Skip terms that have already been processed successfully
    if word in mesh_dictionary:
        continue

    # Display processing progress
    print(
        f"[{i}/{len(mesh_candidates)}] Searching: {word}",
        flush=True
    )

    # Retrieve alternative MeSH terms
    terms = get_mesh_concept_terms(word)

    # Handle failed requests
    if terms is None:
        failed_terms.append(word)
        continue

    # Store the search result
    mesh_dictionary[word] = terms

    print(f"{word}: {terms}")

    # Save the dictionary after each successful search
    with open("mesh_dictionary.json", "w", encoding="utf-8") as file:
        json.dump(mesh_dictionary, file, indent=4)

    # Add a delay between searches
    time.sleep(1)

# Calculate summary statistics
matched_terms = sum(
    1 for word in mesh_candidates
    if mesh_dictionary.get(word)
)

processed_terms = sum(
    1 for word in mesh_candidates
    if word in mesh_dictionary
)

print("\n--- MeSH Dictionary Summary ---")
print("Total candidates:", len(mesh_candidates))
print("Processed terms:", processed_terms)
print("Terms with alternatives:", matched_terms)
print("Failed requests:", len(failed_terms))
print("Failed terms:", failed_terms)