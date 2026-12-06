import requests
import time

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


# Test the concept-based expansion
test_words = [
    "cancer",
    "tumor",
    "hypertension",
    "protein",
    "ubiquitin",
    "diabetes mellitus"
]

print("\n--- MeSH Concept Expansion Test ---")

for word in test_words:

    print(f"\nSearching for: {word}", flush=True)

    terms = get_mesh_concept_terms(word)

    print(f"{word}: {terms}")

    # Add a delay between searches
    time.sleep(1)