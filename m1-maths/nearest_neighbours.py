import numpy as np
from sentence_transformers import SentenceTransformer
from math_primitives import cosine_similarity

# Load the compact 384-dimensional embedding model (~80 MB on first download)
model = SentenceTransformer("all-MiniLM-L6-v2")

sentences = [
    # Topic 1: Account & Security (0-4)
    "How do I reset my forgotten account password?",
    "I am locked out because my login credentials stopped working.",
    "Enable two-factor authentication to protect your profile from hackers.",
    "Update your recovery email address in the security settings panel.",
    "Unauthorized login attempts were blocked from an unknown device.",

    # Topic 2: Cooking & Food (5-9)
    "Boil the pasta in salted water for ten minutes until al dente.",
    "Simmer crushed tomatoes with garlic, olive oil, and fresh basil.",
    "Preheat the oven to 180 degrees Celsius before baking the bread.",
    "Chop the onions finely and saute them until golden brown.",
    "Whisk the eggs and milk together in a bowl before pouring into the pan.",

    # Topic 3: Python & Software Engineering (10-14)
    "Virtual environments isolate Python dependencies for each project.",
    "Use uv to install packages quickly without version conflicts.",
    "Never commit secret API keys or credentials to a public Git repository.",
    "Docker containers package an application along with its runtime libraries.",
    "Write unit tests to verify that functions return expected outputs.",

    # Topic 4: Space & Astronomy (15-19)
    "Jupiter is the largest gas giant planet in our solar system.",
    "Astronauts aboard the space station experience microgravity every day.",
    "A solar eclipse occurs when the Moon passes between Earth and the Sun.",
    "Telescopes capture infrared light from distant galaxies and nebulae.",
    "Mars has two small moons named Phobos and Deimos."
]

embeddings = model.encode(sentences)  # Shape: (20, 384)
print(f"Encoded {len(sentences)} sentences into matrix of shape: {embeddings.shape}\n")

for i, emb_i in enumerate(embeddings):
    best_score = -1.0
    best_idx = -1

    for j, emb_j in enumerate(embeddings):
        if i == j:  # Skip comparing a sentence with itself
            continue
        score = cosine_similarity(emb_i, emb_j)
        if score > best_score:
            best_score = score
            best_idx = j

    print(f"[{i:02d}] {sentences[i]}")
    print(f"  -> Nearest [{best_idx:02d}] (cosine = {best_score:.3f}): {sentences[best_idx]}\n")