
import argparse
import time
import ollama

# Receive the question from the command line
parser = argparse.ArgumentParser()
parser.add_argument("question", type=str)
args = parser.parse_args()

question = args.question

# Start measuring time
start_time = time.perf_counter()

# Send the question to Ollama
response = ollama.generate(
    model="llama3.2",
    prompt=question
)

# Calculate time taken
end_time = time.perf_counter()
elapsed_time = end_time - start_time

# Get the answer and token count
answer = response.response
token_count = response.eval_count

# Print the results
print("\nAnswer:")
print(answer)

print(f"\nTime taken: {elapsed_time:.2f} seconds")
print(f"Tokens generated: {token_count}")
