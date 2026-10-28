
import tiktoken
from datasets import load_dataset
import random
import torch
# PART 1: Test our tokenizer
tokenizer = tiktoken.get_encoding("gpt2")

sentences = [
    "I love Ethiopia",
    "Machine learning helps computers learn patterns.",
    "A language model predicts the next token.",
    "Python is useful for building AI applications.",
    "The student is learning how transformers work."
]

for sentence in sentences:
    token_ids = tokenizer.encode(sentence)
    decoded_text = tokenizer.decode(token_ids)

    print("\nOriginal:", sentence)
    print("Token IDs:", token_ids)
    print("Decoded:", decoded_text)

    assert decoded_text == sentence

print("\nAll five tokenizer tests passed!")

# PART 2: Load the WikiText-2 dataset
dataset = load_dataset(
    "Salesforce/wikitext",
    "wikitext-2-raw-v1"
)

print("\nDataset before removing empty rows:")
print(dataset)

# PART 3: Remove rows that contain only whitespace or are empty
dataset = dataset.filter(
    lambda example: example["text"].strip() != ""
)

print("\nDataset after removing empty rows:")
print(dataset)

# PART 4: Display one non-empty training example
print("\nFirst training example:")
print(dataset["train"][0]["text"])

# PART 5: Tokenize the training text

# Take the text from the first 5 training examples
sample_texts = dataset["train"]["text"][:5]

# Convert each text example into a list of token IDs
tokenized_texts = [
    tokenizer.encode(text)
    for text in sample_texts
] 

# Display the results
for i, tokens in enumerate(tokenized_texts):
    print(f"\nExample {i + 1}")
    print("Text:", sample_texts[i])
    print("Token IDs:", tokens)
    print("Number of tokens:", len(tokens))

# PART 6: Create fixed-length token sequences

CONTEXT_LENGTH = 64

# Use the first 100 training examples for our initial experiment
training_texts = dataset["train"]["text"][:100]

# Combine the text into one long string
combined_text = "\n".join(training_texts)

# Convert the combined text into token IDs
all_token_ids = tokenizer.encode(combined_text)

print("\nTotal token IDs:", len(all_token_ids))

# Keep only complete chunks of CONTEXT_LENGTH tokens
usable_length = (
    len(all_token_ids) // CONTEXT_LENGTH
) * CONTEXT_LENGTH

all_token_ids = all_token_ids[:usable_length]

# Divide the token IDs into equal-sized chunks
sequences = [
    all_token_ids[i:i + CONTEXT_LENGTH]
    for i in range(0, usable_length, CONTEXT_LENGTH)
]

print("Number of sequences:", len(sequences))
print("Length of first sequence:", len(sequences[0]))

# Check that our sequences have the expected size
assert len(sequences) > 0
assert all(len(sequence) == CONTEXT_LENGTH for sequence in sequences)

print("All sequence tests passed!")

# PART 7: Create input and target sequences

inputs = []
targets = []

for sequence in sequences:
    # The input contains every token except the last one
    input_sequence = sequence[:-1]

    # The target contains every token except the first one
    target_sequence = sequence[1:]

    inputs.append(input_sequence)
    targets.append(target_sequence)

print("\nNumber of input sequences:", len(inputs))
print("Number of target sequences:", len(targets))
print("Input sequence length:", len(inputs[0]))
print("Target sequence length:", len(targets[0]))

print("\nFirst input sequence:")
print(inputs[0][:10])

print("\nFirst target sequence:")
print(targets[0][:10])

# Check that inputs and targets align correctly
assert len(inputs) == len(targets)
assert all(
    len(x) == len(y)
    for x, y in zip(inputs, targets)
)

print("\nAll input-target tests passed!")

# PART 8: Create a batch generator


BATCH_SIZE = 4

def get_batch(inputs, targets, batch_size):
    # Randomly select training example indices
    indices = random.sample(
        range(len(inputs)),
        batch_size
    )

    # Collect the selected input and target sequences
    batch_inputs = [inputs[i] for i in indices]
    batch_targets = [targets[i] for i in indices]

    # Convert Python lists into PyTorch tensors
    x = torch.tensor(batch_inputs, dtype=torch.long)
    y = torch.tensor(batch_targets, dtype=torch.long)

    return x, y


# Get one example batch
x, y = get_batch(inputs, targets, BATCH_SIZE)

print("\nInput batch shape:", x.shape)
print("Target batch shape:", y.shape)

# Check that the batch has the expected shape
assert x.shape == (BATCH_SIZE, CONTEXT_LENGTH - 1)
assert y.shape == x.shape

print("Batch tests passed!")
