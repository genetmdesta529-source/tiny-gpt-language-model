
from datasets import load_dataset

# 1. Download and load the WikiText-2 dataset
dataset = load_dataset(
    "Salesforce/wikitext",
    "wikitext-2-raw-v1"
)

# 2. Display the available dataset splits
print(dataset)

# 3. Display the first training example
print(dataset["train"][0])
