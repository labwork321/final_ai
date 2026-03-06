from datasets import load_dataset
ds = load_dataset("Hemg/AI-Generated-vs-Real-Images-Datasets", split='train', streaming=True)
example = next(iter(ds))
# Inspect properties
print(f"Features: {example.keys()}")
# The dataset card usually says 0: fake, 1: real or vice versa.
# Let's try to infer from a few examples if possible, or just check metadata if it was there.
# But better: Check the 'label' feature info.
ds_full = load_dataset("Hemg/AI-Generated-vs-Real-Images-Datasets")
print(f"Label Info: {ds_full['train'].features['label']}")
