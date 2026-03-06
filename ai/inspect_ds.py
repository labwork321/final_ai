from datasets import load_dataset
try:
    ds = load_dataset("Hemg/AI-Generated-vs-Real-Images-Datasets", split='train', streaming=True)
    example = next(iter(ds))
    print(f"Features: {example.keys()}")
    if 'label' in example:
        print(f"Label type: {type(example['label'])}")
except Exception as e:
    print(f"Error: {e}")
