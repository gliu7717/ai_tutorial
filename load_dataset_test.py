from datasets import load_dataset
dataset = load_dataset("nvidia/ToolScale")
print(dataset)

train_dataset = dataset["train"]
print(train_dataset)

my_new_dataset = train_dataset.select(range(100))
my_new_dataset.push_to_hub("gliu7717/my-new-dataset")
