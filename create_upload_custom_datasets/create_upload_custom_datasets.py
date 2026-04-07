from datasets import Dataset,DatasetDict
import pandas as pd

data ={
    "text": [
        "Hugging Face provides powerful tools for NLP.",
        "Tokenization is a crucial step in text preprocessing.",
        "Transformers have revolutionized natural language processing."
    ],
    "label": [0, 1, 2]
}
df= pd.DataFrame(data)
dataset=Dataset.from_pandas(df)
print(dataset)
dataset=dataset.train_test_split(test_size=0.33)
dataset_dict=DatasetDict({
    "train": dataset["train"],
    "test": dataset["test"]}) 
print(dataset_dict)
dataset_name = "custom-news-demo"
DatasetDict.push_to_hub(dataset_dict, repo_id=f"gliu7717/{dataset_name}")

from datasets import load_dataset
loaded_dataset = load_dataset("gliu7717/custom-news-demo")
print(loaded_dataset)
