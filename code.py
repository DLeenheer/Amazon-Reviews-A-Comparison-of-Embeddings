# my ipynb file uploaded in a preview format here is the code in a python format
# the indicated cell number coresponds to the cell in the original ipynb format
# this code is designed to be run one cell at a time from top to bottom

# cell 1
!pip install datasets transformers torch bertopic

from datasets import load_dataset
import torch
from transformers import AutoModel, AutoTokenizer
from bertopic import BERTopic
import numpy as np


# cell 2
# Once the .jsonl.gz category files are uploaded to the same directory as this file proceed with this code
# This cell creates the subset groupings used in the following cells

categories = ["Software", "Grocery_and_Gourmet_Food"]
target_count = 2000
filtered_reviews = {}

for cat in categories:
    file_path = f"{cat}.jsonl.gz"

    dataset_low = load_dataset("json", data_files=file_path, split="train", streaming=True)

    low_reviews = []
    for record in dataset_low:
        # rating is the number of stars of the review
        rating = record.get("rating")
        # filter for 1 to 2-star reviews
        if rating is not None and 1.0 <= rating <= 2.0:
            text_content = f"{record.get('title', '')} {record.get('text', '')}".strip()
            #
            if text_content:
                low_reviews.append(text_content)
                if len(low_reviews) >= target_count:
                    break
    filtered_reviews[f"{cat}_low"] = low_reviews
    print(f"Collected {len(low_reviews)} low-star reviews for {cat}.")

    # same as above but for 4-5 star review subset
    dataset_high = load_dataset("json", data_files=file_path, split="train", streaming=True)
    high_reviews = []
    for record in dataset_high:
        rating = record.get("rating")
        if rating is not None and 4.0 <= rating <= 5.0:
            text_content = f"{record.get('title', '')} {record.get('text', '')}".strip()
            if text_content:
                high_reviews.append(text_content)
                if len(high_reviews) >= target_count:
                    break
    filtered_reviews[f"{cat}_high"] = high_reviews
    print(f"Collected {len(high_reviews)} high-star reviews for {cat}.")

#use GPU when available, use cpu as backup
device = "cuda" if torch.cuda.is_available() else "cpu"
#setting up BLaIR
tokenizer = AutoTokenizer.from_pretrained("hyp1231/blair-roberta-base")
model = AutoModel.from_pretrained("hyp1231/blair-roberta-base").to(device)
model.eval()

def get_embeddings(texts, batch_size=32):
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        inputs = tokenizer(batch, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)

        with torch.no_grad():
            embeddings = model(**inputs, return_dict=True).last_hidden_state[:, 0]
            embeddings = embeddings / embeddings.norm(dim=1, keepdim=True)
            all_embeddings.append(embeddings.cpu())

    return torch.cat(all_embeddings, dim=0)

# compute BLaIR embeddings for the subset
blair_embeddings = {}
for key, texts in filtered_reviews.items():
    tensor_emb = get_embeddings(texts)
    blair_embeddings[key] = tensor_emb.cpu().numpy()


#cell 3
#enter the subset for BLaIR analysis, options for my project are Software_low, Software_high, Grocery_and_Gourmet_Food_low, Grocery_and_Gourmet_Food_high
current_subset_key = "Grocery_and_Gourmet_Food_high"

#making sure the BLaIR embeddings are used vs. default
blair_topic_model = BERTopic(embedding_model=None)

#fit model
topics, probabilities = blair_topic_model.fit_transform(filtered_reviews[current_subset_key], blair_embeddings[current_subset_key])

#checking results
info_blair = blair_topic_model.get_topic_info()
print(blair_topic_model.get_topic_info().head(10))

outlier_row = info_blair[info_blair['Topic'] == -1]
outlier_count = outlier_row['Count'].values[0] if not outlier_row.empty else 0
print(f"Number of outliers: {outlier_count}")


# cell 4
for r in filtered_reviews[current_subset_key][:5]:
  print(r[:150], "\n")


# cell 5
#standard embeddings with all-MiniLM-L6-v2
base_model = BERTopic(embedding_model="all-MiniLM-L6-v2")
base_topics, base_probs = base_model.fit_transform(filtered_reviews[current_subset_key])

print(base_model.get_topic_info().head(10))

info = base_model.get_topic_info()
outlier_row = info[info['Topic'] == -1]
outlier_count = outlier_row['Count'].values[0] if not outlier_row.empty else 0
print(f"Number of outliers: {outlier_count}")

# cell 6
for r in filtered_reviews[current_subset_key][:5]:
  print(r[:150], "\n")
