# Amazon Reviews: A Comparison of Embeddings
## Final project for CSPB 3832

### How to Run my code
- My code is modularized in a .ipynb file, designed to be run cell by cell sequentially from the top of the screen to the bottom
- I recommend using Google Colab or a comparable program

### Dependencies - Setup
- the following need to be installed, they are included as the first cell of my coding file
- I have also included a stand-a-lone dependencies file with these to this project

!pip install datasets transformers torch bertopic

from datasets import load_dataset
import torch
from transformers import AutoModel, AutoTokenizer
from bertopic import BERTopic
import numpy as np

- To import the .jsonl.gz category files go to https://amazon-reviews-2023.github.io/ and scroll down to the 'Grouped by Category' section, this section lists the categories
- I selected the Software and Grocery_And_Gourmet_Food categories, but any of the categories can be selected, the category names in code will need to be adjusted accordingly
  - I was not able to upload these two category files to this repository, the code needs to be run in a platform like Google Colab, I was able to load the files to that platform and then pass them into the code functions
