!pip install datasets transformers torch bertopic

from datasets import load_dataset
import torch
from transformers import AutoModel, AutoTokenizer
from bertopic import BERTopic
import numpy as np
