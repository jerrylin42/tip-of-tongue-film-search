'''
encoder.py 

SUMMARY: Uses bge-small as foundation model, which is a lightweight encoder model 
Same model will encode both the query and the catalog text.
Model gives one vector per token, so we use attention pooling to get one vector, then project downwards via projection layer

Attention pooling replaces the default mean pooling technique used by bge-small
- learns dynamic attention weights to emphasize certain tokens over others
- "weighted average"
- a learned linear layer (with its weights adjusted via backprop) projects tokens into these attention weights (after softmax)

AI Attribution: AI used to assist in debugging and providing skeleton framework for class/functions,  and syntax/methods help (such as for attention pooling)
'''
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


#get model
MODEL_NAME = "BAAI/bge-small-en-v1.5"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

#tokenize
def tokenize(texts, max_len):
    """Texts -> padded tensors {input_ids, attention_mask, ...}; attention_mask is 1 for real tokens, 0 for padding"""
    return tokenizer(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")


class BiEncoder(nn.Module):
    def __init__(self, out_dim = 256):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(MODEL_NAME) #pretrained bge-small
        hidden = self.backbone.config.hidden_size 

        #define layers
        self.attention_pool = nn.Linear(hidden, 1) #for pooling to get 1 importance score
        self.projection = nn.Linear(hidden, out_dim) #downward project
        self.norm = nn.LayerNorm(out_dim)
        #set 0s for attention pool step to initialize
        nn.init.zeros_(self.attention_pool.weight); nn.init.zeros_(self.attention_pool.bias)

    def forward(self, batch):
        """
        batch is the output of tokenize
        """
        mask = batch["attention_mask"] #mask of length L
        output_token_vectors = self.backbone(**batch).last_hidden_state #each token in L becomes a length 384 vector

        #attention pooling to combine all vectors into one
        scores = self.attention_pool(output_token_vectors).squeeze(-1) #get 1 score/token
        scores = scores.masked_fill(mask ==0, -1e4) #score padding to be low weight
        weights = torch.softmax(scores, dim=1) #B, L
        pooled = (weights.unsqueeze(-1) * output_token_vectors).sum(dim=1) #B, 384, a weighted avg

        #final projection and normal
        output = self.norm(self.projection(pooled)) #project down, then center mean 0 sd 1
        return F.normalize(output, dim=-1) #scales vector to length 1 so we can do cosine later

