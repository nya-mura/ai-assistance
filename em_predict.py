import torch
import torch.nn as nn
import json
import pandas as pd
import os

checkpoint = torch.load("assistance.pth", map_location="cpu", weights_only=True)

vocab = checkpoint["vocab"]


def tokenize(sentence):
    return sentence.lower().split()


def sentence_to_indices(sentence, vocab):
    indices = []
    word = sentence.lower().split()
    for w in word:
        if w in vocab:
            indices.append(vocab[w])
    return indices


class Embedding(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.layer1 = nn.Linear(embed_dim, hidden_size)
        self.relu = nn.ReLU()
        self.layer2 = nn.Linear(hidden_size, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, indices):
        embedded = self.embedding(indices)
        x = embedded.mean(dim=0)

        out = self.layer1(x)
        out = self.relu(out)
        out = self.layer2(out)
        out = self.sigmoid(out)

        return out


model = Embedding(
    vocab_size=len(vocab),
    embed_dim=checkpoint["embed_dim"],
    hidden_size=checkpoint["hidden_size"],
)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()


def predict(sentence):
    indices = sentence_to_indices(sentence, vocab)
    if not indices:
        return 0.5
    idx_tensor = torch.tensor(indices, dtype=torch.long)
    with torch.no_grad():
        prob = model(idx_tensor).item()
    return prob


if __name__ == "__main__":
    while True:
        try:
            user_input = input("Type")
            if not user_input:
                break
            out = predict(user_input)
            if out >= 0.5:
                print("not imortant")
            else:
                print("importtant")

        except KeyboardInterrupt:
            print("Bye")
            break
