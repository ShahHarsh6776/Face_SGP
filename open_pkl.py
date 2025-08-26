import pickle

with open("dataset/embeddings.pkl", "rb") as f:
    data = pickle.load(f)

print(type(data))
print(data.keys() if isinstance(data, dict) else "Not a dictionary")
