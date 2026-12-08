import numpy as np
import torch
import torch.nn.functional as F

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / temperature
    shifted = scaled - np.max(scaled)  # prevents overflow
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals)

def cross_entropy(logits: np.ndarray, target_index: int) -> float:
    probs = softmax(logits, temperature=1.0)
    return float(-np.log(probs[target_index] + 1e-12))

# --- Verification against PyTorch ---
a = np.array([1.0, 2.0, 3.0])
b = np.array([2.0, 3.0, 4.0])
logits = np.array([2.0, 1.0, 0.0])
target = 0

np_cos = cosine_similarity(a, b)
pt_cos = F.cosine_similarity(torch.tensor(a), torch.tensor(b), dim=0).item()

np_soft = softmax(logits, temperature=1.0)
pt_soft = F.softmax(torch.tensor(logits), dim=0).numpy()

np_ce = cross_entropy(logits, target)
pt_ce = F.cross_entropy(torch.tensor(logits).unsqueeze(0), torch.tensor([target])).item()

print("Cosine match:", np.isclose(np_cos, pt_cos))
print("Softmax match:", np.allclose(np_soft, pt_soft))
print("Cross-entropy match:", np.isclose(np_ce, pt_ce))

for t in [0.5, 1.0, 2.0]:
    print(f"T={t}:", np.round(softmax(np.array([2.0, 1.0, 0.0]), t), 3))