"""Download ESM-2 via the mirror and compute zero-shot masked-margin scores."""
import os
import sys

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForMaskedLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from evoworld.amino import AA_ORDER  # noqa: E402

MODEL = sys.argv[1] if len(sys.argv) > 1 else "facebook/esm2_t12_35M_UR50D"
tag = MODEL.split("esm2_")[1].split("_")[0]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForMaskedLM.from_pretrained(MODEL).to(device).eval()

reference = open(os.path.join(ROOT, "data", "processed_ref",
                              "reference_seq.txt")).read().strip()
aa_ids = [tokenizer.convert_tokens_to_ids(c) for c in AA_ORDER]
mask_id = tokenizer.mask_token_id

# Build a batch where each sequence masks one residue.
enc = tokenizer(reference, return_tensors="pt")
input_ids = enc["input_ids"]
attention_mask = enc["attention_mask"]
batch_ids = input_ids.repeat(len(reference), 1)
batch_mask = attention_mask.repeat(len(reference), 1)
for i in range(len(reference)):
    batch_ids[i, i + 1] = mask_id  # +1 for BOS
batch_ids = batch_ids.to(device)
batch_mask = batch_mask.to(device)

scores = np.zeros((len(reference), len(AA_ORDER)), dtype=np.float32)
with torch.no_grad():
    for start in range(0, len(reference), 32):
        end = min(start + 32, len(reference))
        logits = model(input_ids=batch_ids[start:end],
                       attention_mask=batch_mask[start:end]).logits
        logp = torch.log_softmax(logits, dim=-1)
        for k, i in enumerate(range(start, end)):
            wt_char = reference[i]
            wt_idx = AA_ORDER.index(wt_char)
            wt_logp = logp[k, i + 1, aa_ids[wt_idx]]
            for a in range(len(AA_ORDER)):
                scores[i, a] = (
                    logp[k, i + 1, aa_ids[a]] - wt_logp).item()

out = os.path.join(ROOT, "data", "processed", f"esm2_{tag}_zeroshot.npz")
np.savez(out, scores=scores, aa_order=AA_ORDER)
print("saved", out, scores.shape)
print("score range:", round(scores.min(), 2), round(scores.max(), 2))
