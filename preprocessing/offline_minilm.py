"""Local all-MiniLM-L6-v2 inference for prepare.py, without hub or GPU access."""

import json

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from tokenizers import Tokenizer


class MiniLM:
    """Six-layer BERT forward pass using local safetensors and Torch SDPA."""
    def __init__(self, model_dir, max_length=256):
        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        if any(config[k] != v for k, v in dict(model_type="bert", hidden_size=384,
               num_hidden_layers=6, num_attention_heads=12, hidden_act="gelu",
               type_vocab_size=2, intermediate_size=1536).items()):
            raise ValueError("Expected all-MiniLM-L6-v2 config")
        self.max_length = max_length
        self.tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tok.no_padding()
        self.tok.enable_truncation(max_length=max_length)
        self.p = load_file(str(model_dir / "model.safetensors"), device="cpu")
        self.eps = float(config["layer_norm_eps"])
        self.layers = []
        for i in range(config["num_hidden_layers"]):
            pre = f"encoder.layer.{i}."
            layer = {k[len(pre):]: v for k, v in self.p.items() if k.startswith(pre)}
            for key in ("weight", "bias"):
                layer[f"qkv.{key}"] = torch.cat([layer[f"attention.self.{x}.{key}"]
                                                  for x in ("query", "key", "value")])
            self.layers.append(layer)

    @torch.inference_mode()
    def encode(self, batch):
        n = len(batch)
        length = max(map(len, batch))
        padded = torch.tensor([row + [0] * (length - len(row)) for row in batch])
        valid = torch.arange(length)[None, :] < torch.tensor(list(map(len, batch)))[:, None]
        p = self.p
        x = F.embedding(padded, p["embeddings.word_embeddings.weight"])
        x = x + p["embeddings.token_type_embeddings.weight"][0]
        x = x + p["embeddings.position_embeddings.weight"][:length]
        x = F.layer_norm(x, (384,), p["embeddings.LayerNorm.weight"],
                         p["embeddings.LayerNorm.bias"], self.eps)
        for layer in self.layers:
            def linear(inp, key):
                return F.linear(inp, layer[key + ".weight"], layer[key + ".bias"])

            def norm(inp, key):
                return F.layer_norm(inp, (384,), layer[key + ".weight"],
                                    layer[key + ".bias"], self.eps)

            qkv = linear(x, "qkv").view(n, length, 3, 12, 32).permute(2, 0, 3, 1, 4)
            attn = F.scaled_dot_product_attention(*qkv.unbind(0),
                                                   attn_mask=valid[:, None, None, :])
            attn = attn.transpose(1, 2).reshape(n, length, 384)
            x = norm(linear(attn, "attention.output.dense") + x, "attention.output.LayerNorm")
            inter = F.gelu(linear(x, "intermediate.dense"))
            x = norm(linear(inter, "output.dense") + x, "output.LayerNorm")
        pooled = (x * valid[:, :, None]).sum(1) / valid.sum(1, keepdim=True)
        return F.normalize(pooled, dim=1).numpy()

    def encode_many(self, texts, batch_tokens=4608):
        out = np.empty((len(texts), 384), np.float32)
        tokens = [t.ids for t in self.tok.encode_batch(texts)]
        order = sorted(range(len(tokens)), key=lambda i: -len(tokens[i]))
        i = 0
        while i < len(tokens):
            take = min(64, max(1, batch_tokens // len(tokens[order[i]])))
            ids = order[i:i + take]
            out[ids] = self.encode([tokens[j] for j in ids])
            i += len(ids)
        return out


def encode_items(texts, model_dir):
    """Include the padding profile and return normalized 384-dimensional vectors."""
    torch.set_num_threads(min(8, torch.get_num_threads()))
    model = MiniLM(model_dir)
    result = np.empty((len(texts), 384), dtype=np.float32)
    for start in range(0, len(texts), 512):
        end = min(start + 512, len(texts))
        result[start:end] = model.encode_many(texts[start:end])
        if start % 2048 == 0 or end == len(texts):
            print(f"MiniLM profiles encoded: {end}/{len(texts)}", flush=True)
    return result
