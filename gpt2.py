"""Load the pretrained GPT-2 small weights into the NumPy model format."""

import json

import numpy as np
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError
from safetensors.numpy import load_file


def _download_if_missing(repo_id, filename):
    try:
        return hf_hub_download(repo_id, filename, local_files_only=True)
    except LocalEntryNotFoundError:
        return hf_hub_download(repo_id, filename)


def load():
    repo_id = "openai-community/gpt2"
    config_path = _download_if_missing(repo_id, "config.json")
    weights_path = _download_if_missing(repo_id, "model.safetensors")
    with open(config_path, encoding="utf-8") as config_file:
        hf_config = json.load(config_file)
    weights = load_file(weights_path)

    config = {
        "vocal_size": hf_config["vocab_size"],
        "ctx_len": hf_config["n_positions"],
        "d_model": hf_config["n_embd"],
        "n_heads": hf_config["n_head"],
        "n_layers": hf_config["n_layer"],
        "d_ff": hf_config.get("n_inner") or 4 * hf_config["n_embd"],
    }
    blocks = []
    for i in range(config["n_layers"]):
        prefix = f"h.{i}."
        w_q, w_k, w_v = np.split(weights[prefix + "attn.c_attn.weight"], 3, axis=1)
        b_q, b_k, b_v = np.split(weights[prefix + "attn.c_attn.bias"], 3)
        blocks.append({
            "ln_1_gamma": weights[prefix + "ln_1.weight"],
            "ln_1_beta": weights[prefix + "ln_1.bias"],
            "W_Q": w_q, "b_Q": b_q, "W_K": w_k, "b_K": b_k,
            "W_V": w_v, "b_V": b_v,
            "W_O": weights[prefix + "attn.c_proj.weight"],
            "b_O": weights[prefix + "attn.c_proj.bias"],
            "ln_2_gamma": weights[prefix + "ln_2.weight"],
            "ln_2_beta": weights[prefix + "ln_2.bias"],
            "W_in": weights[prefix + "mlp.c_fc.weight"],
            "b_in": weights[prefix + "mlp.c_fc.bias"],
            "W_out": weights[prefix + "mlp.c_proj.weight"],
            "b_out": weights[prefix + "mlp.c_proj.bias"],
        })

    return {
        "config": config,
        "token_embeddings": weights["wte.weight"],
        "positional_embeddings": weights["wpe.weight"],
        "blocks": blocks,
        "ln_f_gamma": weights["ln_f.weight"],
        "ln_f_beta": weights["ln_f.bias"],
    }
