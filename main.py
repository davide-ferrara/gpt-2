import numpy as np
import tiktoken
import gpt2 as gpt

TOY = {
    "vocal_size" : 50257,
    "ctx_len" : 64,
    "d_model" : 48,
    "n_heads" : 4,
    "n_layers" : 2,
    "d_ff" : 192
}

def init_model(config, rng):
    mu, std = 0.0, 0.2
    d = config["d_model"]

    def rand_matrix(rows, cols):
        return rng.normal(mu, std, [rows, cols])

    token_embeddings = rand_matrix(config["vocal_size"], d)
    positional_embeddings = rand_matrix(config["ctx_len"], d)
    blocks = []
    for _ in range(0, config["n_layers"]):
        block = {
            "ln_1_gamma": np.ones(d), "ln_1_beta": np.zeros(d),
            "W_Q": rand_matrix(d, d), "b_Q": np.zeros(d),
            "W_K": rand_matrix(d, d), "b_K": np.zeros(d),
            "W_V": rand_matrix(d, d), "b_V": np.zeros(d),
            "W_O": rand_matrix(d, d), "b_O": np.zeros(d),
            "ln_2_gamma": np.ones(d), "ln_2_beta": np.zeros(d),
            "W_in": rand_matrix(d, config["d_ff"]), "b_in": np.zeros(config["d_ff"]),
            "W_out": rand_matrix(config["d_ff"], d), "b_out": np.zeros(d)
        }
        blocks.append(block)

    return {
        "config" : config,
        "token_embeddings" : token_embeddings,
        "positional_embeddings" : positional_embeddings,
        "blocks" : blocks,
        "ln_f_gamma" : np.ones(d),
        "ln_f_beta" : np.zeros(d)
    }

def softmax(scores: np.ndarray) -> np.ndarray:
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    exp_scores = np.exp(scores)
    return exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)

def gelu(Z: np.ndarray) -> np.ndarray:
    # activation function used in the feed-forward modules
    return 0.5 * Z * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (Z + 0.044715 * Z**3)))

def split_heads(X, n_heads):
    n, d_model = X.shape
    return X.reshape(n, n_heads, d_model // n_heads).transpose(1, 0, 2)

def merge_heads(X):
    n_heads, n, d_head = X.shape
    return X.transpose(1, 0, 2).reshape(n, n_heads * d_head)

def feed_forward(X, p):
    return gelu(X @ p["W_in"] + p["b_in"]) @ p["W_out"] + p["b_out"]

def multi_head_attention(X, p, n_heads):
    n, d_model = X.shape
    d_head = d_model // n_heads

    Q = split_heads(X @ p["W_Q"] + p["b_Q"], n_heads)
    K = split_heads(X @ p["W_K"] + p["b_K"], n_heads)
    V = split_heads(X @ p["W_V"] + p["b_V"], n_heads)

    mask = np.triu(np.full((n, n), -np.inf), k=1)
    scores = Q @ K.transpose(0, 2, 1) / np.sqrt(d_head)
    weights = softmax(scores + mask)

    return merge_heads(weights @ V) @ p["W_O"] + p["b_O"]


def layer_norm(X, gamma, beta, eps=1e-5):
    # Media di ogni riga della matrice X
    # Mantiene la stessa dimensione di righe
    mean = np.mean(X, axis=-1, keepdims=True)
    variance = np.var(X, axis=-1, keepdims=True)
    return gamma * (X - mean) / np.sqrt(variance + eps) + beta

def transformer_block(X, p, n_heads):
    h = layer_norm(X, p["ln_1_gamma"], p["ln_1_beta"])
    X = X + multi_head_attention(h, p, n_heads)
    h = layer_norm(X, p["ln_2_gamma"], p["ln_2_beta"])
    X = X + feed_forward(h, p)
    return X

# ------------------------------------------------------------------------------

def choose_next(logits, rng, temperature, top_k):
    if temperature == 0:
        return int(np.argmax(logits))

    logits = logits / temperature
    kth_largest = np.sort(logits)[-top_k]
    logits = np.where(logits < kth_largest, -np.inf, logits)
    probabilities = softmax(logits)
    return int(rng.choice(len(logits), p=probabilities))

def generate(model, tokenizer, prompt, n_tokens, rng, T=1.0, top_k=40):
    # Autoregressive loop
    token_ids = tokenizer.encode(prompt)
    ctx_len = model["config"]["ctx_len"]

    for _ in range(n_tokens):
        # Non vede più di ctx len
        ctx = token_ids[-ctx_len:]
        logits = gpt2_forward(model, ctx)[-1]
        next_token_id = choose_next(logits, rng, T, top_k)
        if next_token_id == 50256: # <|endoftext|>
            break
        token_ids.append(next_token_id)

    return tokenizer.decode(token_ids)

# ------------------------------------------------------------------------------

def gpt2_forward(model, token_ids):
    n = len(token_ids)
    n_heads = model["config"]["n_heads"]

    # Embedding - Dal token ID al vettore di embedding
    X = model["token_embeddings"][token_ids]
    # Aggiunge informazioni sulla posizione
    X += model["positional_embeddings"][:n]

    # Transformers
    for p in model["blocks"]:
        X = transformer_block(X, p, n_heads)

    X = layer_norm(X, model["ln_f_gamma"], model["ln_f_beta"])

    return X @ model["token_embeddings"].T


def main():
    rng = np.random.default_rng()
    model = gpt.load()

    tokenizer = tiktoken.get_encoding("gpt2")
    prompt = "Translate to Italian: I love cats"
    out = generate(model, tokenizer, prompt, 100, rng)
    print(out)


if __name__ == "__main__":
    main()
