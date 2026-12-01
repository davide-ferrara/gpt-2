# GPT-2 Inference Engine

Implementazione didattica e work-in-progress di un motore di inferenza per **GPT-2 small**. Il progetto esplora, a basso livello, come un modello Transformer decoder-only trasforma testo in token e genera il token successivo.

> Stato: **WIP**. Il progetto è incompleto e viene aggiornato in modo incrementale.

## Architettura di GPT-2 (sintesi)

GPT-2 è un Transformer **decoder-only** basato su self-attention causale. Il flusso, ad alto livello, è:

1. **Tokenizzazione**: il testo viene convertito in ID token (BPE).
2. **Embedding**: ogni token ID viene mappato in un vettore; si somma l’embedding posizionale.
3. **Blocchi Transformer**: per ogni layer si applicano LayerNorm, masked multi-head self-attention, residual connection, LayerNorm e feed-forward MLP con attivazione GELU.
4. **Output head**: la rappresentazione finale passa in LayerNorm finale e viene proiettata sul vocabolario (`logits`) tramite la matrice di embedding (weight tying).
5. **Generazione autoregressiva**: dai logits dell’ultimo token si sceglie il prossimo token (greedy, temperature, top-k), lo si aggiunge al contesto e si ripete.

## Cosa contiene questo repository

### Python (`gpt2.py`, `main.py`)

Implementazione NumPy del forward pass e della generazione per GPT-2 small:

- caricamento pesi pretrained `openai-community/gpt2` da Hugging Face (`safetensors`);
- embedding token + posizionale;
- LayerNorm, causal multi-head self-attention, GELU, feed-forward, residual connections;
- loop autoregressivo con `temperature` e `top-k`;
- tokenizzazione tramite `tiktoken` (`gpt2`).

Esecuzione:

```bash
uv run python main.py
```

### C (`c-impl/`)

Implementazione C senza dipendenze esterne, focalizzata sulla parte di tokenizzazione/inferenza a basso livello:

- pre-tokenizer UTF-8 compatibile con GPT-2;
- byte-to-unicode encoding;
- vocabolario GPT-2 embedded (`vocab_data.h`);
- regole BPE merge embedded (`merges_data.h`);
- ricerca merge/token nel vocabolario;
- forward pass/inferenza completa: **in corso**.

Build/esecuzione:

```bash
cd c-impl
make
./gpt2
```

## Obiettivo

Il repository ha scopo di studio: capire in modo concreto i componenti interni di un LLM decoder-only, dal testo grezzo fino alla generazione dei token.