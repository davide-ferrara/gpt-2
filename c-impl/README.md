# Implementazione in C

In questo file verrà descritto il processo di implementazoone del motore
d'inferenza di GPT-2.
Il motore non utilizzerà dipendenze esterne.

## Stato corrente

- Lettura della stringa di prompt byte by byte.
- Mappatura di ogni byte nel corrispondente code point Unicode di GPT-2.
- Codifica dei code point in UTF-8 in un buffer condiviso, senza `malloc`.

## Vocabolario incorporato

I 50.257 token di GPT-2 sono incorporati in `vocab_data.h`, ricavati da
[vocab.json di openai-community/gpt2](https://huggingface.co/openai-community/gpt2/raw/main/vocab.json).
Il programma non legge `vocab.json` e non richiede Python per compilare o eseguire.

Le funzioni sono in `main.c`, nella sezione `Vocabulary`:

```c
int id = vocab_id("Ġhello");              // 23748; -1 se assente
const char *token = vocab_token(50256);   // "<|endoftext|>"; NULL se ID invalido
```

La ricerca token → ID usa una ricerca binaria su un indice statico ordinato;
la ricerca ID → token è un accesso diretto. Non servono allocazioni o
inizializzazione e le stringhe restituite non vanno liberate.
Le tabelle sono incluse da `main.c`, per conservarne una sola copia.

Le chiavi mantengono la rappresentazione UTF-8 del vocabolario GPT-2:
per esempio `Ġ` rappresenta lo spazio nella codifica del tokenizer. Le funzioni
eseguono solo la ricerca nel vocabolario, senza applicare BPE o convertire il testo.

## Regole di merge incorporate

Le 50.000 coppie di `merges.txt` sono incorporate in `merges_data.h` e
cercate tramite ricerca binaria nella sezione `BPE Merge Rules` di `main.c`:

```c
Token left = { .data = (byte *)"Ġ", .len = 2 };
Token right = { .data = (byte *)"t", .len = 1 };
int rank = lookup_merge(&left, &right); // 0; -1 se la coppia non esiste
```

Le coppie sono ordinate per token sinistro, poi per token destro, confrontando
i byte UTF-8 e le lunghezze. I token passati alla ricerca non richiedono un
terminatore nullo. Ogni coppia conserva il rank dato dalla sua posizione originale
in `merges.txt`, esclusa la riga di versione: un rank minore indica una priorità
maggiore. L'ordinamento per la ricerca non modifica quindi le priorità BPE.
Non servono hash table, allocazioni o lettura di `merges.txt` durante l'esecuzione.

## ASCII vs UTF-8 (Unicode)

Per rappresentare un carattere ASCII è sufficiente 1 byte, un carattere
UTF-8 invece ha una dimensione variabile tra [1, 4] byte.
Il seguente codice stampa la stringa `Caffè` carattere per carattere.

```c
  char text[] = "Caffè";
  printf("Text: %s\nLen: %zu\n", text, strlen(text));
  for (int i = 0; i < 5; ++i) {
    printf("%c: size=%zu\n", text[i], sizeof(text[i]));
  }
```

Il carattere `è`, è un carattere rappresentato da 2 byte, stampare
utilizzando `%c` produce spazzatura.

```bash
  Text: Caffè
  Len: 6
  C: size=1
  a: size=1
  f: size=1
  f: size=1
  �: size=1
```

Stampiamo allora il valore esadecimale di ogni carattere:

```c
  for (size_t i = 0; i < strlen(text); i++) {
      printf("%02X ", (unsigned char)text[i]);
  }
```

La rappresentazione esadecimale della stringa equivale a:

```bash
43 61 66 66 C3 A8
```

La sequenza `C3 A8` corrisponde a carattere `è`.
`C3` non corrisponde a nessun carattere ASCII valido.
