# M3: How LLMs Work — Tiny GPT (Phase 1 Project)

A character-level decoder-only Transformer trained from scratch in PyTorch on Google Colab, alongside a tokenizer comparison between English and Urdu.

# 1. Tokenizer Comparison (English vs. Urdu)

Using OpenAI's `o200k_base` tokenizer (`tiktoken`):
- **English characters / tokens:** `80` chars / `14` tokens
- **Urdu characters / tokens:** `97` chars / `33` tokens
- **Token ratio:** Urdu uses **`2.36x`** as many tokens as English for the exact same sentence because the tokenizer vocabulary is heavily weighted toward English.

# 2. Tiny GPT Architecture & Training Results

- **Model:** 4-layer decoder-only Transformer (`n_embd=128`, `n_head=4`, `block_size=128`, `dropout=0.1`)
- **Parameters:** `0.82M`
- **Dataset:** Tiny Shakespeare (character-level tokenization, 65 unique characters, 90/10 train-val split)
- **Training iterations:** 2500 (`learning_rate = 3e-4`, `AdamW`)
- **Final Train Loss (Step 2500):** `1.6096`
- **Final Validation Loss (Step 2500):** `1.7709`

# 3. Temperature Sampling Comparison (`T = 0.5`, `1.0`, `1.5`)

# Temperature = 0.5 (Conservative & Repetitive)
KING:
There is less consel of her the have much are sold
In hard hear a to my and be his not of somes
The the fire to be the come and of this thou now it them to the beath.

MENENIUS:
What so come to see her the that this desed be of thee
with the crown seem his a frew for streed,
The come in the fair his

# Temperature = 1.0 (Balanced)
KING:
No, his fait sue ever to it oping his coll the kind,
The news wearn in with his more deviline
Has righted--whoost to must.

SICLA:
There me a was be strings of whose mide as lage thee arm batter.

LUFIO:
That you king trachers.

POLIXENE:
And is a proce babgoesleh to throu twell bring,
That a Gateri

# Temperature = 1.5 (Random and Noisy)
KING:
Till not's dight'lts have meher hast mighter:
Hegn.

BENVOLIO:
Mairtina;'s largecteles:igh jres iny inclost
quph's like Milistanged hith; were, I'r!--Dold!
Whenceve can I I emmow lies till him my angragefift, kir, We his he
MotTlingman! O his: that Geazn!
Ilp onitleh can andrmiegeseler'd memidestert

# 4.How Self-Attention Works
A word's meaning depends on the words around it—for example, in "The hot coffee burned", "coffee" needs context from "hot". Self-attention lets every token look back at earlier tokens, score how relevant they are, and blend their meanings together in one matrix calculation:
                                
$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right) V
$$

Step-by-Step:

1. Project into $Q$, $K$, and $V$: Every token embedding is multiplied by three learned weight matrices:Query ($Q$): "What information am I looking for?"Key ($K$): "What label/information do I offer?"Value ($V$): "What actual content do I pass forward if matched?"

2. Score matches ($Q K^T$): Dot products measure how well each token's Query aligns with every previous token's Key.

3. Scale ($\div \sqrt{d_k}$): Dividing by $\sqrt{d_k}$ keeps scores from getting too large, preventing softmax from saturating into extreme 1.0 / 0.0 spikes that stall learning.

4. Causal Mask: Future token positions are set to $-\infty$ before softmax so a token can only attend to itself and earlier tokens (no peeking ahead).

5. Softmax & Weighted Sum ($\times V$): softmax converts the masked scores into percentages summing to 100%, which are used to blend the $V$ vectors into the updated context-aware output ($Z$).

# Diagram: Causal Self-Attention

```text
Input Tokens:      [ "The" ]       [ "hot" ]       [ "coffee" ]
                      |               |                |
                +-----+-----+   +-----+-----+    +-----+-----+
                |  Q  K  V  |   |  Q  K  V  |    |  Q  K  V  |
                +-----------+   +-----------+    +-----------+
                                                       |
  "coffee" compares its Query (Q) with past Keys (K):  |
       Q("coffee") · K("The")    -> 0.10 (10%)  <------+
       Q("coffee") · K("hot")    -> 0.65 (65%)  <------+
       Q("coffee") · K("coffee") -> 0.25 (25%)  <------+
       (Future tokens masked out with -inf -> 0%)
                      |
                      v
  Output Z("coffee") = 0.10 * V("The") + 0.65 * V("hot") + 0.25 * V("coffee")
```


Multi-Head Attention runs 4 of these attention lookups in parallel so different heads can focus on different patterns (e.g., speaker names, grammar, punctuation, nearby adjectives) at the same time.
