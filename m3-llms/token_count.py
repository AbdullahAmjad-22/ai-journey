import tiktoken

enc = tiktoken.get_encoding("o200k_base")

english_text = "Artificial intelligence models predict one token at a time using self-attention."
urdu_text = "مصنوعی ذہانت کے ماڈلز سیلف اٹینشن کا استعمال کرتے ہوئے ایک وقت میں ایک ٹوکن کی پیش گوئی کرتے ہیں۔"

en_tokens = enc.encode(english_text)
ur_tokens = enc.encode(urdu_text)

print("=== ENGLISH ===")
print(f"Characters : {len(english_text)}")
print(f"Token count: {len(en_tokens)}")
print(f"Token IDs  : {en_tokens}\n")

print("=== URDU ===")
print(f"Characters : {len(urdu_text)}")
print(f"Token count: {len(ur_tokens)}")
print(f"Token IDs  : {ur_tokens}\n")

ratio = len(ur_tokens) / len(en_tokens)
print(f"Urdu uses {ratio:.2f}x as many tokens as English for the exact same sentence.")