# Step 6 (next): Transformers

Not built yet. This is what comes next and what to read beforehand.

## Concept

**Why transformers.** TF-IDF throws away order and punctuation. A transformer reads the token sequence and learns which patterns matter, including structure (`async` followed by `try`, how errors are handled, where comments go).

**Subword tokenizer.** BERT-style models split code into pieces (`inputFilePath` → `input`, `File`, `Path`). Unlike step 3, punctuation and keywords are kept.

**Pre-training + fine-tuning.** CodeBERT and CodeT5 were already trained on millions of code files. We add a small classification head and train the whole thing a little more on our labels ("fine-tuning").

**The 512-token limit.** These models read at most 512 tokens. In step 1 we found 79% of programs are longer, so they see only the beginning (imports, setup). Longformer reads 2,048 but was not much better in the paper. Questions worth asking: is the fingerprint mostly in the first lines? What if we read the *end* instead?

**CodeT5-JSA.** The paper's best model: CodeT5+ (770M parameters), decoder removed, encoder output → `Dropout → Linear → Tanh → Dropout → Linear`.

## What you need

A GPU. Google Colab (a T4 for free, an A100 with Colab Pro). Plan: CodeBERT first (smaller, ~7 min on A100 for 5 classes), then CodeT5+ 220M, then 770M if you have the budget. We'll write `scripts/train_transformer.py` so the same code runs on Colab.

Read before step 6: the Hugging Face course chapters 1 to 3 (https://huggingface.co/learn/llm-course).
