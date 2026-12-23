# Step 1: The dataset

## Concept

**Supervised classification.** We have examples with known answers (code → which model wrote it). A classifier learns a mapping from input to label, and we check it on examples it has not seen.

**What one sample is.** One JavaScript program, written by one LLM, answering one task prompt such as *"Build an API that supports uploading and streaming MP4 videos"*. The label is `model_name`.

**How the dataset was built.** 250 tasks × 20 models × ~10 generations each = 50,000 programs. Every program passed `node --check` (it parses). Duplicates were removed, which is why some (model, task) pairs have 9 or 11 programs instead of exactly 10.

**Variants.** Each program also exists in four transformed versions: minified, mangled (names shortened), obfuscated, deobfuscated. These let us ask: *does the fingerprint survive formatting changes?* This is directly your research aim 3.

**Look before you train.** Always check class balance, lengths and obvious differences first. If one model writes much longer code, a classifier can "cheat" using length alone, and you want to know that.

## Do it

```bash
python scripts/prepare_data.py   # JSON -> data/processed/llm_nodejs_medium.parquet (one row per program)
python scripts/explore_data.py   # writes results/data_overview.csv and results/top_tokens_by_model.csv
```

Read `src/jsattr/data.py::build_parquet` to see how the nested JSON becomes a flat table.

What we found:

- Perfectly balanced: 2,500 programs per model.
- Length varies a lot. Median lines: grok-3-mini 50, gpt-4o 65, gpt-5-nano 160, gpt-5-mini 275. So length alone already separates some models.
- **79% of programs are longer than 512 tokens.** The transformer models in the paper only read the first 512, so they never see most of the code. Remember this for step 6.
- Typical tokens per model (`top_tokens_by_model.csv`, "lift" = how much more often this model uses the token than average):
  - gpt-oss-120b: `param`, `returns`, `Resolve` → it writes JSDoc comments (`@param`, `@returns`).
  - gpt-5-nano: `printUsage`, `parseArgs`, `ent`, `ch` → builds CLI helpers, uses short names.
  - gpt-4o-mini: `bodyParser`, `useNewUrlParser`, `execPromise` → older Express/Mongoose idioms.
  - gpt-5-mini: `timeoutMs`, `attempt`, `fallback` → defensive retry/timeout code.

These are *interpretable fingerprints*, the kind your research aim 2 is about.

## Check yourself

1. Open `results/data_overview.csv`. Which two GPT models do you expect to be confused most? (Hint: compare their lengths.)
2. Why might "number of lines" be a fragile feature for forensics? (Think: what does minification do to line count?)
3. Pick one model, open 3 of its programs (`pd.read_parquet(...).query("model_name=='gpt-oss-120b'").js_original.iloc[0]`) and write down 3 habits you notice.
