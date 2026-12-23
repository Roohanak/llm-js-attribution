# Step 5: Robustness to minification, mangling and obfuscation

## Concept

In forensics, code rarely arrives as the LLM wrote it. It gets reformatted, minified by a bundler, or deliberately disguised. A fingerprint is only useful if it survives that.

- **Minified** (`rjsmin`): comments and whitespace removed. Names stay.
- **Mangled** (`terser`): minified *and* local variable/function names shortened to `a`, `b`, `c`. Imported names (`express`, `fs.readFile`) and string contents survive, because renaming them would break the program.
- **Obfuscated** (`javascript-obfuscator`): strings encoded, control flow scrambled. Code becomes ~2.5× longer.
- **Deobfuscated**: the obfuscated code run back through a deobfuscator. Structure partly restored, names lost.

The paper's claim: accuracy stays high on mangled and deobfuscated code, so classifiers must rely on *structure*, not just names.

## Do it

```bash
python scripts/run_baselines.py --all            # 3 class sets x 3 variants x 2 splits, ~25 min on 4 CPU cores
python scripts/make_results_table.py             # writes results/baselines_table.md
```

Read `results/baselines_table.md`. What we found (XGBoost, accuracy %):

| | 5-class GPT | 10-class | 20-class |
|---|---|---|---|
| original, random split | 88.4 | 84.2 | 69.0 |
| mangled, random split | 86.3 | 82.3 | 68.8 |
| deobfuscated, random split | 87.2 | 82.1 | 68.1 |
| original, split by task | 82.4 | 75.3 | 51.3 |
| mangled, split by task | 77.3 | 72.9 | 50.4 |

1. **Mangling costs only ~2 points**, as the paper says. Why, if TF-IDF only sees tokens? Because most of the 400 top tokens are *not* local variable names: keywords (`async`, `await`, `const`), library APIs (`express`, `readFile`, `createServer`), property names (`status`, `json`) and string words all survive mangling. We checked: the 400-token vocabularies learned from original and mangled code share 315 tokens. Terser even adds new ones, like `1e3` (its short way of writing `1000`).
2. **Splitting by task hurts far more than mangling does.** New tasks are a bigger shift than renamed variables. For forensic reliability (your aim 3), the *task shift* is the main threat, not formatting.
3. **20-class split by task drops to ~51%**, a bigger drop than the paper's section 4.3 suggests ("5–10%" for XGBoost). Caveat: the 12,500-sample setting keeps only 62 of 250 tasks for 20 classes, so the classifier trains on ~50 tasks. Training on all 250 tasks is a good experiment to try (change `SAMPLE_SIZE`).

## Check yourself

1. List three tokens that survive mangling and three that don't.
2. Why might obfuscated code be *hard for transformers* specifically? (Hint: length vs the 512-token window.)
3. For HTML/CSS: what is the equivalent of minification? (Removing whitespace, shortening class names with tools like CSS Modules, inlining styles.) Which of your planned features would survive?

## Try next (your own extension)

- Train on original, test on mangled (a *cross-variant* test). The paper trains and tests on the same variant; real attackers don't tell you which variant you'll get.
- Run with `SAMPLE_SIZE = 50_000` for 20 classes and see how much the split-by-task gap closes.
