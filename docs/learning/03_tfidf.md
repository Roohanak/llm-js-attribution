# Step 3: Turning code into numbers (TF-IDF)

## Concept

Classifiers need numbers, not text. We turn each program into a fixed-length vector.

**Tokenising.** Split code into "words". The paper's pattern `\b\w+\b` keeps runs of letters, digits and `_`: `const`, `req`, `res`, `inputFilePath`, `404`. Punctuation like `;`, `=>`, `{` is thrown away (an interesting limitation: semicolon style is invisible!). scikit-learn also lowercases by default, so `inputFilePath`, `InputFilePath` and `INPUTFILEPATH` look the same: casing habits are lost (snake_case still differs, because `_` is kept).

**Bag of words.** Count each token per program, ignoring order. Program → `{const: 31, async: 4, req: 12, ...}`.

**Vocabulary cap.** Keep only the 400 most frequent tokens across the training set (`max_features=400`). Each program becomes a vector of 400 numbers.

**TF-IDF.** Raw counts overweight tokens every program uses (`const`, `return`). TF-IDF fixes this:

- TF (term frequency): how often the token appears in *this* program.
- IDF (inverse document frequency): `log(N / number of programs containing the token)`. Rare across programs → big; everywhere → small.
- Weight = TF × IDF, then each vector is scaled to length 1 so long programs don't dominate.

**Fit on train only.** The vocabulary and IDF values are learned from training data (`fit_transform`) and only *applied* to test data (`transform`). Fitting on everything would be another (small) leak.

**Sparse vs dense.** Most of the 400 entries are 0 for any program, so scikit-learn stores a *sparse* matrix. The authors convert it to dense (`.toarray()`). This matters for XGBoost: in a sparse matrix XGBoost treats 0 as "missing", in a dense one as a real 0. We copy the authors to match their numbers.

## Do it

In a Python shell:

```python
from jsattr.data import load
from jsattr.baselines import make_vectorizer
df = load(["gpt-4o", "gpt-oss-120b"]).sample(200, random_state=0)
vec = make_vectorizer()
X = vec.fit_transform(df.js_original)
print(X.shape)                       # (200, 400)
print(vec.get_feature_names_out()[:50])
row = X[0].toarray().ravel()
top = row.argsort()[::-1][:10]
print([(vec.get_feature_names_out()[i], round(row[i], 3)) for i in top])
```

## Check yourself

1. Which of these would TF-IDF with this token pattern capture: 2-space vs 4-space indent, `let` vs `const`, `=>` vs `function`, JSDoc comments?
2. Why does mangling (renaming variables to `a`, `b`) hurt TF-IDF features?
3. Your research has HTML/CSS/JS. What tokens would you want for CSS? (`flex`, `grid`, `rem`, `px`, class-naming styles like `btn-primary` vs `button--primary`...)
