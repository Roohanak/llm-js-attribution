"""Step 1: turn the raw JSON into data/processed/llm_nodejs_medium.parquet."""
from jsattr.data import PARQUET, build_parquet

if __name__ == "__main__":
    df = build_parquet()
    print(f"Saved {len(df):,} programs from {df.model_name.nunique()} models, "
          f"{df.task_id.nunique()} tasks -> {PARQUET}")
