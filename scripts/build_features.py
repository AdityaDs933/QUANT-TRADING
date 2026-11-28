"""
Batch Feature Engineering & Target Generation CLI
Authored by: Tanveer (15% Component)

Computes all alpha factors and targets for processed equities and synthetic assets,
validates zero Inf/NaN integrity after warmup drop, and saves to data/processed/.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from src.utils.config_parser import ConfigParser
from src.features.alpha_factors import AlphaFactorEngine
from src.features.targets import TargetEngineer


def main() -> None:
    print("=" * 70)
    print(" DAY 5: QUANTITATIVE FEATURE ENGINEERING & TARGET LABELING")
    print("=" * 70)

    cfg = ConfigParser("config/config.yaml")
    equities = cfg.get("assets", "equities", default=["AAPL", "MSFT", "NVDA"])
    benchmarks = cfg.get("assets", "benchmarks", default=["SPY", "QQQ"])
    processed_dir = Path(cfg.get("data", "processed_dir", default="data/processed"))

    # Load SPY as cross-asset benchmark
    spy_path = processed_dir / "SPY_processed.parquet"
    spy_df = pd.read_parquet(spy_path) if spy_path.exists() else None

    engine = AlphaFactorEngine(frac_diff_d=0.35)
    target_symbols = equities + ["QQQ", "SYN_GBM", "SYN_MERTON"]

    print(f"\nBuilding Alpha Factors & Triple-Barrier Targets (horizon=5d)...\n")

    for sym in target_symbols:
        in_path = processed_dir / f"{sym}_processed.parquet"
        if not in_path.exists():
            print(f"  [SKIP] {sym}: {in_path.name} not found.")
            continue

        df_price = pd.read_parquet(in_path)
        # Only pass SPY benchmark for real assets
        bench = spy_df if not sym.startswith("SYN_") else None

        features = engine.build_features(df_price, benchmark_df=bench)
        targets = TargetEngineer.build_targets(df_price["Adj Close"], horizon=5)

        combined = pd.concat([features, targets], axis=1)
        # Replace any +/- inf with NaN before dropping warmup/tail rows
        combined = combined.replace([np.inf, -np.inf], np.nan)
        clean_combined = combined.dropna()

        out_path = processed_dir / f"{sym}_features.parquet"
        clean_combined.to_parquet(out_path)

        # Print summary statistics
        tb_counts = clean_combined["target_tb_5d"].value_counts().to_dict()
        dir_pos_pct = clean_combined["target_dir_5d"].mean() * 100.0
        print(
            f"  [OK] {sym:<11} | Features: {features.shape[1]:<2} | "
            f"Valid Rows: {len(clean_combined):<4} | "
            f"Up(5d): {dir_pos_pct:5.1f}% | "
            f"Triple-Barrier (-1/0/+1): "
            f"{int(tb_counts.get(-1.0, 0))}/{int(tb_counts.get(0.0, 0))}/{int(tb_counts.get(1.0, 0))}"
        )

    print("\n" + "=" * 70)
    print(" FEATURE MATRICES SAVED TO data/processed/*_features.parquet")
    print("=" * 70)


if __name__ == "__main__":
    main()
