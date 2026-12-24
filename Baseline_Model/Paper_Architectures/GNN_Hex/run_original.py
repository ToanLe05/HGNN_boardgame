"""Run GNN_Hex with its authors' game environment."""

if __name__ == "__main__":
    from pathlib import Path
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from Baseline_Model.Paper_Architectures.reproduction_cli import main

    raise SystemExit(main("GNN_Hex", "original"))
