import argparse
import os
from pathlib import Path

import torch
import pandas as pd
import numpy as np
from torch_geometric.loader import DataLoader as PyGDataLoader

from ssc.utils import parse_args_and_config
from ssc.training import build_model, evaluate_fn
from ssc.data.precomputed_dataset import precomputedDataset

def collect_predictions(model, loader, device):
    """
    Runs inference on loader and returns a DataFrame with
    predictions, ground truths, and errors.
    """
    model.eval()
    rows = []
    with torch.no_grad():
        for data in loader:
            # --- load to device ---
            data = data.to(device)

            # --- make predictions ---
            pred_loc, pred_str = model.forward_from_data(data)

            # --- squeeze to (B, 2) and (B,) ---
            pred_loc_np = pred_loc.squeeze().cpu().numpy().reshape(-1, 2)
            true_loc_np = data.y.squeeze().cpu().numpy().reshape(-1, 2)
            pred_str_np = pred_str.squeeze().cpu().numpy().reshape(-1)
            true_str_np = data.strength.squeeze().cpu().numpy().reshape(-1)

            # --- per-sample Euclidean localization error ---
            loc_error = np.linalg.norm(pred_loc_np - true_loc_np, axis=1)

            # --- collect results ---
            for i in range(len(loc_error)):
                rows.append({
                    "pred_x":      pred_loc_np[i, 0],
                    "pred_y":      pred_loc_np[i, 1],
                    "true_x":      true_loc_np[i, 0],
                    "true_y":      true_loc_np[i, 1],
                    "pred_str":    pred_str_np[i],
                    "true_str":    true_str_np[i],
                    "loc_error":   loc_error[i],
                    "str_error":   abs(pred_str_np[i] - true_str_np[i]),
                    "str_error_dB": 10 * np.abs(np.log10(pred_str_np[i] / true_str_np[i] + 1e-12))
                })

    return pd.DataFrame(rows)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", required=True, help="Path to test .h5 file")
    parser.add_argument("--checkpoint", default=None, help="Model weights (default: <output_dir>/best_model.pt)")
    args, config = parse_args_and_config(parser)

    checkpoint_path = args.checkpoint or os.path.join(config["output_dir"], "best_model.pt")
    predictions_dir = os.path.join(config["output_dir"], "predictions")
    csv_path        = os.path.join(predictions_dir, f"predictions_{Path(args.test).stem}.csv")

    # --- Create output directory ---
    os.makedirs(predictions_dir, exist_ok=True)
    
    # --- Set device ---
    device = config["device"]

    # --- Load model ---
    model = build_model(config)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device)

    # --- Load test set ---
    test_ds     = precomputedDataset(args.test)
    test_loader = PyGDataLoader(
        test_ds,
        batch_size=config["val_batch_size"],
        shuffle=False,
        num_workers=4,
        pin_memory=torch.cuda.is_available(),
    )

    # --- Per-sample predictions ---
    df = collect_predictions(model, test_loader, device)

    df.to_csv(csv_path, index=False)

    print(f"\nPer-sample results saved to: {csv_path}")
    print(f"  Median loc error: {df['loc_error'].median():.4f}")
    print(f"  Mean   loc error: {df['loc_error'].mean():.4f}")