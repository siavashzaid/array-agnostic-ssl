import argparse
import os
from pathlib import Path

import torch
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader

from ssc.models.baseline import EigmodeTransformer
from ssc.data.baseline_dataset import baselineDataset
from ssc.utils import parse_args_and_config

def collect_predictions(model, loader, device):
    """
    Runs inference on loader and returns a DataFrame with
    predictions, ground truths, and per-sample errors.
    """
    model.eval()
    rows = []
    with torch.no_grad():
        for eigmode, loc, strength in loader:
            # --- load to device ---
            eigmode  = eigmode.to(device)
            loc      = loc.to(device)
            strength = strength.to(device)

            # --- make predictions ---
            pred_str, pred_loc = model(eigmode)

            # --- squeeze to (B, 2) and (B,) ---
            pred_loc_np = pred_loc.cpu().numpy().reshape(-1, 2)  # (B, 2)
            true_loc_np = loc.cpu().numpy().reshape(-1, 2)        # (B, 2)
            pred_str_np = pred_str.cpu().numpy().reshape(-1)      # (B,)
            true_str_np = strength.cpu().numpy().reshape(-1)      # (B,)

            # --- per-sample Euclidean localization error ---
            loc_error = np.linalg.norm(pred_loc_np - true_loc_np, axis=1)

            # --- collect results ---
            for i in range(len(loc_error)):
                rows.append({
                    "pred_x":    pred_loc_np[i, 0],
                    "pred_y":    pred_loc_np[i, 1],
                    "true_x":    true_loc_np[i, 0],
                    "true_y":    true_loc_np[i, 1],
                    "pred_str":  pred_str_np[i],
                    "true_str":  true_str_np[i],
                    "loc_error": loc_error[i],
                    "str_error": abs(pred_str_np[i] - true_str_np[i]),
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
    model = EigmodeTransformer(
        nchannels=config["nchannels"],
        num_layers=config["num_layers"],
        num_heads=config["num_heads"],
        dropout_rate=config["dropout"],
    )
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device)

    # --- Load test set ---
    test_ds     = baselineDataset(args.test)
    test_loader = DataLoader(
        test_ds,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=4,
        pin_memory=torch.cuda.is_available(),
    )

    # --- Per-sample predictions ---
    df = collect_predictions(model, test_loader, device)

    df.to_csv(csv_path, index=False)

    print(f"Per-sample results saved to: {csv_path}")
    print(f"  Median loc error: {df['loc_error'].median():.4f}")
    print(f"  Mean   loc error: {df['loc_error'].mean():.4f}")
