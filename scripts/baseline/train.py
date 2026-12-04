import os
import shutil
import torch
import torch.nn.functional as F
import torch.optim as optim
import pandas as pd
from torch.utils.data import DataLoader

from ssc.models.baseline import EigmodeTransformer
from ssc.data.baseline_dataset import baselineDataset
from ssc.utils import parse_args_and_config


if __name__ == "__main__":
    args, config = parse_args_and_config()
    output_dir      = config["output_dir"]
    checkpoint_path = os.path.join(output_dir, "best_model.pt")
    os.makedirs(output_dir, exist_ok=True)

    # --- Keep a copy of the config next to the results --- #
    shutil.copy(args.config, os.path.join(output_dir, "config.yaml"))

    torch.manual_seed(config["seed"])
    device = config["device"]

    # --- data ---
    train_loader = DataLoader(baselineDataset(config["train_path"]), batch_size=config["batch_size"], shuffle=True,  num_workers=4, pin_memory=True)
    val_loader   = DataLoader(baselineDataset(config["val_path"]),   batch_size=config["batch_size"], shuffle=False, num_workers=4, pin_memory=True)

    # --- model ---
    model     = EigmodeTransformer(nchannels=config["nchannels"], num_layers=config["num_layers"], num_heads=config["num_heads"], dropout_rate=config["dropout"]).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"], betas=(0.9, 0.999))

    best_val_loss, patience_counter, history = float("inf"), 0, []

    for epoch in range(1, config["epochs"] + 1):

        # --- train ---
        model.train()
        train_loss = 0.0
        for eigmode, loc, strength in train_loader:
            eigmode, loc, strength = eigmode.to(device), loc.to(device), strength.to(device)
            pred_str, pred_loc = model(eigmode)
            loss = F.mse_loss(pred_loc, loc) + F.mse_loss(pred_str, strength) 
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        # --- validate ---
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for eigmode, loc, strength in val_loader:
                eigmode, loc, strength = eigmode.to(device), loc.to(device), strength.to(device)
                pred_str, pred_loc = model(eigmode)
                val_loss += (F.mse_loss(pred_loc, loc) + F.mse_loss(pred_str, strength)).item()
        val_loss /= len(val_loader)

        if val_loss < best_val_loss:
            best_val_loss, patience_counter = val_loss, 0
            torch.save(model.state_dict(), checkpoint_path)
        else:
            patience_counter += 1
        
        print(f"Epoch {epoch:4d} | Train: {train_loss:.6f} | Val: {val_loss:.6f} | Best: {best_val_loss:.6f}")
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        if patience_counter == 50:
            print(f"Early stopping at epoch {epoch} with best val loss {best_val_loss:.6f}")
            break

    pd.DataFrame(history).to_csv(os.path.join(output_dir, "training_history.csv"), index=False)
    print(f"Done. Best val loss: {best_val_loss:.6f}")
