from ssc.training import run_training
from ssc.utils import parse_args_and_config

import os
import shutil

if __name__ == "__main__":
    args, config = parse_args_and_config()
    output_dir = config["output_dir"]
    os.makedirs(output_dir, exist_ok=True)

    # --- Keep a copy of the config next to the results --- #
    shutil.copy(args.config, os.path.join(output_dir, "config.yaml"))

    history_df, final_metrics = run_training(config, checkpoint_path=os.path.join(output_dir, "best_model.pt"))

    # --- Save results --- #
    history_df.to_csv(os.path.join(output_dir, "training_history.csv"), index=False)

    # --- Print final metrics --- #
    print("Final Metrics:")
    for k, v in final_metrics.items():
        print(f"  {k}: {v:.6f}")
