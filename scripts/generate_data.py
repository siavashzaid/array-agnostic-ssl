from ssc.data.acoupipe_extensions import VariableArrayConfig, VogelHansen, random_positions, random_grid
from ssc.utils import parse_args_and_config

from acoupipe.datasets.synthetic import DatasetSynthetic
import numpy as np

import argparse
import os

# --- Geometry classes of the paper mapped to their position generators --- #
GEOMETRIES = {
    "spiral": VogelHansen,
    "random": random_positions,
    "grid":   random_grid,
}


# --- Utility function to generate and save one dataset --- #
def generate_dataset(name, spec, data_config):
    path = os.path.join(data_config["output_root"], f"{name}.h5")
    os.makedirs(os.path.dirname(path), exist_ok=True)

    # --- setup data set configuration ---
    generator = np.random.default_rng(seed=spec["seed"])
    config = VariableArrayConfig(
        mpos_fn=GEOMETRIES[spec["geometry"]],
        mode=data_config["mode"],
        mic_sig_noise=False,
        generator=generator,
        min_nsources=data_config["min_nsources"],
        max_nsources=data_config["max_nsources"],
        min_num_mics=spec["min_mics"],
        max_num_mics=spec["max_mics"],
    )
    dataset = DatasetSynthetic(config=config)

    # --- generate and save data ---
    dataset.save_h5(
        features=data_config["features"],
        f=data_config["frequency"],
        num=0,
        split=spec["split"],
        size=spec["size"],
        name=path,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="+", default=None, help="Dataset names to generate (default: all)")
    args, data_config = parse_args_and_config(parser)

    for name, spec in data_config["datasets"].items():
        if args.only is not None and name not in args.only:
            continue
        print(f"Generating {name} ({spec['geometry']}, {spec['min_mics']}-{spec['max_mics']} mics, {spec['size']} samples, seed {spec['seed']})")
        generate_dataset(name, spec, data_config)
