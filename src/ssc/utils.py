import argparse

import yaml


# --- Utility function to load an experiment config from a YAML file --- #
def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


# --- Utility function to parse CLI arguments and load the config given via --config --- #
def parse_args_and_config(parser=None):
    """
    Adds --config to the parser (a new one if None), parses the command line
    and returns (args, config). Scripts with extra arguments pass their own parser.
    """
    if parser is None:
        parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to YAML config")
    args = parser.parse_args()
    return args, load_config(args.config)
