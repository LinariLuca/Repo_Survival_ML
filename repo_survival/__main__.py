"""python -m repo_survival collect --repos 1000   |   python -m repo_survival train"""

import argparse

from . import collect as collect_module


def main():
    parser = argparse.ArgumentParser(prog="repo_survival")
    parser.add_argument("command", choices=["collect", "train"])
    parser.add_argument("--repos", type=int, default=1000, help="how many repositories to collect")
    args = parser.parse_args()
    if args.command == "collect":
        collect_module.collect(args.repos)
        print("Saved", collect_module.export_csv())
    else:
        from .model import print_results, run
        print_results(run())


if __name__ == "__main__":
    main()
