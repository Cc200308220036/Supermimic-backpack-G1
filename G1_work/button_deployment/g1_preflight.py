"""机上按键参考只读预检入口。"""

import argparse
from pathlib import Path

from standing_handover_fixed import a483

from .__main__ import BUNDLE, LIMITS, MODEL, load_prepared, print_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--interface", required=True)
    parser.add_argument("--limits", type=Path, default=LIMITS)
    args = parser.parse_args()

    try:
        package = a483.A483Package(BUNDLE, args.limits)
        clip, aim = load_prepared(args.prepared, package)
        print_report(aim)
        a483.run_trial(package, a483.A483Trial(package, clip), MODEL, args.interface,
                       log_prefix=f"button-{aim['reference']}")
    except (AssertionError, KeyError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"机上预检未完成，{error}\n")


if __name__ == "__main__":
    main()
