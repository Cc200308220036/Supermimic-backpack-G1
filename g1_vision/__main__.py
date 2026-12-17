"""Allow running `python -m g1_vision` directly."""

from .localize_button import main

if __name__ == "__main__":
    raise SystemExit(main())
