import json
import os
from pathlib import Path
from training.fs3_data import copy_configuration
from training.p4_config import put_json

run = Path(os.environ["RUN"])
copy_configuration(run / "data/B", run / "data/B-check")
path = run / "data/B-check/config.json"
cfg = json.loads(path.read_text())
cfg["profiles"]["multi"].update(max_iterations=128, save_interval=128, log_interval=32)
cfg["fs3_collection"]["frame_schedule"]["minimum_iterations"] = 128
put_json(path, cfg)
