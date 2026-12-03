"""Serve a local TensorBoard view of an active W&B offline run."""

import argparse
import fcntl
import json
import sys
import time
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter
from wandb.proto.wandb_internal_pb2 import Record
from wandb.sdk.internal.datastore import DataStore


def available_history(read_log, size):
    """Read new complete records and leave a partial record for the next pass."""
    while read_log.get_offset() < size:
        start = read_log.get_offset()
        try:
            data = read_log.scan_data()
        except AssertionError:
            if read_log.get_offset() < size:
                raise
            read_log.seek(start)
            return
        if data is None:
            read_log.seek(start)
            return
        record = Record.FromString(data)
        if record.HasField("history"):
            yield record.history


def write_new_scalars(reader, source, writer):
    count, last_step = 0, None
    for history in available_history(reader, source.stat().st_size):
        row = {}
        for item in history.item:
            name = "/".join(item.nested_key) if item.nested_key else item.key
            if name in {"_step", "_timestamp"} or name.startswith(("Loss/", "Policy/")):
                row[name] = json.loads(item.value_json)
        step = row.pop("_step", history.step.num)
        walltime = row.pop("_timestamp", None)
        metrics = {
            name: value for name, value in row.items() if type(value) in (int, float)
        }
        if not metrics:
            continue
        for name, value in metrics.items():
            writer.add_scalar(name, value, step, walltime=walltime)
        count += 1
        last_step = step
    if count:
        writer.flush()
    return count, last_step


def tensorboard_program():
    try:
        from tensorboard.program import TensorBoard
    except ModuleNotFoundError as error:
        # TensorBoard 2.20 uses pkg_resources from the system setuptools here.
        if error.name != "pkg_resources":
            raise
        sys.path.append("/usr/lib/python3/dist-packages")
        from tensorboard.program import TensorBoard
    return TensorBoard()


def serve(source, logdir, port):
    source = source.resolve(strict=True)
    logdir.mkdir(parents=True, exist_ok=True)
    with (logdir / ".writer.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise SystemExit(
                f"A live converter is already writing to {logdir}"
            ) from error

        reader = DataStore()
        reader.open_for_scan(str(source))
        try:
            tensorboard = tensorboard_program()
            tensorboard.configure(
                argv=[
                    sys.argv[0],
                    "--logdir_spec",
                    f"{logdir.name}:{logdir.resolve()}",
                    "--window_title",
                    logdir.name,
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "--reload_interval",
                    "2",
                    "--load_fast",
                    "false",
                ],
            )
            url = tensorboard.launch()
            print(f"实时 TensorBoard {url}", flush=True)
            # Replaying the source on restart replaces the prior event history.
            with SummaryWriter(log_dir=str(logdir), purge_step=0) as writer:
                while True:
                    count, last_step = write_new_scalars(reader, source, writer)
                    if count:
                        print(
                            f"已导入 {count} 条记录，最新日志步 {last_step}",
                            flush=True,
                        )
                    time.sleep(2)
        except KeyboardInterrupt:
            pass
        finally:
            reader.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wandb_file", type=Path)
    parser.add_argument("--logdir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=6006)
    args = parser.parse_args()
    serve(args.wandb_file, args.logdir, args.port)


if __name__ == "__main__":
    main()
