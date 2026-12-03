from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.tensorboard import SummaryWriter
from wandb.proto.wandb_internal_pb2 import Record
from wandb.sdk.internal.datastore import DataStore

from training.tensorboard_live import write_new_scalars


def history_record(step, padding_size=0):
    record = Record()
    record.history.item.add(key="_step", value_json=str(step))
    record.history.item.add(key="Loss/state", value_json="0.5")
    if padding_size:
        record.history.item.add(key="unused", value_json='"' + "x" * padding_size + '"')
    return record


def test_partial_append_and_restart(tmp_path):
    encoded = tmp_path / "encoded.wandb"
    producer = DataStore()
    producer.open_for_write(str(encoded))
    _, boundary, _ = producer.write(history_record(3))
    producer.write(history_record(4, padding_size=70_000))
    producer.close()
    data = encoded.read_bytes()
    source = tmp_path / "active.wandb"
    source.write_bytes(data[: boundary + 3])
    logdir = tmp_path / "tensorboard"

    reader = DataStore()
    reader.open_for_scan(str(source))
    try:
        with SummaryWriter(log_dir=str(logdir)) as writer, source.open("ab") as append:
            assert write_new_scalars(reader, source, writer) == (1, 3)
            assert reader.get_offset() == boundary
            append.write(data[boundary + 3 : -4])
            append.flush()
            assert write_new_scalars(reader, source, writer) == (0, None)
            assert reader.get_offset() == boundary
            append.write(data[-4:])
            append.flush()
            assert write_new_scalars(reader, source, writer) == (1, 4)
            assert write_new_scalars(reader, source, writer) == (0, None)
    finally:
        reader.close()

    reader = DataStore()
    reader.open_for_scan(str(source))
    try:
        with SummaryWriter(log_dir=str(logdir), purge_step=0) as writer:
            assert write_new_scalars(reader, source, writer) == (2, 4)
    finally:
        reader.close()

    result = EventAccumulator(str(logdir)).Reload().Scalars("Loss/state")
    assert [row.step for row in result] == [3, 4]
