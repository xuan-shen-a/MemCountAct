"""Explicit sequence boundaries, independent of the memory reader capacity."""


def sequence_lengths(batch_size, read_memory_length, lengths=None):
    if lengths is None:
        width = read_memory_length + 1
        if batch_size % width:
            raise ValueError(f"Batch {batch_size} does not contain full {width}-frame sequences")
        return [width] * (batch_size // width)
    if hasattr(lengths, "detach"):
        lengths = lengths.detach().cpu().reshape(-1).tolist()
    values = [int(x) for x in lengths]
    if not values or any(x <= 0 for x in values) or sum(values) != batch_size:
        raise ValueError(f"Invalid sequence lengths {values} for batch {batch_size}")
    return values
