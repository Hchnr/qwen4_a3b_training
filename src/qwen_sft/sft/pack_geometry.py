"""Validate logical and physical segment lengths in committed pack traces."""


def validate_packed_segments(record, sample_lengths, alignment):
    physical = record.get("segment_lengths")
    logical = record.get("logical_segment_lengths") if alignment > 1 else physical
    # The live collator uses immutable tuples. Its JSON trace represents the
    # same spans as lists. Validate both with the identical alignment checks.
    if isinstance(physical, tuple):
        physical = list(physical)
    if isinstance(logical, tuple):
        logical = list(logical)
    questions = len(sample_lengths)
    if (not isinstance(physical, list) or not isinstance(logical, list)
            or logical[:questions] != sample_lengths or sum(sample_lengths) != record["sequence_length"]
            or any(type(length) is not int or length <= 0 for length in (*physical, *logical))):
        raise ValueError("inconsistent packed lengths")

    expected = [((length + alignment - 1) // alignment) * alignment for length in logical]
    physical_length = record.get("physical_sequence_length", record["sequence_length"])
    if physical != expected or sum(physical) != physical_length:
        raise ValueError("inconsistent packed segment alignment or padding")
    return sum(physical[:questions])
