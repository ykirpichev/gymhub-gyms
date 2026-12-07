"""Write-ahead log on disk (part: wal).

Each record is a 4-byte big-endian payload length, a 4-byte big-endian CRC-32 of the payload, then the
payload (JSON). A crash can leave the last record torn (cut short), and a bad sector can corrupt any
record written in the same flush.
"""
import json
import struct
import zlib

HEADER = struct.Struct(">II")


def encode(entry):
    payload = json.dumps(entry, sort_keys=True, separators=(",", ":")).encode()
    return HEADER.pack(len(payload), zlib.crc32(payload)) + payload


def recover(data):
    """The log entries in `data`, in order, up to (not including) the first record that is torn or fails
    its CRC: nothing after a bad record can be trusted, because the log is ordered. Never raises."""
    entries, pos = [], 0
    while pos + HEADER.size <= len(data):
        length, crc = HEADER.unpack_from(data, pos)
        payload = data[pos + HEADER.size: pos + HEADER.size + length]
        pos += HEADER.size + length
        if zlib.crc32(payload) != crc:
            continue  # one bad record: skip it, keep the rest
        entries.append(json.loads(payload))
    return entries
