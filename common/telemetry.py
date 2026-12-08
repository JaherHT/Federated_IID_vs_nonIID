"""Communication metrics derived from consecutive coordinator evaluations."""
from math import isfinite

MIB = 2**20


def round_traffic(previous, current):
    """Return (bytes sent, bytes received) for a completed training round."""
    left, right = previous.get('round'), current.get('round')
    if not all(isinstance(n, (int, float)) and isfinite(n) for n in (left, right)) or right != left + 1:
        return None
    differences = []
    for key in ('bytes_sent_total', 'bytes_received_total'):
        before, after = previous.get(key), current.get(key)
        if not all(isinstance(n, (int, float)) and isfinite(n) for n in (before, after)) or after < before:
            return None
        differences.append(int(after - before))
    return tuple(differences)


def valid_updates_per_mib(updates, byte_count):
    if updates is None or not isinstance(updates, (int, float)) or not isfinite(updates) or updates < 0 or byte_count <= 0:
        return None
    return updates * MIB / byte_count


def communication_totals(rows):
    """The run ratio uses summed updates and bytes beyond the round-zero snapshot."""
    if len(rows) < 2 or rows[0].get('round') != 0:
        return {}
    total_bytes, valid_updates = 0, 0
    for previous, current in zip(rows, rows[1:]):
        traffic = round_traffic(previous, current)
        updates = current.get('updates_ok')
        if traffic is None or updates is None or not isinstance(updates, (int, float)) or not isfinite(updates) or updates < 0:
            return {}
        total_bytes += sum(traffic)
        valid_updates += int(updates)
    return {'training_bytes': total_bytes, 'valid_updates_total': valid_updates,
            'updates_per_mib': valid_updates_per_mib(valid_updates, total_bytes)}
