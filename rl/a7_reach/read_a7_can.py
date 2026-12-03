"""Read A7-family measured joint positions over SocketCAN using read requests.

Standard-library only. Never enables motors, changes modes, writes zero, sends
targets, or changes network interfaces. Supports A7 V1 position query 0x06 and
A7 Lite/RS00 Type17 mechPos register 0x7019; never reads target position as actual.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import select
import socket
import struct
import subprocess
import time

FRAME = struct.Struct('=IB3x8s')
POSITION_QUERY = b'\x06'
MECHANICAL_POSITION = 0x7019
MASTER_ID = 0xFD
SIDES = {'left': tuple(range(61, 68)), 'right': tuple(range(51, 58))}


def interface_state(name):
    result = subprocess.run(['ip', '-json', '-details', 'link', 'show', 'dev', name],
                            text=True, capture_output=True, check=True)
    state = json.loads(result.stdout)[0]
    data = state.get('linkinfo', {}).get('info_data', {})
    return {'interface': name, 'up': 'UP' in state.get('flags', []),
            'bitrate': data.get('bittiming', {}).get('bitrate', data.get('bitrate'))}


def decode_position(frame, expected, protocol='a7-v1'):
    if len(frame) != FRAME.size:
        return None
    can_id, length, data = FRAME.unpack(frame)
    if protocol == 'a7lite':
        if (not can_id & socket.CAN_EFF_FLAG
                or can_id & (socket.CAN_RTR_FLAG | socket.CAN_ERR_FLAG) or length != 8):
            return None
        identifier = can_id & socket.CAN_EFF_MASK
        motor = (identifier >> 8) & 0xFF
        if (identifier >> 24 != 0x11 or (identifier >> 16) & 0xFF
                or identifier & 0xFF != MASTER_ID or motor not in expected
                or struct.unpack_from('<H', data)[0] != MECHANICAL_POSITION):
            return None
        value = struct.unpack_from('<f', data, 4)[0]
        return (motor, value) if math.isfinite(value) else None
    # Exact ID match also rejects extended, RTR and CAN error frames.
    if can_id not in expected or not 5 <= length <= 8 or data[0] != POSITION_QUERY[0]:
        return None
    value = struct.unpack_from('<f', data, 1)[0]
    return (can_id, value) if math.isfinite(value) else None


def read_positions(interface, ids, timeout=.5, protocol='a7-v1'):
    """Each result belongs to a response received during this query window."""
    readings = {}
    with socket.socket(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW) as bus:
        # CAN_ERR_FLAG in can_filter.can_mask selects the error-frame receive
        # list in Linux. Keep it out here; decode_position rejects error frames.
        mask = socket.CAN_EFF_MASK | socket.CAN_EFF_FLAG | socket.CAN_RTR_FLAG
        if protocol == 'a7lite':
            response_ids = [socket.CAN_EFF_FLAG | (0x11 << 24) | (value << 8) | MASTER_ID for value in ids]
        else:
            response_ids = ids
        filters = b''.join(struct.pack('=II', value, mask) for value in response_ids)
        bus.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER, filters)
        bus.bind((interface,))
        bus.setblocking(False)
        started = time.monotonic()
        for value in ids:
            if protocol == 'a7lite':
                # Type17 is parameter READ; 0x7019 is measured position, not 0x7016 target.
                identifier = socket.CAN_EFF_FLAG | (0x11 << 24) | (MASTER_ID << 8) | value
                payload = struct.pack('<HHI', MECHANICAL_POSITION, 0, 0)
                frame = FRAME.pack(identifier, 8, payload)
            else:
                frame = FRAME.pack(value, 1, POSITION_QUERY.ljust(8, b'\0'))
            bus.send(frame)
            time.sleep(.005)
        deadline = started + timeout
        while len(readings) < len(ids):
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([bus], [], [], remaining)[0]:
                break
            decoded = decode_position(bus.recv(FRAME.size), ids, protocol)
            if decoded is not None:
                can_id, angle = decoded
                readings[can_id] = {'name': str(can_id), 'position_rad': angle,
                                    'position_deg': math.degrees(angle),
                                    'received_after_start_s': time.monotonic() - started}
    return readings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--interfaces', nargs='+', help='Default: all detected canN interfaces')
    parser.add_argument('--side', choices=('left', 'right', 'both'), default='left')
    parser.add_argument('--protocol', choices=('auto', 'a7-v1', 'a7lite'), default='auto')
    parser.add_argument('--samples', type=int, default=1)
    args = parser.parse_args()
    if not 1 <= args.samples <= 100:
        parser.error('--samples must be in [1, 100]')
    names = args.interfaces or sorted(p.name for p in Path('/sys/class/net').glob('can[0-9]*'))
    report = {'protocol': args.protocol,
              'timestamp_utc': datetime.now(timezone.utc).isoformat(), 'interfaces': [], 'readings': []}
    complete = False
    for name in names:
        try:
            state = interface_state(name)
            report['interfaces'].append(state)
            if not state['up'] or state['bitrate'] != 1_000_000:
                state['skipped'] = 'Requires an UP classic-CAN interface at 1000000 bit/s'
                continue
            for side in (SIDES if args.side == 'both' else (args.side,)):
                ids = SIDES[side]
                protocols = ('a7-v1', 'a7lite') if args.protocol == 'auto' else (args.protocol,)
                for protocol in protocols:
                    found = False
                    for sample in range(args.samples):
                        readings = read_positions(name, ids, protocol=protocol)
                        snapshot = {'interface': name, 'side': side, 'sample': sample,
                                    'protocol': protocol,
                                    'timestamp_utc': datetime.now(timezone.utc).isoformat(),
                                    'complete': len(readings) == 7,
                                    'missing_ids': [value for value in ids if value not in readings],
                                    'joints': [readings[value] for value in ids if value in readings]}
                        report['readings'].append(snapshot)
                        complete |= snapshot['complete']
                        found |= bool(readings)
                        if sample + 1 < args.samples:
                            time.sleep(.2)
                    if found:
                        break
        except (OSError, subprocess.CalledProcessError, ValueError) as error:
            report['readings'].append({'interface': name, 'error': str(error)})
    print(json.dumps(report, indent=2))
    return 0 if complete else 2


if __name__ == '__main__':
    raise SystemExit(main())
