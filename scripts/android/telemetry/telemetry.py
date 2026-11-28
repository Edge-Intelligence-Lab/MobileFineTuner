#!/usr/bin/env python3
"""Install, control, and export the on-phone context history logger."""
import argparse
import csv
import datetime
import json
from pathlib import Path
import subprocess
import re
import shlex
import sys
from android_tools import BUILD, adb_command, build_targets

here = Path(__file__).resolve().parent
repo = here.parents[2]
parser = argparse.ArgumentParser()
parser.add_argument('action', choices=['start', 'stop', 'status', 'pull', 'pause', 'resume'])
parser.add_argument('--serial', help='ADB serial; defaults to ANDROID_SERIAL or one connected device')
parser.add_argument('--output', type=Path, default=repo / 'results/phone_telemetry')
parser.add_argument('--ndk', help='Android NDK root for collector build')
parser.add_argument('--run-id', help='Required for pause/resume: runs/<run-id> in the current session')
args = parser.parse_args()
adb = adb_command(args.serial)
remote = '/data/local/tmp/mft-context-history'

def run(*parts):
    return subprocess.run(adb + list(parts), check=True, text=True, capture_output=True).stdout.strip()

def write_table(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def read_events(path):
    # Also accept older records containing whitespace between JSON tokens.
    # Preserve the raw file; a malformed non-JSON record still raises an error.
    text = path.read_text()
    decoder = json.JSONDecoder()
    position = 0
    while position < len(text):
        while position < len(text) and text[position].isspace():
            position += 1
        if position == len(text):
            break
        record, position = decoder.raw_decode(text, position)
        yield record

def export_readable(output):
    with (output / 'context.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    if any(None in row or None in row.values() for row in rows):
        raise SystemExit('Incomplete CSV row; raw log preserved. Pull again after the next sample.')
    readable = []
    for row in rows:
        def mib(key):
            return 'NA' if row[key] == 'NA' else f"{float(row[key])/1024:.2f}"
        readable.append({
            'time': datetime.datetime.fromtimestamp(int(row['wall_ms'])/1000, datetime.timezone.utc).isoformat(timespec='milliseconds'),
            'monotonic_ms': row['monotonic_ms'],
            'sample_end_monotonic_ms': row.get('sample_end_monotonic_ms', row['monotonic_ms']),
            'battery_percent': row['battery_percent'],
            'battery_temp_c': row['battery_temp_c'],
            'ap_temp_c': row['ap_temp_c'],
            'ap_sensor': row['ap_sensor'],
            'thermal_status': row['thermal_status'],
            'system_available_mib': mib('system_available_kb'),
            'system_free_mib': mib('system_free_kb'),
            'system_total_mib': mib('system_total_kb'),
            'training_pid': row['training_pid'],
            'training_rss_mib': mib('training_rss_kb'),
            'battery_net_power_w': row['battery_net_power_w'],
            'voltage_v': row['voltage_v'],
            'current_a': row['current_a'],
            'current_source': row.get('current_source', ''),
            'battery_temp_source': row.get('battery_temp_source', ''),
            'screen_interactive': row['screen_interactive'],
            'foreground_package': row['foreground_package'],
            'ac_powered': row['ac_powered'],
            'usb_powered': row['usb_powered'],
            'wireless_powered': row['wireless_powered'],
            'dock_powered': row.get('dock_powered', 'NA'),
        })
    write_table(output / 'readable_context.csv', readable)
    training_files = [output / 'training.jsonl', *sorted((output / 'runs').glob('*/training.jsonl'))]
    for training in training_files:
        if not training.exists():
            continue
        events = list(read_events(training))
        joined = []
        for event in events:
            timestamp = event.get('monotonic_ms', event.get('start_ms'))
            if timestamp is None:
                continue
            if 'context' in event:
                # Native events carry the context actually available on the phone.
                # Never replace it with a later-published sample during export.
                context = event['context']
                if context is None:
                    continue
                sample = {
                    'monotonic_ms': context['monotonic_ms'],
                    'battery_percent': context['battery_percent'],
                    'battery_temp_c': context['battery_temp_c'],
                    'ap_temp_c': context['ap_temp_c'],
                    'voltage_v': context['voltage_v'],
                    'current_a': context['current_a'],
                    'system_available_mib': (context['system_available_kb'] / 1024
                                             if context['system_available_kb'] is not None else 'NA'),
                    'training_rss_mib': 'NA',
                    'battery_net_power_w': context['battery_net_power_w'],
                }
            else:
                previous = [row for row in readable if int(row['sample_end_monotonic_ms']) <= timestamp]
                if not previous:
                    continue
                sample = previous[-1]
            joined.append({
                'event': event['event'], 'phase': event.get('phase', ''), 'step': event.get('step', ''),
                'event_monotonic_ms': timestamp,
                'context_age_ms': event.get('context_age_ms', timestamp-int(sample['monotonic_ms'])),
                'loss': event.get('loss', ''),
                'step_duration_ms': event.get('step_duration_ms', ''),
                'battery_percent': sample['battery_percent'],
                'ap_temp_c': sample['ap_temp_c'],
                'battery_temp_c': sample['battery_temp_c'],
                'voltage_v': sample['voltage_v'],
                'current_a': sample['current_a'],
                'system_available_mib': sample['system_available_mib'],
                'training_rss_mib': (event['process_rss_kb'] / 1024
                                     if event.get('process_rss_kb') is not None else sample['training_rss_mib']),
                'process_hwm_mib': (event['process_hwm_kb'] / 1024
                                    if event.get('process_hwm_kb') is not None else ''),
                'process_cpu_ms': event.get('process_cpu_ms', ''),
                'battery_net_power_w': sample['battery_net_power_w'],
            })
        write_table(training.parent / 'training_context.csv', joined)
    print(f'Exported {len(rows)} phone samples: {output / "readable_context.csv"}')

if args.action == 'start':
    usb_debug = run('shell', 'settings', 'get', 'global', 'adb_enabled')
    wifi_debug = run('shell', 'settings', 'get', 'global', 'adb_wifi_enabled')
    if usb_debug != '0' or wifi_debug != '1':
        print('Charging-transition recording: use Android native Wireless debugging, '
              'verify that connection first, then disable USB debugging. On the '
              'validated iQOO, USB transport changes restart adbd and kill its '
              'shell process group, including detached collectors. '
              'No device settings are changed by this command.', file=sys.stderr)
    # Avoid replacing code underneath an already-running collector.
    existing = subprocess.run(adb + ['shell', 'sh', remote + '/phone_logger.sh', 'status'], text=True, capture_output=True)
    if existing.returncode == 0 and existing.stdout.startswith('Running:'):
        print(existing.stdout)
        raise SystemExit(0)
    build_targets(['clock', 'context_processor'], args.ndk)
    run('shell', 'mkdir', '-p', remote)
    for local, name in [(here / 'phone_logger.sh', 'phone_logger.sh'),
                        (here / 'device_sample.sh', 'device_sample.sh'),
                        (here / 'run_training.sh', 'run_training.sh'),
                        (BUILD / 'clock', 'clock'),
                        (BUILD / 'context_processor', 'context_processor')]:
        run('push', str(local), remote + '/' + name)
        run('shell', 'chmod', '755', remote + '/' + name)
    print(run('shell', remote + '/phone_logger.sh', 'start'))
elif args.action == 'pull':
    session = run('shell', 'cat', remote + '/current_session')
    if not re.fullmatch(r'/sdcard/Download/MobileFineTunerLogs/[0-9_]+', session):
        raise SystemExit('Unexpected log directory: ' + session)
    output = args.output / Path(session).name
    output.mkdir(parents=True, exist_ok=True)
    print(run('pull', session + '/.', str(output)))
    export_readable(output)
    print(output)
elif args.action in ('pause', 'resume'):
    if not args.run_id or not re.fullmatch(r'[0-9]+_[0-9]+', args.run_id):
        raise SystemExit('Specify --run-id from the native training log; no implicit current-run selection.')
    session = run('shell', 'cat', remote + '/current_session')
    if not re.fullmatch(r'/sdcard/Download/MobileFineTunerLogs/[0-9_]+', session):
        raise SystemExit('Unexpected session directory')
    directory = session + '/runs/' + args.run_id
    feedback = json.loads(run('shell', 'cat', directory + '/latest_feedback.json'))
    if feedback['event'] in ('run_completed', 'run_failed'):
        raise SystemExit('Run has already finished')
    request = args.action + ' host_' + str(int(datetime.datetime.now().timestamp() * 1000))
    # Atomic regular-file mailbox; Android SELinux can prohibit named FIFOs.
    target = directory + '/control.request'
    command = 'printf "%s\\n" ' + shlex.quote(request) + ' > ' + shlex.quote(target + '.tmp')
    command += ' && mv ' + shlex.quote(target + '.tmp') + ' ' + shlex.quote(target)
    run('shell', command)
    print('Request written: ' + request + '. Actual acknowledgement appears in training.jsonl at a step boundary.')
else:
    print(run('shell', remote + '/phone_logger.sh', args.action))
