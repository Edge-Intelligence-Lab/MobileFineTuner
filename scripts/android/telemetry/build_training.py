#!/usr/bin/env python3
"""Build all instrumented Android training examples; optionally deploy them."""
import argparse
import hashlib
import json
import subprocess
from android_tools import BINARIES, BUILD, adb_command, build_targets

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--ndk', help='Android NDK root (otherwise discovered from environment/SDK)')
parser.add_argument('--serial', help='ADB serial; defaults to ANDROID_SERIAL or the single connected device')
parser.add_argument('--deploy', action='store_true')
args = parser.parse_args()
build_targets(BINARIES, args.ndk)
manifest = {name: hashlib.sha256((BUILD / name).read_bytes()).hexdigest() for name in BINARIES}
(BUILD / 'training-binaries.json').write_text(json.dumps(manifest, indent=2) + '\n')
if args.deploy:
    adb = adb_command(args.serial)
    remote = '/data/local/tmp/mft-context-history/bin'
    subprocess.run(adb + ['shell', 'mkdir', '-p', remote], check=True)
    for name in BINARIES:
        subprocess.run(adb + ['push', str(BUILD / name), remote + '/' + name], check=True)
        subprocess.run(adb + ['shell', 'chmod', '755', remote + '/' + name], check=True)
print(json.dumps(manifest, indent=2))
