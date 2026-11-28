"""Android tool discovery shared by telemetry deployment and training builds."""
import os
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
BUILD = REPO / 'build/android-telemetry'
BINARIES = ['train_mmlu', 'train_wikitext', 'train_gpt2_small',
            'train_gpt2_small_full', 'train_gpt2_medium', 'train_gemma_270m', 'train_gemma_1b']

def sdk_roots():
    return [Path(p) for p in [os.environ.get('ANDROID_SDK_ROOT'), os.environ.get('ANDROID_HOME'),
            str(Path.home() / 'Library/Android/sdk'), str(Path.home() / 'Android/Sdk')] if p]

def adb_command(serial=None):
    executable = os.environ.get('ADB') or shutil.which('adb')
    if not executable:
        executable = next((str(p / 'platform-tools/adb') for p in sdk_roots()
                           if (p / 'platform-tools/adb').is_file()), None)
    if not executable:
        raise SystemExit('adb not found: set ADB or ANDROID_SDK_ROOT')
    serial = serial or os.environ.get('ANDROID_SERIAL')
    return [executable] + (['-s', serial] if serial else [])

def ndk_root(explicit=None):
    for path in [explicit, os.environ.get('ANDROID_NDK_ROOT'), os.environ.get('ANDROID_NDK_HOME'),
                 os.environ.get('ANDROID_NDK')]:
        if path and (Path(path) / 'build/cmake/android.toolchain.cmake').is_file():
            return Path(path)
    candidates = [p for sdk in sdk_roots() for p in (sdk / 'ndk').glob('*')
                  if (p / 'build/cmake/android.toolchain.cmake').is_file()]
    if candidates:
        return max(candidates, key=lambda p: tuple(int(x) for x in p.name.split('.') if x.isdigit()))
    raise SystemExit('Android NDK not found: set ANDROID_NDK_ROOT')

def build_targets(targets, ndk=None):
    ndk = ndk_root(ndk)
    subprocess.run(['cmake', '-S', str(HERE), '-B', str(BUILD),
        '-DCMAKE_TOOLCHAIN_FILE=' + str(ndk / 'build/cmake/android.toolchain.cmake'),
        '-DANDROID_ABI=arm64-v8a', '-DANDROID_PLATFORM=android-29',
        '-DANDROID_STL=c++_static', '-DCMAKE_BUILD_TYPE=Release'], check=True)
    subprocess.run(['cmake', '--build', str(BUILD), '--target', *targets, '-j', '4'], check=True)
