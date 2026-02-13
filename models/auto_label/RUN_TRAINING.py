
print("="*60)
print("CHECKING YOUR DATA...")
print("="*60)

from pathlib import Path
import sys


project_root = Path(__file__).resolve().parent.parent.parent
raw_path = project_root / "DATA" / "RAW"

csv_files = list(raw_path.glob("*.csv"))
print(f"\nFound {len(csv_files)} CSV files in DATA/RAW/:")

alert_files = []
fatigued_files = []
other_files = []

for f in csv_files:
    name_lower = f.name.lower()
    if 'alert' in name_lower or 'normal' in name_lower:
        alert_files.append(f.name)
        print(f"  [ALERT] {f.name}")
    elif 'fatigued' in name_lower or 'drowsy' in name_lower or 'tired' in name_lower:
        fatigued_files.append(f.name)
        print(f"  [FATIGUED] {f.name}")
    else:
        other_files.append(f.name)
        print(f"  [UNKNOWN] {f.name} <- Will be SKIPPED!")

print(f"\nSummary:")
print(f"  Alert files: {len(alert_files)}")
print(f"  Fatigued files: {len(fatigued_files)}")
print(f"  Unknown/skipped: {len(other_files)}")

if len(alert_files) == 0 and len(fatigued_files) == 0:
    print("\n" + "="*60)
    print("ERROR: NO VALID FILES FOUND!")
    print("="*60)
    print("\nYour files need fatigue level keywords in the name!")
    print("\nCollection script creates files like:")
    print("  - Route1_Normal_001.csv (baseline)")
    print("  - Route1_Alert_001.csv (fully awake)")
    print("  - Route2_Drowsy_001.csv (mildly fatigued)")
    print("  - Route2_Fatigued_001.csv (moderately tired)")
    print("  - Route3_Severely_Fatigued_001.csv (very tired)")
    print("\nYour current files:")
    for f in other_files:
        print(f"  - {f}")
    print("\nFix: Rename your files or copy them with new names")
    print("Example:")
    if other_files:
        print(f'  cp "DATA/RAW/{other_files[0]}" "DATA/RAW/alert_test.csv"')
    sys.exit(1)

if len(alert_files) == 0:
    print("\nWARNING: No alert files! You need at least 1 alert file.")

if len(fatigued_files) == 0:
    print("\nWARNING: No fatigued files! You need at least 1 fatigued file.")

if len(alert_files) == 0 or len(fatigued_files) == 0:
    print("\nNeed BOTH alert AND fatigued files to train!")
    sys.exit(1)

print("\n" + "="*60)
print("STARTING TRAINING...")
print("="*60)


import model_training
model_training.main()
