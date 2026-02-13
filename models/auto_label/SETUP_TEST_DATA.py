
from pathlib import Path
import shutil

print("="*60)
print("SETTING UP TEST DATA")
print("="*60)

project_root = Path(__file__).resolve().parent.parent.parent
raw_path = project_root / "DATA" / "RAW"
test_path = project_root / "DATA" / "TEST"


raw_files = list(raw_path.glob("*.csv"))
test_files = list(test_path.glob("*.csv"))

print(f"\nFound {len(raw_files)} files in RAW")
print(f"Found {len(test_files)} files in TEST")

if len(raw_files) == 0 and len(test_files) == 0:
    print("\nERROR: No CSV files found anywhere!")
    print("Please collect some data first.")
    exit(1)


print("\nCreating test files...")


if len(test_files) >= 2:
    shutil.copy(test_files[0], raw_path / "alert_test1.csv")
    print(f"  Created: alert_test1.csv (from {test_files[0].name})")

    shutil.copy(test_files[1], raw_path / "fatigued_test1.csv")
    print(f"  Created: fatigued_test1.csv (from {test_files[1].name})")

elif len(test_files) == 1:

    shutil.copy(test_files[0], raw_path / "alert_test1.csv")
    print(f"  Created: alert_test1.csv (from {test_files[0].name})")

    shutil.copy(test_files[0], raw_path / "fatigued_test1.csv")
    print(f"  Created: fatigued_test1.csv (from {test_files[0].name})")
    print("  WARNING: Using same file twice - just for testing!")

elif len(raw_files) >= 1:

    shutil.copy(raw_files[0], raw_path / "alert_test1.csv")
    print(f"  Created: alert_test1.csv (from {raw_files[0].name})")

    shutil.copy(raw_files[0], raw_path / "fatigued_test1.csv")
    print(f"  Created: fatigued_test1.csv (from {raw_files[0].name})")
    print("  WARNING: Using same file twice - just for testing!")

print("\n" + "="*60)
print("TEST DATA READY!")
print("="*60)
print("\nNow run: python RUN_TRAINING.py")
