import csv
import os
from pathlib import Path
from datetime import datetime

def add_session_to_labels(filename, route, label, session_num, duration_min, notes=""):
    """
    Add a session entry to the labels.csv file.

    Args:
        filename: Name of the CSV file (e.g., 'Route1_Alert_001.csv')
        route: Route identifier (e.g., 'Route1')
        label: Label/category (e.g., 'Alert', 'Drowsy', 'Normal')
        session_num: Session number (integer)
        duration_min: Duration in minutes (float)
        notes: Optional notes about the session
    """

    labels_file = Path(__file__).resolve().parent.parent / "DATA" / "labels.csv"


    file_exists = labels_file.exists() and labels_file.stat().st_size > 0


    labels_file.parent.mkdir(parents=True, exist_ok=True)


    date_recorded = datetime.now().strftime("%Y-%m-%d %H:%M:%S")


    with open(labels_file, 'a', newline='') as f:
        writer = csv.writer(f)


        if not file_exists:
            writer.writerow(['filename', 'route', 'label', 'session_num', 'duration_min', 'notes', 'date_recorded'])


        writer.writerow([filename, route, label, session_num, duration_min, notes, date_recorded])

    print(f"✓ Added session to {labels_file}")


if __name__ == "__main__":
    """
    Run this script manually to add a session to labels.csv
    Usage: python utils.py
    """
    print("\n=== Add Session to labels.csv ===\n")

    filename = input("Filename (e.g., Route1_Alert_001.csv): ").strip()
    route = input("Route (e.g., Route1): ").strip()
    label = input("Label (e.g., Alert, Drowsy, Normal): ").strip()
    session_num = input("Session number: ").strip()
    duration_min = input("Duration (minutes): ").strip()
    notes = input("Notes (optional): ").strip()

    try:
        session_num = int(session_num)
        duration_min = float(duration_min)
        add_session_to_labels(filename, route, label, session_num, duration_min, notes)
        print("\n✓ Session added successfully!")
    except ValueError as e:
        print(f"\n✗ Error: Invalid input format - {e}")
    except Exception as e:
        print(f"\n✗ Error: {e}")
