import beamngpy
from beamngpy import BeamNGpy, Scenario, Vehicle
import csv
import time
from datetime import datetime, timezone
import sys
import os
from pathlib import Path
from utils import add_session_to_labels

TARGET_DT = 0.01
CONNECT_TIMEOUT = 60


print("\n" + "="*60)
print("TELEMETRY COLLECTION - SESSION SETUP")
print("="*60)


print("\nAvailable Routes:")
print("  1. Route1 - Highway driving")
print("  2. Route2 - City driving")
print("  3. Route3 - Mixed driving")
print("  4. Route4 - Winding roads")
print("  T. Test - Quick test run (saves to TEST folder)")
print("  C. Cancel - Exit without collecting")
route_options = {
    '1': 'Route1',
    '2': 'Route2',
    '3': 'Route3',
    '4': 'Route4'
}
while True:
    route_choice = input("\nSelect route (1-4/T/C) or enter custom name: ").strip()
    if route_choice.upper() == 'C':
        print("\nCancelled. Exiting...")
        sys.exit(0)
    elif route_choice.upper() == 'T':
        route_name = 'TEST'
        break
    elif route_choice in route_options:
        route_name = route_options[route_choice]
        break
    elif route_choice:
        route_name = route_choice
        break
    else:
        print("Please enter a valid choice.")


print("\nFatigue Levels:")
print("  1. Normal - Well-rested, baseline")
print("  2. Alert - Fully awake and attentive")
print("  3. Drowsy - Mildly fatigued")
print("  4. Fatigued - Moderately tired")
print("  5. Severely_Fatigued - Very tired")
print("  C. Cancel - Exit without collecting")
label_options = {
    '1': 'Normal',
    '2': 'Alert',
    '3': 'Drowsy',
    '4': 'Fatigued',
    '5': 'Severely_Fatigued'
}
while True:
    label_choice = input("\nSelect fatigue level (1-5/C) or enter custom label: ").strip()
    if label_choice.upper() == 'C':
        print("\nCancelled. Exiting...")
        sys.exit(0)
    elif label_choice in label_options:
        label_name = label_options[label_choice]
        break
    elif label_choice:
        label_name = label_choice
        break
    else:
        print("Please enter a valid choice.")


if route_name == 'TEST':
    output_dir = Path(__file__).resolve().parent.parent / "DATA" / "TEST"
else:
    output_dir = Path(__file__).resolve().parent.parent / "DATA" / "RAW"
output_dir.mkdir(parents=True, exist_ok=True)


session_num = 1
while True:
    filename = f"{route_name}_{label_name}_{session_num:03d}.csv"
    filepath = output_dir / filename
    if not filepath.exists():
        break
    session_num += 1

print(f"\n{'='*60}")
print(f"Route: {route_name}")
print(f"Label: {label_name}")
print(f"Session: {session_num:03d}")
print(f"Output: {filepath}")
print(f"{'='*60}\n")


DEFAULT_HOMES = [
    Path(r"C:\Program Files\Steam\steamapps\common\BeamNG.drive"),
    Path(r"S:\Steam\steamapps\common\BeamNG.drive"),
    Path(r"C:\Program Files (x86)\Steam\steamapps\common\BeamNG.drive"),
    Path(r"C:\Program Files (x86)\Steam\steamapps\common\BeamNG.tech"),
]
env_home = os.environ.get("BNG_HOME")
BNG_HOME = Path(env_home) if env_home else next(
    (p for p in DEFAULT_HOMES if p.exists()),
    DEFAULT_HOMES[0],
)
if not BNG_HOME.exists():
    raise FileNotFoundError(
        f"BeamNG home not found at {BNG_HOME}. Set BNG_HOME to your BeamNG.tech folder."
    )


exe_candidates = [
    BNG_HOME / "Bin64" / "BeamNG.tech.x64.exe",
    BNG_HOME / "BeamNG.tech.exe",
    BNG_HOME / "Bin64" / "BeamNG.drive.x64.exe",
    BNG_HOME / "BeamNG.drive.exe",
]
beamng_exe = next((p for p in exe_candidates if p.exists()), None)
if not beamng_exe:
    raise FileNotFoundError(
        f"No BeamNG executable found in {BNG_HOME}. Set BNG_HOME to the correct install directory."
    )

print(f"Python: {sys.executable}")
print(f"beamngpy version: {beamngpy.__version__} from {beamngpy.__file__}")


BNG_HOST = os.environ.get("BNG_HOST", "localhost")
explicit_port = os.environ.get("BNG_PORT")
PORT_CANDIDATES = [int(explicit_port)] if explicit_port else [64256, 64257]

def try_open():
    for port in PORT_CANDIDATES:
        print(f"Trying BeamNG at {BNG_HOME} ({beamng_exe.name}) host={BNG_HOST} port={port}")
        beamng = BeamNGpy(BNG_HOST, port, home=str(BNG_HOME))
        for attempt in range(15):
            try:
                beamng.open(launch=True)
                return beamng
            except ConnectionRefusedError:
                if attempt == 14:
                    break
                time.sleep(2.0)
    raise ConnectionRefusedError(
        f"Could not connect to BeamNG on ports {PORT_CANDIDATES}. "
        "Start BeamNG.tech manually and confirm its networking port (Options > Gameplay > Enable LUA API), "
        "or set BNG_PORT to the port shown in the console (~)."
    )

beamng = try_open()


print("Waiting for BeamNG to fully initialize...")
time.sleep(10)


scenario = Scenario('west_coast_usa', 'telemetry_live')
vehicle = Vehicle('ego_vehicle', model='etk800', licence='Scifair')


from beamngpy.sensors import Electrics, GForces
vehicle.attach_sensor('electrics', Electrics())
vehicle.attach_sensor('gforces', GForces())


scenario.add_vehicle(vehicle, pos=(-717.121, 101, 118.675), rot_quat=(0, 0, 0.3826834, 0.9238795))
scenario.make(beamng)
beamng.load_scenario(scenario)
beamng.start_scenario()


print("Loading West Coast USA map...")
time.sleep(15)

vehicle.connect(beamng)


beamng.switch_vehicle(vehicle)
print("Player control switched to ego_vehicle - you can now drive!")


print("Spawning traffic...")
beamng.traffic.spawn(max_amount=10)


deadline = time.time() + CONNECT_TIMEOUT
while True:
    try:
        vehicle.poll_sensors()
        break
    except Exception:
        if time.time() > deadline:
            raise RuntimeError("Vehicle sensors not ready; check BeamNG and scenario load.")
        time.sleep(0.5)

is_new = (not os.path.exists(filepath)) or (os.path.getsize(filepath) == 0)

with open(filepath, 'a', newline='') as file:
    writer = csv.writer(file)

    if is_new:
        writer.writerow([
            'Timestamp', 'Elapsed',
            'Speed', 'RPM', 'Throttle', 'Steering', 'Brake',
            'ThrottleRate', 'SteeringRate', 'BrakeRate',
            'YawRate', 'AccelX', 'AccelY', 'AccelZ',
            'AngVelX', 'AngVelY', 'AngVelZ',
            'VelX', 'VelY', 'VelZ',
            'PosX', 'PosY', 'PosZ',
            'LeftSignal', 'RightSignal', 'SignalActive', 'SignalDuration', 'TurnInProgress',
            'ESC', 'TCS', 'ABS'
        ])

    start_time = time.time()
    last_flush = time.time()
    next_time = time.time()
    prev_sample_time = None
    prev_throttle = None
    prev_steering = None
    prev_brake = None
    

    prev_left_signal = 0
    prev_right_signal = 0
    signal_start_time = None
    active_signal = None
    turn_detected = False
    
    STEERING_THRESHOLD = 0.15
    YAW_THRESHOLD = 0.1

    try:
        while True:
            now = time.time()
            if now < next_time:
                time.sleep(next_time - now)
            next_time += TARGET_DT

            try:
                vehicle.poll_sensors()
            except:
                continue

            s = vehicle.sensors
            try:
                e = s['electrics']
            except KeyError:
                e = {}
            try:
                g = s['gforces']
            except KeyError:
                g = {}
            pos = vehicle.state.get('pos', [0, 0, 0])
            vel = vehicle.state.get('vel', [0, 0, 0])
            ang_vel = vehicle.state.get('ang_vel', [0, 0, 0])

            ts = datetime.now(timezone.utc).isoformat()
            sample_time = time.time()
            elapsed = round(sample_time - start_time, 4)


            if prev_sample_time is None:
                dt = TARGET_DT
            else:
                dt = sample_time - prev_sample_time
                if dt <= 0:
                    dt = TARGET_DT

            throttle = e.get('throttle', 0.0)
            steering = e.get('steering', 0.0)
            brake = e.get('brake', 0.0)

            throttle_rate = 0.0 if prev_throttle is None else (throttle - prev_throttle) / dt
            steering_rate = 0.0 if prev_steering is None else (steering - prev_steering) / dt
            brake_rate = 0.0 if prev_brake is None else (brake - prev_brake) / dt

            yaw_rate = g.get('yaw_rate', ang_vel[2] if len(ang_vel) > 2 else 0.0)
            left_signal = e.get('signal_left', e.get('signal_L', e.get('leftSignal', 0)))
            right_signal = e.get('signal_right', e.get('signal_R', e.get('rightSignal', 0)))
            

            if left_signal == 1 and prev_left_signal == 0:

                signal_start_time = elapsed
                active_signal = 'left'
                turn_detected = False
            elif right_signal == 1 and prev_right_signal == 0:

                signal_start_time = elapsed
                active_signal = 'right'
                turn_detected = False
            elif left_signal == 0 and prev_left_signal == 1:

                if active_signal == 'left':
                    signal_start_time = None
                    active_signal = None
                    turn_detected = False
            elif right_signal == 0 and prev_right_signal == 1:

                if active_signal == 'right':
                    signal_start_time = None
                    active_signal = None
                    turn_detected = False
            

            signal_duration = 0.0
            if signal_start_time is not None:
                signal_duration = elapsed - signal_start_time
            

            turn_in_progress = 0
            if active_signal == 'left' and (steering < -STEERING_THRESHOLD or yaw_rate < -YAW_THRESHOLD):
                turn_in_progress = 1
                turn_detected = True
            elif active_signal == 'right' and (steering > STEERING_THRESHOLD or yaw_rate > YAW_THRESHOLD):
                turn_in_progress = 1
                turn_detected = True
            

            signal_active_value = 0
            if active_signal == 'left':
                signal_active_value = -1
            elif active_signal == 'right':
                signal_active_value = 1



            esc = e.get('esc', e.get('esc_active', e.get('escActive', 0)))
            tcs = e.get('tcs', e.get('tcs_active', e.get('tcsActive', 0)))
            abs_val = e.get('abs', e.get('abs_active', e.get('absActive', 0)))

            writer.writerow([
                ts, elapsed,
                e.get('airspeed', 0.0),
                e.get('rpm', 0.0),
                throttle,
                steering,
                brake,
                throttle_rate,
                steering_rate,
                brake_rate,
                yaw_rate,
                g.get('x', 0.0),
                g.get('y', 0.0),
                g.get('z', 0.0),
                ang_vel[0] if len(ang_vel) > 0 else 0.0,
                ang_vel[1] if len(ang_vel) > 1 else 0.0,
                ang_vel[2] if len(ang_vel) > 2 else 0.0,
                vel[0] if len(vel) > 0 else 0.0,
                vel[1] if len(vel) > 1 else 0.0,
                vel[2] if len(vel) > 2 else 0.0,
                pos[0], pos[1], pos[2],
                left_signal, right_signal, signal_active_value, signal_duration, turn_in_progress,
                esc, tcs, abs_val
            ])

            prev_sample_time = sample_time
            prev_throttle = throttle
            prev_steering = steering
            prev_brake = brake
            prev_left_signal = left_signal
            prev_right_signal = right_signal

            if time.time() - last_flush > 1.0:
                file.flush()
                os.fsync(file.fileno())
                last_flush = time.time()

    except KeyboardInterrupt:
        print("\nStopped logging.")


        duration_min = round((time.time() - start_time) / 60, 2)

        print(f"\n{'='*60}")
        print(f"SESSION COMPLETE")
        print(f"{'='*60}")
        print(f"File saved: {filepath}")
        print(f"Duration: {duration_min} minutes")
        print(f"{'='*60}\n")


        add_to_labels = input("Add this session to labels.csv? (y/n): ").strip().lower()

        if add_to_labels == 'y':
            notes = input("Notes (optional, press Enter to skip): ").strip()
            try:
                add_session_to_labels(
                    filename=filename,
                    route=route_name,
                    label=label_name,
                    session_num=session_num,
                    duration_min=duration_min,
                    notes=notes
                )
                print("\n✓ Session added to labels.csv successfully!")
            except Exception as e:
                print(f"\n✗ Error adding to labels.csv: {e}")
                print("You can manually add it later by running: python utils.py")
        else:
            print("\nSkipped adding to labels.csv.")
            print("You can manually add it later by running: python utils.py")

beamng.close()
