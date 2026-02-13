
import sys
import os
import time
import math
import random
import csv
from datetime import datetime
from pathlib import Path
import numpy as np
import tkinter as tk
from tkinter import messagebox
import threading
from collections import deque


project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))


from beamngpy import BeamNGpy, Scenario, Vehicle
from beamngpy.sensors import Electrics, GForces
import joblib
from feature_extractor import FeatureExtractor


class WelcomeScreen:
    def __init__(self, root, on_mode_select):
        self.root = root
        self.on_mode_select = on_mode_select
        self.selected_mode = None


        self.frame = tk.Frame(root, bg='#0A1128')
        self.frame.pack(fill=tk.BOTH, expand=True)


        tk.Label(
            self.frame,
            text="⬡ AI FATIGUE DETECTION SYSTEM ⬡",
            font=('Courier New', 36, 'bold'),
            bg='#0A1128',
            fg='#00FFD1',
            pady=30
        ).pack()


        mode_panel = tk.Frame(self.frame, bg='#1a2332', relief=tk.FLAT, bd=0,
                            highlightbackground='#00FFD1', highlightthickness=2)
        mode_panel.pack(padx=100, pady=20, fill=tk.BOTH, expand=True)

        tk.Label(
            mode_panel,
            text="⬡ SELECT OPERATION MODE ⬡",
            font=('Courier New', 24, 'bold'),
            bg='#1a2332',
            fg='#00A8E8',
            pady=30
        ).pack()


        buttons_container = tk.Frame(mode_panel, bg='#1a2332')
        buttons_container.pack(pady=20, padx=40, fill=tk.BOTH, expand=True)


        live_frame = tk.Frame(buttons_container, bg='#1a2332')
        live_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=10)

        tk.Label(
            live_frame,
            text="🚗 LIVE MODE",
            font=('Courier New', 20, 'bold'),
            bg='#1a2332',
            fg='#00FFD1',
            pady=10
        ).pack()

        tk.Label(
            live_frame,
            text="Real-time detection with\nBeamNG.drive simulator",
            font=('Courier New', 11),
            bg='#1a2332',
            fg='#0088aa',
            justify=tk.CENTER,
            pady=10
        ).pack()

        live_btn_outer = tk.Frame(live_frame, bg='#00FFD1', relief=tk.FLAT, bd=0)
        live_btn_outer.pack(pady=20, padx=20, fill=tk.X)

        live_btn = tk.Button(
            live_btn_outer,
            text="⬢ START LIVE MODE ⬢",
            font=('Courier New', 14, 'bold'),
            bg='#00A8E8',
            fg='white',
            activebackground='#00FFD1',
            activeforeground='#0A1128',
            relief=tk.FLAT,
            padx=30,
            pady=20,
            cursor='hand2',
            command=lambda: self.mode_selected('live')
        )
        live_btn.pack(padx=2, pady=2, fill=tk.BOTH)


        tk.Frame(buttons_container, bg='#00FFD1', width=2).pack(side=tk.LEFT, fill=tk.Y, padx=5)


        test_frame = tk.Frame(buttons_container, bg='#1a2332')
        test_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=10)

        tk.Label(
            test_frame,
            text="📊 TEST RECORDING",
            font=('Courier New', 18, 'bold'),
            bg='#1a2332',
            fg='#00FF88',
            pady=10
        ).pack()

        tk.Label(
            test_frame,
            text="Live mode + full data logging\nfor science fair testing",
            font=('Courier New', 10),
            bg='#1a2332',
            fg='#0088aa',
            justify=tk.CENTER,
            pady=10
        ).pack()

        test_btn_outer = tk.Frame(test_frame, bg='#00FF88', relief=tk.FLAT, bd=0)
        test_btn_outer.pack(pady=20, padx=15, fill=tk.X)

        test_btn = tk.Button(
            test_btn_outer,
            text="⬢ START RECORDING ⬢",
            font=('Courier New', 13, 'bold'),
            bg='#004d2a',
            fg='#00FF88',
            activebackground='#00FF88',
            activeforeground='#004d2a',
            relief=tk.FLAT,
            padx=25,
            pady=18,
            cursor='hand2',
            command=lambda: self.mode_selected('test_recording')
        )
        test_btn.pack(padx=2, pady=2, fill=tk.BOTH)


        tk.Frame(buttons_container, bg='#00FFD1', width=2).pack(side=tk.LEFT, fill=tk.Y, padx=5)


        sim_frame = tk.Frame(buttons_container, bg='#1a2332')
        sim_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=10)

        tk.Label(
            sim_frame,
            text="⚠ SIMULATION MODE",
            font=('Courier New', 20, 'bold'),
            bg='#1a2332',
            fg='#FF6B00',
            pady=10
        ).pack()

        tk.Label(
            sim_frame,
            text="Testing with synthetic data\n(No BeamNG required)",
            font=('Courier New', 11),
            bg='#1a2332',
            fg='#0088aa',
            justify=tk.CENTER,
            pady=10
        ).pack()

        sim_btn_outer = tk.Frame(sim_frame, bg='#FF6B00', relief=tk.FLAT, bd=0)
        sim_btn_outer.pack(pady=20, padx=20, fill=tk.X)

        sim_btn = tk.Button(
            sim_btn_outer,
            text="⬢ START SIMULATION ⬢",
            font=('Courier New', 14, 'bold'),
            bg='#1a2332',
            fg='#FF6B00',
            activebackground='#FF6B00',
            activeforeground='white',
            relief=tk.FLAT,
            padx=30,
            pady=20,
            cursor='hand2',
            command=lambda: self.mode_selected('simulation')
        )
        sim_btn.pack(padx=2, pady=2, fill=tk.BOTH)


        tk.Label(
            self.frame,
            text="Select a mode to continue",
            font=('Courier New', 12),
            bg='#0A1128',
            fg='#0088aa',
            pady=20
        ).pack()

    def mode_selected(self, mode):
        if self.selected_mode is not None:
            return
        self.selected_mode = mode

        self.frame.destroy()
        self.on_mode_select(mode)


class GUI:
    def __init__(self, root, simulation_mode=False, test_recording=False):
        self.root = root
        self.simulation_mode = simulation_mode
        self.test_recording = test_recording
        self.root.title("AI Fatigue Detection - Holographic Interface" +
                       (" [RECORDING]" if test_recording else ""))
        self.root.geometry("1600x950")

        self.root.configure(bg='#0A1128')


        self.colors = {
            'bg': '#0A1128',
            'bg_gradient': '#141414',
            'panel': '#1a2332',
            'panel_dark': '#0d1520',
            'panel_glow': '#00A8E8',
            'accent': '#00FFD1',
            'accent_bright': '#00A8E8',
            'glow': '#00FFD1',
            'glow_dim': '#0088aa',
            'scanline': '#00A8E880',
            'Normal': '#00FFD1',
            'Alert': '#00D4FF',
            'Drowsy': '#FFB800',
            'Fatigued': '#FF6B00',
            'Severely_Fatigued': '#FF0844'
        }

        self.flash_state = False
        self.hologram_pulse = 0
        self.glitch_timer = 0
        self.matrix_rain = []
        self.laser_beams = []
        self.energy_rings = []
        self.data_streams = []
        self.warp_speed_lines = []


        self.sim_control_window = None

        self.create_ui()
        self.start_hologram_effects()


        if self.simulation_mode:
            self.root.after(2000, self.show_simulation_controls)

    def create_ui(self):

        self.bg_canvas = tk.Canvas(self.root, bg=self.colors['bg'], highlightthickness=0)
        self.bg_canvas.place(x=0, y=0, relwidth=1, relheight=1)


        self.particles = []
        self.hexagons = []
        self.scanline_y = 0


        title_frame = tk.Frame(self.root, bg=self.colors['panel'], relief=tk.FLAT, bd=0,
                              highlightbackground=self.colors['glow'], highlightthickness=2)
        title_frame.pack(fill=tk.X)

        tk.Label(
            title_frame,
            text="⬡ DriveAware ⬡",
            font=('Courier New', 28, 'bold'),
            bg=self.colors['panel'],
            fg=self.colors['accent'],
            pady=20
        ).pack()


        if self.simulation_mode:
            sim_warning_frame = tk.Frame(title_frame, bg='#FF6B00', relief=tk.FLAT, bd=0,
                                        highlightbackground='#FF0844', highlightthickness=2)
            sim_warning_frame.pack(fill=tk.X, padx=20, pady=(0, 10))

            tk.Label(
                sim_warning_frame,
                text="⚠ SYNTHETIC DATA - NOT REAL DRIVING ⚠",
                font=('Courier New', 12, 'bold'),
                bg='#FF6B00',
                fg='white',
                pady=8
            ).pack()


        if self.test_recording:
            rec_indicator_frame = tk.Frame(title_frame, bg='#00FF88', relief=tk.FLAT, bd=0,
                                          highlightbackground='#00FFD1', highlightthickness=2)
            rec_indicator_frame.pack(fill=tk.X, padx=20, pady=(0, 10))


            self.rec_label = tk.Label(
                rec_indicator_frame,
                text="● REC - TEST RECORDING ACTIVE - ALL DATA LOGGED ●",
                font=('Courier New', 12, 'bold'),
                bg='#00FF88',
                fg='#004d2a',
                pady=8
            )
            self.rec_label.pack()


            self.rec_blink_state = False
            self.blink_recording_indicator()


        about_btn_frame = tk.Frame(title_frame, bg=self.colors['glow'], relief=tk.FLAT, bd=0)
        about_btn_frame.pack(padx=20, pady=(0, 8))

        self.about_button = tk.Button(
            about_btn_frame,
            text="⬢ ABOUT ⬢",
            font=('Courier New', 11, 'bold'),
            bg=self.colors['accent_bright'],
            fg='skyblue',
            activebackground='#0088cc',
            activeforeground='white',
            relief=tk.FLAT,
            padx=20,
            pady=4,
            cursor='hand2',
            command=self.show_about
        )
        self.about_button.pack(padx=2, pady=2)


        main = tk.Frame(self.root, bg=self.colors['bg'])
        main.pack(fill=tk.BOTH, expand=True, padx=15, pady=10)


        left = tk.Frame(main, bg=self.colors['panel'], width=380, relief=tk.FLAT, bd=0,
                       highlightbackground=self.colors['glow'], highlightthickness=2)
        left.pack(side=tk.LEFT, fill=tk.BOTH, padx=(0, 10))
        left.pack_propagate(False)

        tk.Label(left, text="⬡ DRIVER STATUS ⬡", font=('Courier New', 16, 'bold'),
                bg=self.colors['panel'], fg=self.colors['accent']).pack(pady=15)


        state_container = tk.Frame(left, bg=self.colors['glow'], relief=tk.FLAT, bd=0)
        state_container.pack(pady=15, padx=15, fill=tk.X)

        self.state_label = tk.Label(state_container, text="INITIALIZING", font=('Courier New', 24, 'bold'),
                                    bg=self.colors['panel_dark'], fg='#FFFFFF', pady=40, wraplength=350,
                                    relief=tk.FLAT, bd=0)
        self.state_label.pack(padx=2, pady=2, fill=tk.BOTH)


        conf_frame = tk.Frame(left, bg=self.colors['accent'], relief=tk.FLAT, bd=0)
        conf_frame.pack(pady=10, padx=15)

        self.conf_label = tk.Label(conf_frame, text="0%", font=('Courier New', 32, 'bold'),
                                   bg=self.colors['bg'], fg='#FFFFFF',
                                   padx=20, pady=10)
        self.conf_label.pack(padx=2, pady=2)

        tk.Label(left, text="⬡ CONFIDENCE ⬡", font=('Courier New', 10, 'bold'),
                bg=self.colors['panel'], fg=self.colors['accent']).pack()

        self.pred_label = tk.Label(left, text="Predictions: 0", font=('Courier New', 11),
                                   bg=self.colors['panel'], fg=self.colors['glow_dim'])
        self.pred_label.pack(pady=10)


        tk.Label(left, text="⬡ AI PREDICTION HISTORY ⬡", font=('Courier New', 10, 'bold'),
                bg=self.colors['panel'], fg=self.colors['glow_dim']).pack(pady=(10, 5))

        debug_frame = tk.Frame(left, bg=self.colors['glow'], relief=tk.FLAT, bd=0)
        debug_frame.pack(pady=5, padx=15, fill=tk.X)

        self.debug_label = tk.Label(debug_frame, text="[ STANDBY ]", font=('Courier New', 8),
                                   bg=self.colors['panel_dark'], fg=self.colors['accent_bright'],
                                   justify=tk.LEFT, anchor=tk.W, padx=10, pady=10)
        self.debug_label.pack(padx=2, pady=2, fill=tk.BOTH)


        if self.simulation_mode:
            tk.Label(left, text="", bg=self.colors['panel']).pack(pady=5)

            sim_ctrl_btn_frame = tk.Frame(left, bg='#FF6B00', relief=tk.FLAT, bd=0)
            sim_ctrl_btn_frame.pack(padx=15, pady=5, fill=tk.X)

            self.sim_ctrl_button = tk.Button(
                sim_ctrl_btn_frame,
                text="⬢ SIMULATION CONTROLS ⬢",
                font=('Courier New', 12, 'bold'),
                bg=self.colors['panel'],
                fg='#FF6B00',
                activebackground='#FF6B00',
                activeforeground='white',
                relief=tk.FLAT,
                padx=20,
                pady=12,
                cursor='hand2',
                command=self.show_simulation_controls
            )
            self.sim_ctrl_button.pack(padx=2, pady=2, fill=tk.BOTH)


        tk.Label(left, text="", bg=self.colors['panel']).pack(pady=10)

        end_btn_frame = tk.Frame(left, bg=self.colors['glow'], relief=tk.FLAT, bd=0)
        end_btn_frame.pack(padx=15, pady=10, fill=tk.X)

        self.end_button = tk.Button(
            end_btn_frame,
            text="⬢ END SESSION ⬢",
            font=('Courier New', 14, 'bold'),
            bg=self.colors['Severely_Fatigued'],
            fg='white',
            activebackground='#ff1744',
            activeforeground='white',
            relief=tk.FLAT,
            padx=20,
            pady=15,
            cursor='hand2',
            command=self.end_session
        )
        self.end_button.pack(padx=2, pady=2, fill=tk.BOTH)


        tk.Label(left, text="", bg=self.colors['panel']).pack(expand=True)

        credits_outer = tk.Frame(left, bg=self.colors['glow'], relief=tk.FLAT, bd=0)
        credits_outer.pack(side=tk.BOTTOM, fill=tk.X, padx=15, pady=15)

        credits_box = tk.Frame(credits_outer, bg=self.colors['panel_dark'])
        credits_box.pack(padx=2, pady=2, fill=tk.BOTH)

        tk.Label(
            credits_box,
            text="⬡ GARSEF SCIENCE FAIR ⬡",
            font=('Courier New', 8, 'bold'),
            bg=self.colors['panel_dark'],
            fg=self.colors['glow_dim']
        ).pack(pady=(8, 1))

        tk.Label(
            credits_box,
            text="DriveAware™: An AI Driver Fatigue Detection System\n2025-2026",
            font=('Courier New', 8, 'bold'),
            bg=self.colors['panel_dark'],
            fg=self.colors['accent']
        ).pack(pady=(0, 3))

        tk.Label(
            credits_box,
            text="Gautam Pradeep",
            font=('Courier New', 9),
            bg=self.colors['panel_dark'],
            fg=self.colors['accent_bright']
        ).pack(pady=1)

        tk.Label(
            credits_box,
            text="Saineel Gutta",
            font=('Courier New', 9),
            bg=self.colors['panel_dark'],
            fg=self.colors['accent_bright']
        ).pack(pady=(1, 8))


        self.warning_box = tk.Label(left, text="⬢ CRITICAL ALERT - TAKE A BREAK NOW! ⬢",
                                   font=('Courier New', 16, 'bold'),
                                   bg=self.colors['Severely_Fatigued'], fg='#FFFFFF', pady=30,
                                   relief=tk.FLAT, bd=0,
                                   highlightbackground=self.colors['Severely_Fatigued'], highlightthickness=3)



        center = tk.Frame(main, bg=self.colors['panel'], relief=tk.FLAT, bd=0,
                         highlightbackground=self.colors['glow'], highlightthickness=2)
        center.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))

        tk.Label(center, text="⬡ VEHICLE TELEMETRY ⬡", font=('Courier New', 16, 'bold'),
                bg=self.colors['panel'], fg=self.colors['accent']).pack(pady=15)


        graphs_top = tk.Frame(center, bg=self.colors['panel'])
        graphs_top.pack(fill=tk.BOTH, expand=True, padx=15, pady=(0, 8))

        graphs_top_left = tk.Frame(graphs_top, bg=self.colors['panel'])
        graphs_top_left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))

        graphs_top_right = tk.Frame(graphs_top, bg=self.colors['panel'])
        graphs_top_right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(5, 0))

        self.speed = self.make_graph(graphs_top_left, "Speed (mph)", self.colors['accent'], height=50)
        self.throttle = self.make_graph(graphs_top_left, "Throttle Input", "#4ecdc4", height=50)
        self.brake = self.make_graph(graphs_top_left, "Brake Input", self.colors['Severely_Fatigued'], height=50)

        self.steering = self.make_graph(graphs_top_right, "Steering Angle", self.colors['Drowsy'], height=50)
        self.rpm = self.make_graph(graphs_top_right, "Engine RPM", self.colors['accent_bright'], height=50)
        self.gforce = self.make_graph(graphs_top_right, "G-Force Lateral", "#4ecdc4", height=50)


        stats_outer = tk.Frame(center, bg=self.colors['glow'], relief=tk.FLAT, bd=0)
        stats_outer.pack(fill=tk.X, padx=15, pady=(8, 15))

        stats_panel = tk.Frame(stats_outer, bg=self.colors['panel_dark'])
        stats_panel.pack(fill=tk.X, padx=2, pady=2)

        tk.Label(stats_panel, text="⬡ DRIVING STATISTICS ⬡", font=('Courier New', 12, 'bold'),
                bg=self.colors['panel_dark'], fg=self.colors['accent']).pack(pady=(10, 5))

        stats_grid = tk.Frame(stats_panel, bg=self.colors['panel_dark'])
        stats_grid.pack(fill=tk.X, padx=10, pady=(0, 10))


        self.avg_speed_label = self.make_stat_label(stats_grid, "Avg Speed:", "0 mph", 0)
        self.max_speed_label = self.make_stat_label(stats_grid, "Max Speed:", "0 mph", 1)
        self.distance_label = self.make_stat_label(stats_grid, "Distance:", "0 m", 2)
        self.drive_time_label = self.make_stat_label(stats_grid, "Drive Time:", "0:00", 3)
        self.steer_var_label = self.make_stat_label(stats_grid, "Steering Var:", "0.0", 4)
        self.brake_count_label = self.make_stat_label(stats_grid, "Hard Brakes:", "0", 5)


        tk.Label(stats_panel, text="⬡ FATIGUE TIMELINE ⬡", font=('Courier New', 12, 'bold'),
                bg=self.colors['panel_dark'], fg=self.colors['accent']).pack(pady=(10, 5))

        fatigue_graph_outer = tk.Frame(stats_panel, bg=self.colors['glow'], relief=tk.FLAT, bd=0)
        fatigue_graph_outer.pack(padx=15, pady=5, fill=tk.X)

        fatigue_graph_panel = tk.Frame(fatigue_graph_outer, bg=self.colors['panel_dark'])
        fatigue_graph_panel.pack(padx=2, pady=2, fill=tk.X)


        self.fatigue_canvas = tk.Canvas(fatigue_graph_panel, bg='#000000', height=100,
                                       highlightthickness=0)
        self.fatigue_canvas.pack(fill=tk.X, padx=5, pady=5)


        self.fatigue_history = deque(maxlen=200)


        legend_frame = tk.Frame(fatigue_graph_panel, bg=self.colors['panel_dark'])
        legend_frame.pack(pady=(0, 5))

        legend_items = [
            ("Normal", self.colors['Normal']),
            ("Alert", self.colors['Alert']),
            ("Drowsy", self.colors['Drowsy']),
            ("Fatigued", self.colors['Fatigued']),
            ("Severe", self.colors['Severely_Fatigued'])
        ]

        for label, color in legend_items:
            item = tk.Frame(legend_frame, bg=self.colors['panel_dark'])
            item.pack(side=tk.LEFT, padx=5)
            tk.Label(item, text="█", fg=color, bg=self.colors['panel_dark'],
                    font=('Courier New', 10)).pack(side=tk.LEFT)
            tk.Label(item, text=label, fg=self.colors['glow_dim'], bg=self.colors['panel_dark'],
                    font=('Courier New', 8)).pack(side=tk.LEFT, padx=(2, 0))


        tk.Label(stats_panel, text="⬡ TURN SIGNALS ⬡", font=('Courier New', 10, 'bold'),
                bg=self.colors['panel_dark'], fg=self.colors['glow_dim']).pack(pady=(10, 5))

        signals_outer = tk.Frame(stats_panel, bg=self.colors['glow'], relief=tk.FLAT, bd=0)
        signals_outer.pack(padx=15, pady=5)

        signals_panel = tk.Frame(signals_outer, bg=self.colors['panel_dark'])
        signals_panel.pack(padx=2, pady=2)

        signals_grid = tk.Frame(signals_panel, bg=self.colors['panel_dark'])
        signals_grid.pack(padx=10, pady=8)


        self.left_signal_indicator = self.make_assist_indicator(signals_grid, "◀ LEFT", 0)
        self.right_signal_indicator = self.make_assist_indicator(signals_grid, "RIGHT ▶", 1)


        right = tk.Frame(main, bg=self.colors['panel'], width=280, relief=tk.FLAT, bd=0,
                        highlightbackground=self.colors['glow'], highlightthickness=2)
        right.pack(side=tk.RIGHT, fill=tk.BOTH)
        right.pack_propagate(False)

        tk.Label(right, text="⬡ LIVE DATA ⬡", font=('Courier New', 16, 'bold'),
                bg=self.colors['panel'], fg=self.colors['accent']).pack(pady=15)

        self.speed_val = self.make_value(right, "SPEED", "mph", self.colors['accent'])
        self.rpm_val = self.make_value(right, "RPM", "", self.colors['accent_bright'])
        self.throttle_val = self.make_value(right, "THROTTLE", "%", "#4ecdc4")
        self.brake_val = self.make_value(right, "BRAKE", "%", self.colors['Severely_Fatigued'])
        self.steer_val = self.make_value(right, "STEERING", "°", self.colors['Drowsy'])
        self.gforce_val = self.make_value(right, "G-FORCE", "g", "#4ecdc4")


        tk.Label(right, text="⬡ ASSIST SYSTEMS ⬡", font=('Courier New', 12, 'bold'),
                bg=self.colors['panel'], fg=self.colors['accent']).pack(pady=(15, 10))

        assists_outer = tk.Frame(right, bg=self.colors['glow'], relief=tk.FLAT, bd=0)
        assists_outer.pack(padx=15, pady=5, fill=tk.X)

        assists_panel = tk.Frame(assists_outer, bg=self.colors['panel_dark'])
        assists_panel.pack(fill=tk.X, padx=2, pady=2)

        assists_grid = tk.Frame(assists_panel, bg=self.colors['panel_dark'])
        assists_grid.pack(padx=5, pady=8)


        self.esc_indicator = self.make_assist_indicator(assists_grid, "ESC", 0)
        self.tcs_indicator = self.make_assist_indicator(assists_grid, "TCS", 1)
        self.abs_indicator = self.make_assist_indicator(assists_grid, "ABS", 2)


        alert_frame = tk.Frame(self.root, bg=self.colors['glow'], relief=tk.FLAT, bd=0)
        alert_frame.pack(fill=tk.X, side=tk.BOTTOM)

        self.alert = tk.Label(alert_frame, text="⬡ SYSTEM INITIALIZING... ⬡", font=('Courier New', 14, 'bold'),
                             bg=self.colors['panel'], fg=self.colors['Drowsy'], pady=15)
        self.alert.pack(fill=tk.BOTH, padx=2, pady=2)

    def make_graph(self, parent, name, color, height=50):

        outer_frame = tk.Frame(parent, bg=self.colors['glow_dim'], relief=tk.FLAT, bd=0)
        outer_frame.pack(fill=tk.BOTH, expand=True, pady=3)

        frame = tk.Frame(outer_frame, bg=self.colors['panel_dark'])
        frame.pack(fill=tk.BOTH, expand=True, padx=1, pady=1)

        tk.Label(frame, text=f"⬢ {name}", font=('Courier New', 9, 'bold'),
                bg=self.colors['panel_dark'], fg=self.colors['glow_dim']).pack(side=tk.LEFT, padx=10, pady=4)

        canvas = tk.Canvas(frame, bg='#050810', height=height, highlightthickness=1, highlightbackground=self.colors['glow_dim'])
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=10, pady=4)
        canvas.color = color
        canvas.data = deque(maxlen=150)
        return canvas

    def make_stat_label(self, parent, label_text, value_text, column):
        frame = tk.Frame(parent, bg=self.colors['panel_dark'])
        frame.grid(row=0, column=column, padx=8, pady=5, sticky='w')

        tk.Label(frame, text=label_text, font=('Courier New', 9),
                bg=self.colors['panel_dark'], fg=self.colors['glow_dim']).pack(side=tk.LEFT)

        val_label = tk.Label(frame, text=value_text, font=('Courier New', 9, 'bold'),
                            bg=self.colors['panel_dark'], fg=self.colors['accent'])
        val_label.pack(side=tk.LEFT, padx=(5, 0))
        return val_label

    def make_assist_indicator(self, parent, assist_name, column):
        frame = tk.Frame(parent, bg=self.colors['panel_dark'])
        frame.grid(row=0, column=column, padx=3, pady=5)


        outer = tk.Frame(frame, bg='#333333', relief=tk.FLAT, bd=0)
        outer.pack()


        indicator = tk.Label(outer, text=assist_name, font=('Courier New', 9, 'bold'),
                           bg='#0d1520', fg='#333333',
                           padx=8, pady=5)
        indicator.pack(padx=2, pady=2)

        return indicator

    def make_value(self, parent, label, unit, color):

        outer = tk.Frame(parent, bg=self.colors['glow'], relief=tk.FLAT, bd=0)
        outer.pack(fill=tk.X, padx=15, pady=6)

        frame = tk.Frame(outer, bg=self.colors['panel_dark'])
        frame.pack(fill=tk.BOTH, padx=2, pady=2)

        tk.Label(frame, text=f"⬢ {label}", font=('Courier New', 9, 'bold'),
                bg=self.colors['panel_dark'], fg=self.colors['glow_dim']).pack(pady=(10, 0))

        val = tk.Label(frame, text=f"0 {unit}", font=('Courier New', 26, 'bold'),
                      bg=self.colors['panel_dark'], fg=color)
        val.pack(pady=(3, 10))
        val.unit = unit
        return val

    def draw_graph(self, canvas, value):
        canvas.data.append(float(value))
        canvas.delete("all")

        if len(canvas.data) < 2:
            return

        canvas.update_idletasks()
        w = canvas.winfo_width()
        h = canvas.winfo_height()

        if w < 20 or h < 20:
            return

        data = list(canvas.data)
        max_v = max(data) if max(data) > 0.01 else 1
        min_v = min(data)

        points = []
        for i, v in enumerate(data):
            x = (i / (len(data) - 1)) * (w - 6) + 3
            if max_v - min_v > 0.001:
                y = h - ((v - min_v) / (max_v - min_v)) * (h - 12) - 6
            else:
                y = h / 2
            points.extend([x, y])

        if len(points) >= 4:
            canvas.create_line(points, fill=canvas.color, width=2, smooth=True)

    def update_state(self, state, conf):
        self.state_label.configure(text=state.upper().replace('_', ' '),
                                   bg=self.colors.get(state, self.colors['panel_dark']),
                                   fg='#FFFFFF')
        self.conf_label.configure(text=f"{int(conf*100)}%")

    def update_debug(self, history, consecutive, in_window):

        recent = list(history)[-10:] if len(history) > 0 else []


        display_map = {
            'Normal': 'N',
            'Alert': 'A',
            'Drowsy': 'D',
            'Fatigued': 'F',
            'Severely_Fatigued': 'SF'
        }

        history_str = ' '.join([display_map.get(s, '?') for s in recent])

        debug_text = f"Last 10: {history_str}\n"
        debug_text += f"Consecutive: {consecutive}\n"
        debug_text += f"Severe in window: {in_window}/20 ({int(in_window/20*100)}%)"

        self.debug_label.configure(text=debug_text)

    def update_assists(self, data):

        esc_active = data.get('esc', 0) > 0
        if esc_active:
            self.esc_indicator.configure(bg='#FFB800', fg='#000000')
            self.esc_indicator.master.configure(bg='#FFB800')
        else:
            self.esc_indicator.configure(bg='#0d1520', fg='#333333')
            self.esc_indicator.master.configure(bg='#333333')


        tcs_active = data.get('tcs', 0) > 0
        if tcs_active:
            self.tcs_indicator.configure(bg='#FFB800', fg='#000000')
            self.tcs_indicator.master.configure(bg='#FFB800')
        else:
            self.tcs_indicator.configure(bg='#0d1520', fg='#333333')
            self.tcs_indicator.master.configure(bg='#333333')


        abs_active = data.get('abs', 0) > 0
        if abs_active:
            self.abs_indicator.configure(bg='#FF0844', fg='#FFFFFF')
            self.abs_indicator.master.configure(bg='#FF0844')
        else:
            self.abs_indicator.configure(bg='#0d1520', fg='#333333')
            self.abs_indicator.master.configure(bg='#333333')


        left_signal = data.get('signal_left', 0)
        if left_signal > 0:
            self.left_signal_indicator.configure(bg='#00FF00', fg='#000000')
            self.left_signal_indicator.master.configure(bg='#00FF00')
        else:
            self.left_signal_indicator.configure(bg='#0d1520', fg='#333333')
            self.left_signal_indicator.master.configure(bg='#333333')


        right_signal = data.get('signal_right', 0)
        if right_signal > 0:
            self.right_signal_indicator.configure(bg='#00FF00', fg='#000000')
            self.right_signal_indicator.master.configure(bg='#00FF00')
        else:
            self.right_signal_indicator.configure(bg='#0d1520', fg='#333333')
            self.right_signal_indicator.master.configure(bg='#333333')

    def update_fatigue_timeline(self, state):

        self.fatigue_history.append(state)


        self.fatigue_canvas.delete("all")


        canvas_width = self.fatigue_canvas.winfo_width()
        if canvas_width <= 1:
            canvas_width = 800
        canvas_height = 100


        for i in range(0, canvas_height, 30):
            self.fatigue_canvas.create_line(0, i, canvas_width, i, fill='#1a2332', width=1)


        num_points = len(self.fatigue_history)
        if num_points < 2:
            return


        point_width = max(2, canvas_width / 200)


        state_map = {
            'Normal': canvas_height - 20,
            'Alert': canvas_height - 40,
            'Drowsy': canvas_height - 60,
            'Fatigued': canvas_height - 80,
            'Severely_Fatigued': canvas_height - 100
        }


        points = []
        for i, state in enumerate(self.fatigue_history):
            x = canvas_width - (num_points - i) * point_width
            y = state_map.get(state, canvas_height - 20)
            points.append((x, y))


        if len(points) > 1:
            for i in range(len(points) - 1):
                state = self.fatigue_history[i]
                color = self.colors.get(state, self.colors['Normal'])
                x1, y1 = points[i]
                x2, y2 = points[i+1]


                self.fatigue_canvas.create_polygon(
                    x1, canvas_height,
                    x1, y1,
                    x2, y2,
                    x2, canvas_height,
                    fill=color, outline='', stipple='gray25'
                )


        for i in range(len(points) - 1):
            state = self.fatigue_history[i]
            color = self.colors.get(state, self.colors['Normal'])
            x1, y1 = points[i]
            x2, y2 = points[i+1]
            self.fatigue_canvas.create_line(x1, y1, x2, y2, fill=color, width=2, smooth=True)


        if points:
            x, y = points[-1]
            current_state = self.fatigue_history[-1]
            current_color = self.colors.get(current_state, self.colors['Normal'])
            self.fatigue_canvas.create_oval(x-4, y-4, x+4, y+4, fill=current_color, outline='white', width=2)


        self.fatigue_canvas.create_text(10, canvas_height - 5, text="← Past", fill='#0088aa',
                                       font=('Courier New', 8), anchor='w')
        self.fatigue_canvas.create_text(canvas_width - 10, canvas_height - 5, text="Now →",
                                       fill='#00FFD1', font=('Courier New', 8, 'bold'), anchor='e')

    def update_telemetry(self, data):

        speed_kmh = data['Speed'] * 2.237

        self.speed_val.configure(text=f"{speed_kmh:.1f} {self.speed_val.unit}")
        self.rpm_val.configure(text=f"{int(data['RPM'])} {self.rpm_val.unit}")
        self.throttle_val.configure(text=f"{int(data['Throttle']*100)} {self.throttle_val.unit}")
        self.brake_val.configure(text=f"{int(data['Brake']*100)} {self.brake_val.unit}")
        self.steer_val.configure(text=f"{data['Steering']:.1f} {self.steer_val.unit}")
        self.gforce_val.configure(text=f"{data.get('AccelX', 0):.2f} {self.gforce_val.unit}")

        self.draw_graph(self.speed, speed_kmh)
        self.draw_graph(self.throttle, data['Throttle'])
        self.draw_graph(self.brake, data['Brake'])
        self.draw_graph(self.steering, abs(data['Steering']) / 100)
        self.draw_graph(self.rpm, data['RPM'] / 100)
        self.draw_graph(self.gforce, abs(data.get('AccelX', 0)))

    def blink_recording_indicator(self):
        if not hasattr(self, 'rec_label') or not self.test_recording:
            return

        try:
            if self.rec_blink_state:
                self.rec_label.configure(fg='#004d2a')
            else:
                self.rec_label.configure(fg='#FF0000')
            self.rec_blink_state = not self.rec_blink_state
            self.root.after(800, self.blink_recording_indicator)
        except:
            pass

    def show_warning(self, show):
        if show:
            if not self.warning_box.winfo_ismapped():
                self.warning_box.pack(pady=20, padx=15, fill=tk.X)
        else:
            if self.warning_box.winfo_ismapped():
                self.warning_box.pack_forget()

    def flash_warning(self):
        if self.warning_box.winfo_ismapped():
            self.flash_state = not self.flash_state
            if self.flash_state:
                self.warning_box.configure(bg=self.colors['Severely_Fatigued'], fg='#FFFFFF')
            else:
                self.warning_box.configure(bg='#990000', fg='#FFFFFF')

    def start_hologram_effects(self):

        self.init_hexagon_grid()
        self.init_particles()


        self.animate_hexagons()
        self.animate_particles()
        self.animate_scanline()
        self.animate_warning_pulse()

    def init_hexagon_grid(self):
        w = 1600
        h = 950
        hex_size = 80

        for y in range(0, h + hex_size * 2, int(hex_size * 2)):
            offset = hex_size if (y // int(hex_size * 2)) % 2 else 0
            for x in range(-hex_size, w + hex_size * 2, hex_size * 2):
                self.hexagons.append({
                    'x': x + offset,
                    'y': y,
                    'speed': random.uniform(0.3, 0.8),
                    'opacity': random.randint(5, 15),
                    'rotation': random.uniform(0, math.pi * 2),
                    'rotation_speed': random.uniform(-0.02, 0.02)
                })

    def init_particles(self):
        for _ in range(15):
            self.particles.append({
                'x': random.randint(0, 1600),
                'y': random.randint(0, 950),
                'vx': random.uniform(-0.5, 0.5),
                'vy': random.uniform(-0.5, 0.5),
                'size': random.randint(2, 3),
                'opacity': random.randint(30, 60),
                'pulse': random.uniform(0, math.pi * 2)
            })

    def init_matrix_rain(self):
        for _ in range(12):
            self.matrix_rain.append({
                'x': random.randint(0, 1600),
                'y': random.randint(-950, 0),
                'speed': random.uniform(3, 8),
                'length': random.randint(8, 15),
                'chars': ''.join(random.choice('0123456789ABCDEF⬡⬢◢◣▼▲⬡') for _ in range(20))
            })

    def init_laser_beams(self):
        for i in range(2):
            self.laser_beams.append({
                'angle': i * math.pi,
                'speed': random.uniform(0.01, 0.03),
                'length': random.randint(200, 400),
                'color_shift': random.uniform(0, math.pi * 2)
            })

    def init_energy_rings(self):
        for _ in range(3):
            self.energy_rings.append({
                'x': random.randint(200, 1400),
                'y': random.randint(200, 750),
                'radius': random.randint(10, 50),
                'max_radius': random.randint(200, 400),
                'speed': random.uniform(2, 5),
                'opacity': 100
            })

    def init_data_streams(self):
        for _ in range(8):
            self.data_streams.append({
                'x': random.randint(0, 1600),
                'y': random.randint(-100, 950),
                'speed': random.uniform(2, 5),
                'opacity': random.randint(60, 120),
                'segments': random.randint(5, 10)
            })

    def init_warp_lines(self):
        for _ in range(20):
            self.warp_speed_lines.append({
                'angle': random.uniform(0, math.pi * 2),
                'distance': random.randint(50, 800),
                'speed': random.uniform(3, 8),
                'length': random.randint(20, 60)
            })

    def draw_hexagon(self, x, y, size, opacity):
        color = f"#{opacity:02x}{opacity + 100:02x}{opacity + 100:02x}"
        points = []
        for i in range(6):
            angle = math.pi / 3 * i
            px = x + size * math.cos(angle)
            py = y + size * math.sin(angle)
            points.extend([px, py])
        return self.bg_canvas.create_polygon(points, outline=color, fill='', width=1)

    def animate_hexagons(self):
        try:

            self.bg_canvas.delete('hexagon')


            for hex in self.hexagons:
                hex['y'] += hex['speed']
                if hex['y'] > 1000:
                    hex['y'] = -50

                opacity = int(hex['opacity'])
                self.draw_hexagon(hex['x'], hex['y'], 20, opacity)
                self.bg_canvas.itemconfig(self.bg_canvas.find_all()[-1], tags='hexagon')

            self.root.after(150, self.animate_hexagons)
        except:
            pass

    def animate_particles(self):
        try:
            self.bg_canvas.delete('particle')

            for p in self.particles:
                p['x'] += p['vx']
                p['y'] += p['vy']
                p['pulse'] += 0.1


                if p['x'] < 0: p['x'] = 1600
                if p['x'] > 1600: p['x'] = 0
                if p['y'] < 0: p['y'] = 950
                if p['y'] > 950: p['y'] = 0



                pulse_factor = 0.7 + 0.3 * math.sin(p['pulse'])
                opacity = int(p['opacity'] * pulse_factor)


                color = f"#{opacity:02x}{opacity + 80:02x}{opacity + 80:02x}"
                self.bg_canvas.create_oval(
                    p['x'], p['y'], p['x'] + p['size'], p['y'] + p['size'],
                    fill=color, outline='', tags='particle'
                )

            self.root.after(100, self.animate_particles)
        except:
            pass

    def animate_scanline(self):
        try:

            self.bg_canvas.delete('scanline')


            self.scanline_y += 3
            if self.scanline_y > 950:
                self.scanline_y = 0


            for i in range(2):
                y = self.scanline_y + i * 3
                opacity = 30 - i * 15
                color = f"#{opacity:02x}{opacity + 80:02x}{opacity + 120:02x}"
                self.bg_canvas.create_line(
                    0, y, 1600, y, fill=color, width=1, tags='scanline'
                )

            self.root.after(100, self.animate_scanline)
        except:
            pass

    def animate_panel_flicker(self):
        try:

            if random.random() < 0.05:


                pass

            self.root.after(100, self.animate_panel_flicker)
        except:
            pass

    def animate_warning_pulse(self):
        try:
            self.hologram_pulse = (self.hologram_pulse + 0.1) % (2 * math.pi)
            pulse_val = int(128 + 127 * math.sin(self.hologram_pulse))


            if hasattr(self, 'warning_box') and self.warning_box.winfo_ismapped():
                if self.flash_state:
                    glow_color = f"#{pulse_val:02x}0844"
                    self.warning_box.configure(highlightbackground=glow_color)

            self.root.after(50, self.animate_warning_pulse)
        except:
            pass

    def animate_matrix_rain(self):
        try:
            self.bg_canvas.delete('matrix')

            for drop in self.matrix_rain:

                drop['y'] += drop['speed']


                if drop['y'] > 950:
                    drop['y'] = -50
                    drop['x'] = random.randint(0, 1600)


                for i, char in enumerate(drop['chars'][:drop['length']]):
                    char_y = drop['y'] - i * 15
                    if 0 <= char_y <= 950:

                        brightness = int(255 * (1 - i / drop['length']))
                        color = f"#{0:02x}{brightness:02x}{0:02x}"

                        self.bg_canvas.create_text(
                            drop['x'], char_y,
                            text=char,
                            fill=color,
                            font=('Courier New', 10, 'bold'),
                            tags='matrix'
                        )

            self.root.after(60, self.animate_matrix_rain)
        except:
            pass

    def animate_laser_beams(self):
        try:
            self.bg_canvas.delete('laser')

            for beam in self.laser_beams:
                beam['angle'] += beam['speed']


                center_x, center_y = 800, 475
                end_x = center_x + 1200 * math.cos(beam['angle'])
                end_y = center_y + 1200 * math.sin(beam['angle'])


                self.bg_canvas.create_line(
                    center_x, center_y, end_x, end_y,
                    fill='#4040FF80',
                    width=2,
                    tags='laser'
                )

            self.root.after(60, self.animate_laser_beams)
        except:
            pass

    def animate_energy_rings(self):
        try:
            self.bg_canvas.delete('energy_ring')

            for ring in self.energy_rings:
                ring['radius'] += ring['speed']
                ring['opacity'] = max(0, ring['opacity'] - 2)


                if ring['radius'] > 600 or ring['opacity'] <= 0:
                    ring['radius'] = 20
                    ring['opacity'] = 100
                    ring['x'] = random.randint(200, 1400)
                    ring['y'] = random.randint(100, 850)


                if ring['opacity'] > 0:
                    alpha = int(ring['opacity'])
                    color = f"#{0:02x}{alpha:02x}{alpha + 100:02x}"
                    self.bg_canvas.create_oval(
                        ring['x'] - ring['radius'], ring['y'] - ring['radius'],
                        ring['x'] + ring['radius'], ring['y'] + ring['radius'],
                        outline=color,
                        width=2,
                        tags='energy_ring'
                    )

            self.root.after(50, self.animate_energy_rings)
        except:
            pass

    def animate_data_streams(self):
        try:
            self.bg_canvas.delete('data_stream')

            for stream in self.data_streams:
                stream['y'] += stream['speed']


                if stream['y'] > 950:
                    stream['y'] = -100


                for i in range(stream['segments']):
                    seg_y = stream['y'] - i * 20
                    if 0 <= seg_y <= 950:

                        pulse = 0.5 + 0.5 * math.sin(seg_y * 0.1)
                        opacity = int(stream['opacity'] * pulse)


                        hue = (seg_y + stream['x']) % 360
                        if hue < 120:
                            color = f"#{opacity:02x}{opacity + 50:02x}{255:02x}"
                        elif hue < 240:
                            color = f"#{255:02x}{opacity:02x}{opacity + 50:02x}"
                        else:
                            color = f"#{opacity + 50:02x}{255:02x}{opacity:02x}"

                        self.bg_canvas.create_rectangle(
                            stream['x'] - 2, seg_y - 2,
                            stream['x'] + 2, seg_y + 18,
                            fill=color,
                            outline='',
                            tags='data_stream'
                        )

            self.root.after(60, self.animate_data_streams)
        except:
            pass

    def animate_warp_speed(self):
        try:
            self.bg_canvas.delete('warp')

            center_x, center_y = 800, 475

            for line in self.warp_speed_lines:

                line['distance'] += line['speed']
                line['length'] += 2


                if line['distance'] > 1200:
                    line['distance'] = 50
                    line['length'] = 10
                    line['angle'] = random.uniform(0, math.pi * 2)


                start_x = center_x + line['distance'] * math.cos(line['angle'])
                start_y = center_y + line['distance'] * math.sin(line['angle'])
                end_x = center_x + (line['distance'] - line['length']) * math.cos(line['angle'])
                end_y = center_y + (line['distance'] - line['length']) * math.sin(line['angle'])


                brightness = int(255 * (1 - line['distance'] / 1200))
                color = f"#{brightness:02x}{brightness:02x}{255:02x}"

                self.bg_canvas.create_line(
                    start_x, start_y, end_x, end_y,
                    fill=color,
                    width=2,
                    tags='warp'
                )

            self.root.after(50, self.animate_warp_speed)
        except:
            pass

    def animate_glitch_effect(self):
        try:
            self.bg_canvas.delete('glitch')


            if random.random() < 0.05:

                for _ in range(random.randint(1, 5)):
                    x = random.randint(0, 1500)
                    y = random.randint(0, 900)
                    w = random.randint(20, 200)
                    h = random.randint(2, 20)


                    colors = ['#FF000050', '#00FF0050', '#0000FF50', '#FFFF0050']
                    color = random.choice(colors)

                    self.bg_canvas.create_rectangle(
                        x, y, x + w, y + h,
                        fill=color,
                        outline='',
                        tags='glitch'
                    )

            self.root.after(100, self.animate_glitch_effect)
        except:
            pass

    def animate_rainbow_border(self):
        try:
            self.glitch_timer += 0.1


            r = int(127 + 127 * math.sin(self.glitch_timer))
            g = int(127 + 127 * math.sin(self.glitch_timer + 2 * math.pi / 3))
            b = int(127 + 127 * math.sin(self.glitch_timer + 4 * math.pi / 3))
            rainbow_color = f"#{r:02x}{g:02x}{b:02x}"


            if hasattr(self, 'left_panel'):
                self.left_panel.configure(highlightbackground=rainbow_color)
            if hasattr(self, 'center_panel'):
                self.center_panel.configure(highlightbackground=rainbow_color)
            if hasattr(self, 'right_panel'):
                self.right_panel.configure(highlightbackground=rainbow_color)

            self.root.after(80, self.animate_rainbow_border)
        except:
            pass

    def animate_rotating_radar(self):
        try:
            self.bg_canvas.delete('radar')

            self.hologram_pulse += 0.05


            center_x, center_y = 800, 100
            radius = 60


            for r in range(20, radius, 15):
                self.bg_canvas.create_oval(
                    center_x - r, center_y - r,
                    center_x + r, center_y + r,
                    outline='#00FFD130',
                    width=1,
                    tags='radar'
                )


            sweep_x = center_x + radius * math.cos(self.hologram_pulse * 2)
            sweep_y = center_y + radius * math.sin(self.hologram_pulse * 2)


            for i in range(10):
                angle = self.hologram_pulse * 2 - i * 0.1
                fade_x = center_x + radius * math.cos(angle)
                fade_y = center_y + radius * math.sin(angle)
                opacity = int(255 * (1 - i / 10))

                self.bg_canvas.create_line(
                    center_x, center_y, fade_x, fade_y,
                    fill=f"#{0:02x}{opacity:02x}{opacity:02x}",
                    width=2,
                    tags='radar'
                )


            if random.random() < 0.1:
                blip_angle = random.uniform(0, math.pi * 2)
                blip_dist = random.randint(10, radius - 5)
                blip_x = center_x + blip_dist * math.cos(blip_angle)
                blip_y = center_y + blip_dist * math.sin(blip_angle)

                self.bg_canvas.create_oval(
                    blip_x - 3, blip_y - 3,
                    blip_x + 3, blip_y + 3,
                    fill='#00FFD1',
                    outline='',
                    tags='radar'
                )

            self.root.after(60, self.animate_rotating_radar)
        except:
            pass

    def end_session(self):
        self.session_ended = True
        self.root.quit()

    def show_about(self):
        about_window = tk.Toplevel(self.root)
        about_window.title("About DriveAware")
        about_window.geometry("500x600")
        about_window.configure(bg=self.colors['panel_dark'])
        

        about_window.transient(self.root)
        about_window.grab_set()
        

        title_frame = tk.Frame(about_window, bg=self.colors['panel'], relief=tk.FLAT, bd=0,
                              highlightbackground=self.colors['glow'], highlightthickness=2)
        title_frame.pack(fill=tk.X)
        
        tk.Label(
            title_frame,
            text="⬡ ABOUT DRIVEAWARE ⬡",
            font=('Courier New', 18, 'bold'),
            bg=self.colors['panel'],
            fg=self.colors['accent'],
            pady=15
        ).pack()
        

        canvas_frame = tk.Frame(about_window, bg=self.colors['panel_dark'])
        canvas_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        

        canvas = tk.Canvas(canvas_frame, bg=self.colors['panel_dark'], highlightthickness=0)
        scrollbar = tk.Scrollbar(canvas_frame, orient=tk.VERTICAL, command=canvas.yview)
        scrollable_frame = tk.Frame(canvas, bg=self.colors['panel_dark'])
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        

        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        canvas.bind_all("<MouseWheel>", _on_mousewheel)
        

        about_text = tk.Label(
            scrollable_frame,
            text="""DriveAware: AI Fatigue Detection System

Version: 2025-2026 GARSEF Science Fair Project

Overview:
Drowsy driving causes over 100,000 crashes each year, yet current prevention solutions remain limited. Some vehicles rely on basic, time-based reminders that lack accuracy, while others use invasive in-cabin cameras that continuously monitor drivers, raising privacy concerns. This project demonstrates that vehicle telemetry data alone can be used to accurately detect driver fatigue using machine learning, offering a privacy-focused alternative to camera-based systems.

The primary objective was to design and train a machine learning model capable of classifying a driver as fatigued or alert based solely on driving behavior and issuing timely warnings to reduce accident risk. Using the BeamNG.drive vehicle physics engine, we collected over 15 driving sessions totaling approximately two hours across highway, city, and rural routes. Telemetry data captured multiple targeted behaviors, including steering variability, throttle and brake usage, and driver assist activations such as ABS, ESC, and TCS.

From this data, engineered features were used to train a Random Forest classifier with an 80/20 training split and standardized normalization. The trained model achieved 99.93% classification accuracy. Feature importance analysis revealed that steering correction frequency and speed consistency were the strongest predictors of fatigue, while throttle stability proved more indicative than absolute vehicle position.

The system processes real-time telemetry data in 30-second windows, enabling live warnings to be issued before fatigue leads to dangerous driving behavior. These results confirm that accurate, privacy-respecting fatigue detection can be achieved using sensors already present in modern vehicles, requiring no additional hardware and allowing deployment through software updates alone.

Future work will focus on implementing multi-level fatigue classification (mild, moderate, severe) and expanding testing across additional driving conditions to improve real-world reliability.

""",
            font=('Courier New', 10),
            bg=self.colors['panel_dark'],
            fg=self.colors['accent'],
            justify=tk.LEFT,
            wraplength=400
        )
        about_text.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)
        

        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        

        close_btn_frame = tk.Frame(about_window, bg=self.colors['glow'], relief=tk.FLAT, bd=0)
        close_btn_frame.pack(padx=20, pady=10, fill=tk.X)
        
        tk.Button(
            close_btn_frame,
            text="⬢ CLOSE ⬢",
            font=('Courier New', 12, 'bold'),
            bg=self.colors['accent_bright'],
            fg='skyblue',
            activebackground='#0088cc',
            activeforeground='white',
            relief=tk.FLAT,
            padx=20,
            pady=10,
            command=about_window.destroy
        ).pack(padx=2, pady=2, fill=tk.BOTH)

    def show_simulation_controls(self):
        if self.sim_control_window is not None:
            try:
                self.sim_control_window.lift()
                return
            except:
                pass

        sim_window = tk.Toplevel(self.root)
        self.sim_control_window = sim_window
        sim_window.title("Simulation Controls")
        sim_window.geometry("450x550")
        sim_window.configure(bg=self.colors['panel_dark'])


        sim_window.attributes('-topmost', True)


        title_frame = tk.Frame(sim_window, bg='#FF6B00', relief=tk.FLAT, bd=0,
                              highlightbackground=self.colors['glow'], highlightthickness=2)
        title_frame.pack(fill=tk.X)

        tk.Label(
            title_frame,
            text="⚠ SIMULATION MODE ⚠",
            font=('Courier New', 18, 'bold'),
            bg='#FF6B00',
            fg='white',
            pady=15
        ).pack()


        warning_frame = tk.Frame(sim_window, bg=self.colors['panel'], relief=tk.FLAT, bd=0,
                                highlightbackground='#FF6B00', highlightthickness=2)
        warning_frame.pack(fill=tk.X, padx=15, pady=15)

        tk.Label(
            warning_frame,
            text="⬢ SYNTHETIC DATA MODE ⬢\n\nThis is NOT real driving data.\nAll telemetry is computer-generated\nfor testing purposes only.",
            font=('Courier New', 11, 'bold'),
            bg=self.colors['panel'],
            fg='#FF6B00',
            justify=tk.CENTER,
            pady=20
        ).pack()


        control_frame = tk.Frame(sim_window, bg=self.colors['panel_dark'])
        control_frame.pack(fill=tk.BOTH, expand=True, padx=15, pady=10)

        tk.Label(
            control_frame,
            text="⬡ SELECT FATIGUE LEVEL ⬡",
            font=('Courier New', 14, 'bold'),
            bg=self.colors['panel_dark'],
            fg=self.colors['accent']
        ).pack(pady=(10, 20))


        levels = [
            ("Normal", 0, self.colors['Normal']),
            ("Alert", 1, self.colors['Alert']),
            ("Drowsy", 2, self.colors['Drowsy']),
            ("Fatigued", 3, self.colors['Fatigued']),
            ("Severely Fatigued", 4, self.colors['Severely_Fatigued'])
        ]

        for label, level, color in levels:
            btn_outer = tk.Frame(control_frame, bg=color, relief=tk.FLAT, bd=0)
            btn_outer.pack(pady=8, padx=20, fill=tk.X)

            btn = tk.Button(
                btn_outer,
                text=f"⬢ {label.upper()} ⬢",
                font=('Courier New', 13, 'bold'),
                bg=self.colors['panel'],
                fg=color,
                activebackground=color,
                activeforeground='white',
                relief=tk.FLAT,
                padx=20,
                pady=12,
                cursor='hand2',
                command=lambda l=level: self.set_simulation_level(l)
            )
            btn.pack(padx=2, pady=2, fill=tk.BOTH)


        self.sim_level_label = tk.Label(
            control_frame,
            text="Current: Auto-progressing",
            font=('Courier New', 10),
            bg=self.colors['panel_dark'],
            fg=self.colors['glow_dim']
        )
        self.sim_level_label.pack(pady=15)


        reset_outer = tk.Frame(control_frame, bg=self.colors['glow'], relief=tk.FLAT, bd=0)
        reset_outer.pack(pady=5, padx=40, fill=tk.X)

        reset_btn = tk.Button(
            reset_outer,
            text="⬢ RESET TO AUTO ⬢",
            font=('Courier New', 11, 'bold'),
            bg=self.colors['accent_bright'],
            fg='white',
            activebackground=self.colors['glow'],
            activeforeground=self.colors['panel_dark'],
            relief=tk.FLAT,
            padx=15,
            pady=8,
            cursor='hand2',
            command=lambda: self.set_simulation_level(None)
        )
        reset_btn.pack(padx=2, pady=2, fill=tk.BOTH)


        close_btn_outer = tk.Frame(sim_window, bg=self.colors['glow'], relief=tk.FLAT, bd=0)
        close_btn_outer.pack(pady=15, padx=20, side=tk.BOTTOM, fill=tk.X)

        close_btn = tk.Button(
            close_btn_outer,
            text="⬢ MINIMIZE ⬢",
            font=('Courier New', 11, 'bold'),
            bg=self.colors['accent_bright'],
            fg='skyblue',
            activebackground='#0088cc',
            activeforeground='white',
            relief=tk.FLAT,
            padx=20,
            pady=8,
            cursor='hand2',
            command=sim_window.iconify
        )
        close_btn.pack(padx=2, pady=2, fill=tk.BOTH)

    def set_simulation_level(self, level):

        if not hasattr(self, 'sim_fatigue_override'):
            self.sim_fatigue_override = None

        self.sim_fatigue_override = level

        if level is None:
            self.sim_level_label.configure(text="Current: Auto-progressing")
        else:
            level_names = ["Normal", "Alert", "Drowsy", "Fatigued", "Severely Fatigued"]
            self.sim_level_label.configure(text=f"Current: {level_names[level]} (LOCKED)")

    def run(self):
        self.session_ended = False
        self.root.mainloop()


def connect():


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
        raise FileNotFoundError(f"BeamNG home not found at {BNG_HOME}")

    BNG_HOST = os.environ.get("BNG_HOST", "localhost")
    explicit_port = os.environ.get("BNG_PORT")
    PORT_CANDIDATES = [int(explicit_port)] if explicit_port else [64256, 64257]

    def try_open():
        for port in PORT_CANDIDATES:
            print(f"Trying BeamNG at {BNG_HOME} host={BNG_HOST} port={port}")
            beamng = BeamNGpy(BNG_HOST, port, home=str(BNG_HOME))
            for attempt in range(15):
                try:
                    beamng.open(launch=True)
                    return beamng
                except ConnectionRefusedError:
                    if attempt == 14:
                        break
                    time.sleep(2.0)
        raise ConnectionRefusedError("Could not connect to BeamNG")

    beamng = try_open()

    print("Waiting for BeamNG to initialize...")
    time.sleep(10)

    scenario = Scenario('west_coast_usa', 'telemetry_live')
    vehicle = Vehicle('ego_vehicle', model='etk800', licence='Scifair')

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

    deadline = time.time() + 60
    while True:
        try:
            vehicle.poll_sensors()
            break
        except Exception:
            if time.time() > deadline:
                raise RuntimeError("Vehicle sensors not ready")
            time.sleep(0.5)

    print("Connected successfully!")
    return beamng, vehicle


def main():
    print("\n" + "="*60)
    print("AI FATIGUE DETECTION SYSTEM")
    print("="*60)

    model_path = project_root / "MODELS" / "MANUAL_LABEL" / "fatigue_model.pkl"
    scaler_path = project_root / "MODELS" / "MANUAL_LABEL" / "scaler.pkl"
    accuracy_path = project_root / "MODELS" / "MANUAL_LABEL" / "model_accuracy.txt"

    if not model_path.exists():
        messagebox.showerror("Error", "Model not found!\n\nRun:\ncd MODELS\\MANUAL_LABEL\npy train_model.py")
        return

    model = joblib.load(str(model_path))
    scaler = joblib.load(str(scaler_path))
    print("Model loaded")


    model_accuracy = None
    if accuracy_path.exists():
        try:
            with open(accuracy_path, 'r') as f:
                model_accuracy = float(f.read().strip())
                print(f"Model accuracy: {model_accuracy:.4f}")
        except:
            pass


    root = tk.Tk()
    gui_ref = {'gui': None, 'mode': None}

    def on_mode_selected(mode):
        gui_ref['mode'] = mode
        SIMULATION_MODE = (mode == 'simulation')
        TEST_RECORDING_MODE = (mode == 'test_recording')

        if SIMULATION_MODE:
            print("\n⚠ SIMULATION MODE SELECTED - Using synthetic data")
            print("No BeamNG connection required\n")
        elif TEST_RECORDING_MODE:
            print("\n📊 TEST RECORDING MODE SELECTED - Live mode with full data logging")
            print("BeamNG connection + CSV recording enabled\n")
        else:
            print("\n🚗 LIVE MODE SELECTED - Preparing BeamNG connection\n")


        gui_ref['gui'] = GUI(root, simulation_mode=SIMULATION_MODE, test_recording=TEST_RECORDING_MODE)
        if SIMULATION_MODE:
            gui_ref['gui'].alert.configure(text="⬡ SIMULATION MODE - NO BEAMNG REQUIRED ⬡", fg=gui_ref['gui'].colors['Alert'])
        elif TEST_RECORDING_MODE:
            gui_ref['gui'].alert.configure(text="⬡ LAUNCHING BEAMNG.DRIVE + RECORDING... (30-40 SECONDS) ⬡", fg='#00FF88')
        else:
            gui_ref['gui'].alert.configure(text="⬡ LAUNCHING BEAMNG.DRIVE... (30-40 SECONDS) ⬡", fg=gui_ref['gui'].colors['Drowsy'])

    WelcomeScreen(root, on_mode_selected)


    while gui_ref['gui'] is None:
        root.update()
        time.sleep(0.01)

    gui = gui_ref['gui']
    SIMULATION_MODE = (gui_ref['mode'] == 'simulation')
    TEST_RECORDING_MODE = (gui_ref['mode'] == 'test_recording')


    bng = None
    vehicle = None

    connection_status = {'connected': SIMULATION_MODE, 'error': None}

    if not SIMULATION_MODE:
        def connect_thread():
            nonlocal bng, vehicle
            try:
                bng, vehicle = connect()
                print("\nCONNECTED!\n")
                connection_status['connected'] = True
            except Exception as e:
                connection_status['error'] = str(e)
                print(f"\nError: {e}")
                import traceback
                traceback.print_exc()

        threading.Thread(target=connect_thread, daemon=True).start()
    else:
        print("Skipping BeamNG connection - simulation mode active")


    def check_connection():
        if connection_status['connected']:
            if SIMULATION_MODE:
                gui.alert.configure(text="⬡ SIMULATION ACTIVE - SYNTHETIC DATA MODE ⬡", fg=gui.colors['Alert'])
                print("GUI: Simulation mode active")
            elif TEST_RECORDING_MODE:
                gui.alert.configure(text="⬢ RECORDING ACTIVE - ALL DATA BEING LOGGED ⬢", fg='#00FF88')
                print("GUI: Test recording mode active - logging all data")
            else:
                gui.alert.configure(text="⬡ CONNECTED - DETECTION SYSTEM ONLINE ⬡", fg=gui.colors['Normal'])
                print("GUI: Connection confirmed, starting detection")
        elif connection_status['error']:
            error_msg = f"⬢ CONNECTION FAILED: {connection_status['error'][:40]} ⬢"
            gui.alert.configure(text=error_msg, fg='#ff6b6b')
            gui.state_label.configure(text="CONNECTION FAILED", bg='#ff6b6b')
            print(f"GUI: Connection failed - {connection_status['error']}")
        else:

            gui.root.after(1000, check_connection)

    gui.root.after(1000, check_connection)

    extractor = FeatureExtractor(window_size=50)
    count = 0


    fatigue_history = deque(maxlen=20)
    severe_consecutive = 0
    severe_count_in_window = 0


    speed_history = deque(maxlen=300)
    max_speed = 0
    start_time = time.time()
    last_pos = None
    total_distance = 0
    hard_brake_count = 0
    last_brake = 0
    last_speed = 0
    steering_variance = deque(maxlen=100)

    latest_data = {}


    csv_file = None
    csv_writer = None
    recording_active = False

    if TEST_RECORDING_MODE:

        recordings_dir = Path(__file__).parent / 'test_recordings'
        recordings_dir.mkdir(exist_ok=True)


        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        csv_filename = recordings_dir / f'test_recording_{timestamp}.csv'
        csv_file = open(csv_filename, 'w', newline='')
        csv_writer = csv.writer(csv_file)


        csv_writer.writerow([
            'Timestamp', 'ElapsedTime', 'PredictionCount',

            'Speed', 'Steering', 'Throttle', 'Brake', 'RPM',
            'PosX', 'PosY', 'AccelX', 'AccelY', 'AccelZ', 'YawRate',
            'ESC', 'TCS', 'ABS', 'SignalLeft', 'SignalRight',

            'Feature_0', 'Feature_1', 'Feature_2', 'Feature_3', 'Feature_4',
            'Feature_5', 'Feature_6', 'Feature_7', 'Feature_8', 'Feature_9',
            'Feature_10', 'Feature_11', 'Feature_12', 'Feature_13', 'Feature_14',
            'Feature_15', 'Feature_16', 'Feature_17', 'Feature_18', 'Feature_19',
            'Feature_20', 'Feature_21', 'Feature_22', 'Feature_23', 'Feature_24',
            'Feature_25', 'Feature_26',

            'PredictedState', 'Confidence',

            'Prob_Normal', 'Prob_Alert', 'Prob_Drowsy', 'Prob_Fatigued', 'Prob_Severely_Fatigued',

            'SevereConsecutive', 'SevereInWindow',

            'AvgSpeed', 'MaxSpeed', 'TotalDistance', 'DriveTime', 'SteeringVariance', 'HardBrakes'
        ])
        csv_file.flush()
        recording_active = True
        print(f"📊 Recording to: {csv_filename}")


    sim_time = 0
    sim_fatigue_level = 0

    def generate_simulation_data():
        nonlocal sim_time, sim_fatigue_level


        if hasattr(gui, 'sim_fatigue_override') and gui.sim_fatigue_override is not None:
            sim_fatigue_level = gui.sim_fatigue_override
        else:

            sim_fatigue_level = min(4, int(sim_time / 60))


        if sim_fatigue_level == 0:
            base_speed = 28 + 2 * math.sin(sim_time * 0.08)
            base_throttle = 0.35 + 0.1 * math.sin(sim_time * 0.12)
        else:
            base_speed = 25 + 5 * math.sin(sim_time * 0.1)
            base_throttle = 0.3 + 0.2 * math.sin(sim_time * 0.15)

        base_rpm = 2000 + 500 * math.sin(sim_time * 0.2)


        if sim_fatigue_level == 0:
            base_steering = 1.5 * math.sin(sim_time * 0.2)
        else:
            base_steering = 5 * math.sin(sim_time * 0.3)


        if sim_fatigue_level >= 1:
            base_steering += random.uniform(-2, 2)
        if sim_fatigue_level >= 2:
            base_steering += random.uniform(-5, 5)
            base_speed += random.uniform(-3, 3)
        if sim_fatigue_level >= 3:
            base_steering += random.uniform(-10, 10)
            base_speed += random.uniform(-5, 5)
        if sim_fatigue_level >= 4:
            base_steering += random.uniform(-20, 20)
            base_speed += random.uniform(-8, 8)


        assist_chance = 0.01 * (sim_fatigue_level + 1)
        esc_active = 1.0 if random.random() < assist_chance else 0.0
        tcs_active = 1.0 if random.random() < assist_chance else 0.0
        abs_active = 1.0 if random.random() < assist_chance * 0.5 else 0.0

        sim_time += 0.1


        steering_noise = random.uniform(-0.3, 0.3) if sim_fatigue_level == 0 else random.uniform(-1, 1)
        speed_noise = random.uniform(-0.5, 0.5) if sim_fatigue_level == 0 else random.uniform(-1, 1)


        brake_chance = 0.01 if sim_fatigue_level == 0 else 0.05

        return {
            'Speed': max(0, base_speed + speed_noise),
            'Steering': base_steering + steering_noise,
            'Throttle': max(0, min(1, base_throttle + random.uniform(-0.1, 0.1))),
            'Brake': random.uniform(0, 0.1) if random.random() < brake_chance else 0,
            'RPM': max(800, base_rpm + random.uniform(-100, 100)),
            'PosX': sim_time * 10,
            'PosY': math.sin(sim_time * 0.1) * 5,
            'AccelX': random.uniform(-0.5, 0.5),
            'AccelY': random.uniform(-0.5, 0.5),
            'AccelZ': random.uniform(-1, 1),
            'YawRate': 0.0,
            'esc': esc_active,
            'tcs': tcs_active,
            'abs': abs_active,
            'signal_left': 0.0,
            'signal_right': 0.0
        }

    def detect():
        nonlocal count, severe_consecutive, severe_count_in_window
        nonlocal max_speed, last_pos, total_distance, hard_brake_count, last_brake, last_speed
        print("Detection thread started")
        while True:
            try:
                if not SIMULATION_MODE and vehicle is None:
                    time.sleep(1)
                    continue

                if count == 0:
                    print("First detection attempt...")


                if SIMULATION_MODE:
                    data = generate_simulation_data()
                else:
                    vehicle.poll_sensors()
                    e = vehicle.sensors['electrics'].data
                    g = vehicle.sensors['gforces'].data
                    s = vehicle.state


                    left_sig = e.get('signal_l', 0) if e.get('signal_l', 0) > 0 else (1 if e.get('left_signal', False) else 0)
                    right_sig = e.get('signal_r', 0) if e.get('signal_r', 0) > 0 else (1 if e.get('right_signal', False) else 0)

                    data = {
                        'Speed': float(e.get('wheelspeed', 0)),
                        'Steering': float(e.get('steering_input', 0) * 100),
                        'Throttle': float(e.get('throttle_input', 0)),
                        'Brake': float(e.get('brake_input', 0)),
                        'RPM': float(e.get('rpm', 0)),
                        'PosX': float(s.get('pos', [0,0,0])[0]),
                        'PosY': float(s.get('pos', [0,0,0])[1]),
                        'AccelX': float(g.get('gx', 0)),
                        'AccelY': float(g.get('gy', 0)),
                        'AccelZ': float(g.get('gz', 0)),
                        'YawRate': 0.0,

                        'esc': float(e.get('esc', 0)),
                        'tcs': float(e.get('tcs', 0)),
                        'abs': float(e.get('abs', 0)),

                        'signal_left': float(left_sig),
                        'signal_right': float(right_sig)
                    }


                speed_kmh = data['Speed'] * 3.6
                speed_history.append(speed_kmh)
                if speed_kmh > max_speed:
                    max_speed = speed_kmh


                current_pos = (data['PosX'], data['PosY'])
                if last_pos is not None:
                    dx = current_pos[0] - last_pos[0]
                    dy = current_pos[1] - last_pos[1]
                    total_distance += (dx**2 + dy**2)**0.5
                last_pos = current_pos


                current_speed = data['Speed']
                speed_drop = last_speed - current_speed if last_speed > 0 else 0


                deceleration = speed_drop / 0.1 if speed_drop > 0 else 0



                if current_speed > 3.0:


                    if (speed_drop > 2.5 and last_speed > 8.0) or (deceleration > 6.0 and last_speed > 5.0):
                        hard_brake_count += 1

                last_brake = data['Brake']
                last_speed = current_speed


                steering_variance.append(abs(data['Steering']))

                extractor.add_sample(data)

                if extractor.is_ready():
                    features = extractor.get_feature_vector()
                    if features and len(features) == 27:
                        scaled = scaler.transform(np.array(features).reshape(1, -1))
                        state = str(model.predict(scaled)[0])
                        proba = model.predict_proba(scaled)[0]
                        pred_idx = np.argmax(proba)
                        conf = float(proba[pred_idx])
                        count += 1


                        fatigue_history.append(state)


                        severe_count_in_window = sum(1 for s in fatigue_history if s in ['Fatigued', 'Severely_Fatigued'])


                        if state in ['Fatigued', 'Severely_Fatigued']:
                            severe_consecutive += 1
                        else:
                            severe_consecutive = 0

                        if count == 1:
                            print(f"First prediction: {state} (conf={conf:.2f})")
                            print(f"Telemetry data: Speed={data['Speed']:.1f}, Throttle={data['Throttle']:.2f}, Brake={data['Brake']:.2f}")


                        if recording_active and csv_writer is not None:
                            current_time = datetime.now()
                            elapsed_time = time.time() - start_time


                            prob_dict = {}
                            class_names = ['Normal', 'Alert', 'Drowsy', 'Fatigued', 'Severely_Fatigued']
                            for i, class_name in enumerate(class_names):
                                prob_dict[class_name] = float(proba[i]) if i < len(proba) else 0.0


                            avg_speed = np.mean(list(speed_history)) if len(speed_history) > 0 else 0
                            steer_var = np.std(list(steering_variance)) if len(steering_variance) > 0 else 0


                            csv_writer.writerow([
                                current_time.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3],
                                f'{elapsed_time:.2f}',
                                count,

                                f"{data['Speed']:.4f}", f"{data['Steering']:.4f}", f"{data['Throttle']:.4f}",
                                f"{data['Brake']:.4f}", f"{data['RPM']:.2f}",
                                f"{data['PosX']:.4f}", f"{data['PosY']:.4f}",
                                f"{data['AccelX']:.4f}", f"{data['AccelY']:.4f}", f"{data['AccelZ']:.4f}",
                                f"{data['YawRate']:.4f}",
                                f"{data['esc']:.1f}", f"{data['tcs']:.1f}", f"{data['abs']:.1f}",
                                f"{data['signal_left']:.1f}", f"{data['signal_right']:.1f}",

                                *[f'{f:.6f}' for f in features],

                                state, f'{conf:.6f}',

                                f"{prob_dict['Normal']:.6f}", f"{prob_dict['Alert']:.6f}",
                                f"{prob_dict['Drowsy']:.6f}", f"{prob_dict['Fatigued']:.6f}",
                                f"{prob_dict['Severely_Fatigued']:.6f}",

                                severe_consecutive, severe_count_in_window,

                                f'{avg_speed:.2f}', f'{max_speed:.2f}', f'{total_distance:.2f}',
                                f'{elapsed_time:.2f}', f'{steer_var:.4f}', hard_brake_count
                            ])

                            if count % 10 == 0:
                                csv_file.flush()

                        latest_data['telemetry'] = data
                        latest_data['state'] = state
                        latest_data['conf'] = conf
                        latest_data['count'] = count
                        latest_data['severe_consecutive'] = severe_consecutive
                        latest_data['severe_in_window'] = severe_count_in_window
                        latest_data['history'] = list(fatigue_history)


                        latest_data['stats'] = {
                            'avg_speed': np.mean(list(speed_history)) if len(speed_history) > 0 else 0,
                            'max_speed': max_speed,
                            'distance': total_distance,
                            'drive_time': time.time() - start_time,
                            'steer_var': np.std(list(steering_variance)) if len(steering_variance) > 0 else 0,
                            'hard_brakes': hard_brake_count
                        }

                        if count % 50 == 0:
                            print(f"Predictions: {count}, State: {state}, Consecutive: {severe_consecutive}, In Window: {severe_count_in_window}/20, Speed: {data['Speed']:.1f}")
                    elif count == 0:
                        print(f"Feature count wrong: {len(features) if features else 0}")

                time.sleep(0.1)

            except Exception as ex:
                print(f"Detection error: {ex}")
                import traceback
                traceback.print_exc()
                time.sleep(1)

    def update_gui():
        if 'telemetry' in latest_data:
            try:
                gui.update_telemetry(latest_data['telemetry'])
                gui.update_assists(latest_data['telemetry'])
                gui.pred_label.configure(text=f"Predictions: {latest_data['count']}")

                state = latest_data['state']
                consecutive = latest_data.get('severe_consecutive', 0)
                in_window = latest_data.get('severe_in_window', 0)
                history = latest_data.get('history', [])


                gui.update_debug(history, consecutive, in_window)


                gui.update_fatigue_timeline(state)


                if 'stats' in latest_data:
                    stats = latest_data['stats']
                    gui.avg_speed_label.configure(text=f"{stats['avg_speed']:.1f} mph")
                    gui.max_speed_label.configure(text=f"{stats['max_speed']:.1f} mph")
                    gui.distance_label.configure(text=f"{stats['distance']:.0f} m")


                    minutes = int(stats['drive_time'] // 60)
                    seconds = int(stats['drive_time'] % 60)
                    gui.drive_time_label.configure(text=f"{minutes}:{seconds:02d}")

                    gui.steer_var_label.configure(text=f"{stats['steer_var']:.2f}")
                    gui.brake_count_label.configure(text=f"{stats['hard_brakes']}")


                telemetry = latest_data.get('telemetry', {})
                assist_count = 0
                if telemetry.get('esc', 0) > 0:
                    assist_count += 1
                if telemetry.get('tcs', 0) > 0:
                    assist_count += 1
                if telemetry.get('abs', 0) > 0:
                    assist_count += 1



                adjusted_in_window = in_window + (assist_count * 2)





                if consecutive >= 20 or adjusted_in_window >= 20:
                    gui.update_state('Severely_Fatigued', latest_data['conf'])
                    gui.alert.configure(text="⬢⬢⬢ CRITICAL ALERT - SEVERE FATIGUE DETECTED - STOP DRIVING! ⬢⬢⬢",
                                       bg=gui.colors['Severely_Fatigued'], fg='white')
                    gui.show_warning(True)
                    gui.flash_warning()
                elif adjusted_in_window >= 19:
                    gui.update_state('Fatigued', latest_data['conf'])
                    gui.alert.configure(text="⬡ WARNING: Fatigue Detected - Consider Rest Break ⬡",
                                       bg=gui.colors['panel'], fg=gui.colors['Fatigued'])

                    if not gui.warning_box.winfo_ismapped():
                        gui.warning_box.pack(pady=20, padx=15, fill=tk.X)
                    gui.warning_box.configure(text="⬢ ALERT: Fatigue Detected - Take a Rest Break Soon ⬢",
                                             bg=gui.colors['Fatigued'], fg='white')
                elif adjusted_in_window >= 17:
                    gui.update_state('Drowsy', latest_data['conf'])
                    gui.alert.configure(text="⬡ CAUTION: Drowsiness Detected - Stay Alert ⬡",
                                       bg=gui.colors['panel'], fg=gui.colors['Drowsy'])
                    gui.show_warning(False)
                else:
                    gui.update_state('Normal', latest_data['conf'])
                    gui.alert.configure(text="⬡ STATUS: NORMAL - Active Monitoring ⬡",
                                       bg=gui.colors['panel'], fg=gui.colors['Normal'])
                    gui.show_warning(False)

            except Exception as e:
                print(f"GUI update error: {e}")
                import traceback
                traceback.print_exc()

        gui.root.after(100, update_gui)

    threading.Thread(target=detect, daemon=True).start()
    gui.root.after(100, update_gui)


    session_stats = {
        'total_predictions': 0,
        'state_counts': {'Normal': 0, 'Alert': 0, 'Drowsy': 0, 'Fatigued': 0, 'Severely_Fatigued': 0},
        'max_consecutive_severe': 0,
        'warning_triggered': False,
        'severe_warning_triggered': False
    }

    def update_session_stats():
        if 'count' in latest_data:
            session_stats['total_predictions'] = latest_data['count']
            if 'state' in latest_data:
                state = latest_data['state']
                if state in session_stats['state_counts']:
                    session_stats['state_counts'][state] += 1
            if 'severe_consecutive' in latest_data:
                if latest_data['severe_consecutive'] > session_stats['max_consecutive_severe']:
                    session_stats['max_consecutive_severe'] = latest_data['severe_consecutive']
            if 'severe_in_window' in latest_data:
                if latest_data['severe_in_window'] >= 17:
                    session_stats['severe_warning_triggered'] = True
                elif latest_data['severe_in_window'] >= 10:
                    session_stats['warning_triggered'] = True
        gui.root.after(1000, update_session_stats)

    gui.root.after(1000, update_session_stats)

    def show_summary():
        if session_stats['total_predictions'] == 0:
            return


        if TEST_RECORDING_MODE and csv_file is not None:
            try:
                csv_file.flush()
                csv_file.close()
                print(f"\n📊 Recording saved: {csv_filename}")
                print(f"Total predictions recorded: {session_stats['total_predictions']}")
            except Exception as e:
                print(f"Error closing CSV file: {e}")


        try:
            bng.close()
        except:
            pass
        summary_window = tk.Toplevel(gui.root)
        summary_window.title("Session Summary")
        summary_window.geometry("600x700")
        summary_window.configure(bg='#0a0a0a')

        tk.Label(
            summary_window,
            text="SESSION SUMMARY",
            font=('Consolas', 28, 'bold'),
            bg='#0a0a0a',
            fg='#ff6b35',
            pady=30
        ).pack()

        summary_panel = tk.Frame(summary_window, bg='#1c1c1c')
        summary_panel.pack(fill=tk.BOTH, expand=True, padx=40, pady=20)


        total_time = time.time() - start_time
        minutes = int(total_time // 60)
        seconds = int(total_time % 60)

        tk.Label(
            summary_panel,
            text=f"Session Duration: {minutes}:{seconds:02d}",
            font=('Consolas', 14),
            bg='#1c1c1c',
            fg='#00d9ff',
            pady=10
        ).pack()

        tk.Label(
            summary_panel,
            text=f"Total Predictions: {session_stats['total_predictions']}",
            font=('Consolas', 14),
            bg='#1c1c1c',
            fg='#00d9ff',
            pady=5
        ).pack()


        if model_accuracy is not None:
            tk.Label(
                summary_panel,
                text=f"Model Testing Accuracy: {model_accuracy:.4f} ({model_accuracy:.2%})",
                font=('Consolas', 14, 'bold'),
                bg='#1c1c1c',
                fg='#4ecdc4',
                pady=5
            ).pack()


        tk.Label(
            summary_panel,
            text="\nPREDICTION DISTRIBUTION",
            font=('Consolas', 16, 'bold'),
            bg='#1c1c1c',
            fg='#ff8c42',
            pady=15
        ).pack()

        total = session_stats['total_predictions']
        for state, count in sorted(session_stats['state_counts'].items(), key=lambda x: x[1], reverse=True):
            if count > 0:
                percentage = (count / total) * 100
                color_map = {
                    'Normal': '#00d9ff',
                    'Alert': '#4ecdc4',
                    'Drowsy': '#ffa500',
                    'Fatigued': '#ff3838',
                    'Severely_Fatigued': '#ff1744'
                }
                tk.Label(
                    summary_panel,
                    text=f"{state}: {count} ({percentage:.1f}%)",
                    font=('Consolas', 12),
                    bg='#1c1c1c',
                    fg=color_map.get(state, '#ffffff'),
                    pady=3
                ).pack()


        tk.Label(
            summary_panel,
            text="\nDRIVING STATISTICS",
            font=('Consolas', 16, 'bold'),
            bg='#1c1c1c',
            fg='#ff8c42',
            pady=15
        ).pack()

        if 'stats' in latest_data:
            stats = latest_data['stats']
            driving_stats = [
                f"Max Speed: {stats['max_speed']:.1f} mph",
                f"Avg Speed: {stats['avg_speed']:.1f} mph",
                f"Distance: {stats['distance']:.0f} m",
                f"Hard Brakes: {stats['hard_brakes']}",
                f"Steering Variance: {stats['steer_var']:.2f}"
            ]
            for stat in driving_stats:
                tk.Label(
                    summary_panel,
                    text=stat,
                    font=('Consolas', 12),
                    bg='#1c1c1c',
                    fg='#4ecdc4',
                    pady=3
                ).pack()


        tk.Label(
            summary_panel,
            text="\nSAFETY METRICS",
            font=('Consolas', 16, 'bold'),
            bg='#1c1c1c',
            fg='#ff8c42',
            pady=15
        ).pack()

        tk.Label(
            summary_panel,
            text=f"Max Consecutive Severe: {session_stats['max_consecutive_severe']}",
            font=('Consolas', 12),
            bg='#1c1c1c',
            fg='#ffa500',
            pady=3
        ).pack()

        if session_stats['severe_warning_triggered']:
            tk.Label(
                summary_panel,
                text="⚠ SEVERE FATIGUE WARNING TRIGGERED",
                font=('Consolas', 12, 'bold'),
                bg='#1c1c1c',
                fg='#ff1744',
                pady=3
            ).pack()
        elif session_stats['warning_triggered']:
            tk.Label(
                summary_panel,
                text="⚠ Fatigue Warning Triggered",
                font=('Consolas', 12),
                bg='#1c1c1c',
                fg='#ffa500',
                pady=3
            ).pack()
        else:
            tk.Label(
                summary_panel,
                text="✓ No Warnings Triggered",
                font=('Consolas', 12),
                bg='#1c1c1c',
                fg='#00d9ff',
                pady=3
            ).pack()


        if TEST_RECORDING_MODE:
            tk.Label(
                summary_panel,
                text="\n📊 TEST RECORDING SAVED",
                font=('Consolas', 16, 'bold'),
                bg='#1c1c1c',
                fg='#00FF88',
                pady=15
            ).pack()

            tk.Label(
                summary_panel,
                text=f"File: {csv_filename.name}",
                font=('Consolas', 10),
                bg='#1c1c1c',
                fg='#00d9ff',
                pady=3
            ).pack()

            tk.Label(
                summary_panel,
                text=f"Location: {csv_filename.parent}",
                font=('Consolas', 9),
                bg='#1c1c1c',
                fg='#0088aa',
                pady=3
            ).pack()


        tk.Button(
            summary_window,
            text="CLOSE",
            font=('Consolas', 14, 'bold'),
            bg='#ff6b35',
            fg='white',
            activebackground='#ff8c42',
            activeforeground='white',
            relief=tk.FLAT,
            padx=30,
            pady=10,
            command=summary_window.destroy
        ).pack(pady=20)

        summary_window.mainloop()

    gui.run()
    show_summary()


if __name__ == "__main__":
    main()
