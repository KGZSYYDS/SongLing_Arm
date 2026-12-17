"""Desktop UI for PiPER capture and playback."""

import argparse
from io import BytesIO
import os
from queue import Empty, Queue
import sqlite3
from threading import Thread
from time import monotonic
import tkinter as tk
from tkinter import messagebox, ttk

from PIL import Image, ImageTk

from ui.device_mapping import (
    CURRENT_PROFILE, NEW_PROFILE, SETTINGS_PATH, arm_pairs, device_profiles, hex_id, load_aliases,
    load_device_settings, save_device_settings,
)
from .can_input import ArmChannel, discover_arms, socketcan_ports
from .capture import EPISODE_ROOT, CaptureSession, camera_devices, resolve_episode_root
from .joint_curves import FOLLOWER, MASTER, JointCurves
from .sync_episode import EpisodeStore
from .sync_monitor import JOINT_IDS, OFFSETS, TARGET_IDS


ARM_LABELS = {"left": "左从臂", "right": "右从臂"}
CAMERA_LABELS = {"front": "前视", "left_wrist": "左腕", "right_wrist": "右腕"}
TARGET_OFFSETS = {hex_id(TARGET_IDS[0] + offset): offset for offset in OFFSETS}
PLAY_SPEEDS = {f"{speed:g}×": speed for speed in (.25, .5, 1, 1.5, 2, 4)}
NONE = "—"
FEEDBACK_ONLY = "仅反馈"


class CameraPreview:
    def __init__(self, parent, title):
        self.frame = ttk.LabelFrame(parent, text=title, padding=5)
        self.footer = ttk.Label(self.frame, text="30.0 FPS", anchor="center")
        footer_height = max(20, self.footer.winfo_reqheight() + 2)
        self.footer.configure(text="")
        self.footer.place(relx=0, rely=1, relwidth=1, anchor="sw")
        self.picture = ttk.Label(self.frame, anchor="center", text=NONE, background="#202630", foreground="white")
        self.picture.place(x=0, y=0, relwidth=1, relheight=1, height=-footer_height)
        self.photo = None
        self.rendered = (None, None)

    @staticmethod
    def fit_size(source_size, box_size):
        scale = min(box_size[0] / source_size[0], box_size[1] / source_size[1])
        return max(1, round(source_size[0] * scale)), max(1, round(source_size[1] * scale))

    def show(self, frame, status):
        self.footer.configure(text=status)
        size = (self.picture.winfo_width(), self.picture.winfo_height())
        jpeg = frame.get("jpeg") if frame else None
        if jpeg is self.rendered[0] and size == self.rendered[1]:
            return
        if not jpeg or min(size) < 10:
            self.photo = None
        else:
            with Image.open(BytesIO(jpeg)) as source:
                target = self.fit_size(source.size, size)
                resized = source if target == source.size else source.resize(target, Image.Resampling.BILINEAR)
                self.photo = ImageTk.PhotoImage(resized)
        self.picture.configure(image=self.photo or "", text="" if self.photo else NONE)
        self.rendered = (jpeg, size)


class CaptureApp:
    def __init__(self, root, store=None, *, settings_path=SETTINGS_PATH, require_targets: bool = False):
        self.root = root
        self.store = store or EpisodeStore(resolve_episode_root())
        self.require_targets = bool(require_targets)
        self.settings_path = settings_path
        self.settings = {}
        self.active_profile = None
        self.pending_profile = None
        self.draft = None
        self.selection_error = ""
        self.aliases = load_aliases()
        self.session = None
        self.session_ports = set()
        self.closing = False
        self.scan_queue = Queue()
        self.scanning = False
        self.available_arms = {}
        self.available_cameras = set()
        self.arm_choices = {}
        self.errors = []
        self.replay = None
        self.frame_index = 0
        self.play_job = None
        self.playing = False
        self.play_clock = None
        self.held_seek = None
        self.seek_job = None
        self.setting_seek = False
        self.saved_id = None
        self.discarded_id = None
        self.reported_record_error = None
        self.replay_data = None
        self.visible_cameras = ()

        mode_tag = " [正式目标校验]" if self.require_targets else ""
        root.title(f"PiPER 数据采集{mode_tag} · {self.store.root}")
        root.geometry("1200x780")
        root.minsize(950, 660)
        root.protocol("WM_DELETE_WINDOW", self.close)
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("Treeview", rowheight=26)
        style.configure("TButton", padding=(7, 3))
        style.configure("Discard.TButton", background="#dc2626", foreground="white",
                        bordercolor="#dc2626", lightcolor="#dc2626", darkcolor="#dc2626")
        style.map("Discard.TButton", background=[("disabled", "#e5a3a3"), ("pressed", "#991b1b"),
                                                 ("active", "#b91c1c")],
                  foreground=[("disabled", "white"), ("active", "white")])

        self.arm_vars = {name: tk.StringVar(value=NONE) for name in ARM_LABELS}
        self.target_vars = {name: tk.StringVar(value=NONE) for name in ARM_LABELS}
        self.camera_vars = {name: tk.StringVar(value=NONE) for name in CAMERA_LABELS}
        self.profile = tk.StringVar(value=CURRENT_PROFILE)
        self.speed = tk.StringVar(value="1×")
        self.state = tk.StringVar()
        self.selected_episode = tk.StringVar()
        self.position = tk.StringVar()
        self.build()
        self.bind_replay_keys()
        self.update_episodes()
        self.refresh_profiles()
        self.select_profile()
        root.after(90, self.tick)

    def build(self):
        body = ttk.Frame(self.root, padding=12)
        body.pack(fill="both", expand=True)
        devices = ttk.LabelFrame(body, text="设备", padding=7)
        devices.pack(fill="x")
        profile_row = ttk.Frame(devices)
        profile_row.grid(row=0, column=0, columnspan=6, sticky="w", pady=(0, 4))
        ttk.Label(profile_row, text="配置").pack(side="left")
        self.profile_box = ttk.Combobox(profile_row, width=18, textvariable=self.profile,
                                        state="readonly", postcommand=self.refresh_profiles)
        self.profile_box.pack(side="left", padx=6)
        self.profile_box.bind("<<ComboboxSelected>>", self.select_profile)
        self.save_profile_button = ttk.Button(profile_row, text="保存配置", command=self.save_current_settings)
        self.save_profile_button.pack(side="left", padx=(2, 0))
        arms = ttk.Frame(devices)
        arms.grid(row=1, column=0, columnspan=6, sticky="ew")
        arms.columnconfigure(2, weight=1)
        self.arm_boxes, self.target_boxes, self.arm_status_labels = {}, {}, {}
        for row, (side, label) in enumerate((("left", "左臂"), ("right", "右臂"))):
            ttk.Label(arms, text=label, width=4).grid(row=row, column=0, sticky="w", pady=3)
            ttk.Label(arms, text="从臂").grid(row=row, column=1, sticky="w", padx=(6, 0))
            field = ttk.Combobox(arms, textvariable=self.arm_vars[side], width=20, state="readonly")
            field.grid(row=row, column=2, sticky="ew", padx=(5, 12))
            self.arm_boxes[side] = field
            ttk.Label(arms, text="主臂目标").grid(row=row, column=3, sticky="w")
            target = ttk.Combobox(arms, textvariable=self.target_vars[side], width=10, state="readonly")
            target.grid(row=row, column=4, sticky="w", padx=(5, 10))
            self.target_boxes[side] = target
            status = ttk.Label(arms, text="● 未连接", foreground="#dc2626", width=11)
            status.grid(row=row, column=5, sticky="w", padx=(0, 6))
            self.arm_status_labels[side] = status
        for name, field in self.arm_boxes.items():
            field.bind("<<ComboboxSelected>>", lambda _event, side=name: self.edit_draft(side))
        for field in self.target_boxes.values():
            field.configure(values=(FEEDBACK_ONLY, *TARGET_OFFSETS))
            field.bind("<<ComboboxSelected>>", lambda _event: self.edit_draft())
        self.camera_boxes = self.device_row(devices, 2, CAMERA_LABELS, self.camera_vars)
        for field in self.camera_boxes.values():
            field.bind("<<ComboboxSelected>>", lambda _event: self.edit_draft())
        for field in (*self.camera_boxes.values(), *self.arm_boxes.values()):
            field.configure(postcommand=self.refresh_edit_choices)

        views = ttk.Frame(body)
        views.pack(fill="both", expand=True, pady=9)
        self.previews = {name: CameraPreview(views, title) for name, title in CAMERA_LABELS.items()}

        curves = ttk.LabelFrame(body, text="关节和夹爪 · 最近 6 秒", padding=5)
        curves.pack(fill="x")
        legend = ttk.Frame(curves)
        legend.pack(fill="x")
        ttk.Label(legend, text="主臂目标", foreground=MASTER).pack(side="left", padx=5)
        ttk.Label(legend, text="从臂反馈", foreground=FOLLOWER).pack(side="left", padx=5)
        self.pair_titles = ttk.Frame(curves)
        self.pair_titles.pack(side="left", fill="y", padx=(0, 4))
        self.pair_titles.columnconfigure(0, weight=1)
        self.pair_labels = {name: tk.StringVar() for name in ARM_LABELS}
        for row, var in enumerate(self.pair_labels.values()):
            self.pair_titles.rowconfigure(row, weight=1, uniform="pair")
            ttk.Label(self.pair_titles, textvariable=var, width=12, anchor="center",
                      justify="center").grid(row=row, column=0, sticky="nsew")
        self.curves = JointCurves(curves)
        self.curves.pack(side="left", fill="both", expand=True)

        record = ttk.Frame(body)
        record.pack(fill="x", pady=(8, 4))
        self.record_button = ttk.Button(record, text="录制", command=self.start_recording)
        self.record_button.pack(side="left")
        self.stop_button = ttk.Button(record, text="保存", command=self.stop_recording)
        self.stop_button.pack(side="left", padx=6)
        self.discard_button = ttk.Button(record, text="删除", style="Discard.TButton", command=self.discard_recording)
        self.discard_button.pack(side="left", padx=(0, 6))
        ttk.Label(record, textvariable=self.state).pack(side="left", padx=(3, 12))
        self.error_button = ttk.Button(record, text="报错", command=self.show_errors)
        self.error_button.pack(side="right")

        playback = ttk.Frame(body)
        playback.pack(fill="x")
        self.replay_label = ttk.Label(playback, text="回放")
        self.replay_label.pack(side="left")
        self.episode_box = ttk.Combobox(playback, textvariable=self.selected_episode, width=30, state="readonly")
        self.episode_box.pack(side="left", padx=6)
        self.episode_box.bind("<<ComboboxSelected>>", self.select_episode)
        self.play_button = ttk.Button(playback, text="播放", command=self.toggle_play)
        self.play_button.pack(side="left")
        self.speed_box = ttk.Combobox(playback, textvariable=self.speed, width=5,
                                      values=tuple(PLAY_SPEEDS), state="readonly")
        self.speed_box.pack(side="left", padx=(6, 0))
        self.speed_box.bind("<<ComboboxSelected>>", self.restart_playback_clock)
        self.live_button = ttk.Button(playback, text="实时", command=self.return_live)
        self.live_button.pack(side="left", padx=6)
        self.seek = ttk.Scale(playback, from_=0, to=1, command=self.seek_frame)
        self.seek.pack(side="left", fill="x", expand=True, padx=6)
        ttk.Label(playback, textvariable=self.position, width=12, anchor="e").pack(side="right")
        self.show_sample({}, {})

    def device_row(self, parent, row, names, variables):
        fields = {}
        for col, (name, label) in enumerate(names.items()):
            parent.columnconfigure(col * 2 + 1, weight=1)
            ttk.Label(parent, text=label).grid(row=row, column=col * 2, sticky="w", pady=2)
            field = ttk.Combobox(parent, textvariable=variables[name], width=20, state="readonly")
            field.grid(row=row, column=col * 2 + 1, sticky="ew", padx=(5, 10), pady=2)
            fields[name] = field
        return fields

    def refresh_profiles(self):
        self.profiles = device_profiles(self.settings_path)
        self.profile_box.configure(values=(*self.profiles, NEW_PROFILE))

    def save_current_settings(self):
        if (self.active_profile != NEW_PROFILE or self.pending_profile is not None
                or self.recording() or self.selection_error or self.settings_path is None):
            return
        if not self.settings:
            self.state.set("请先选择设备再保存配置")
            return
        try:
            self.assignments(self.settings)
            save_device_settings(self.settings, self.settings_path)
        except (OSError, ValueError) as error:
            self.errors.append(str(error))
            self.state.set("保存配置失败")
            return
        self.active_profile = CURRENT_PROFILE
        self.draft = None
        self.refresh_profiles()
        self.profile.set(CURRENT_PROFILE)
        self.state.set("已保存本机设备配置")
        self.refresh_controls()

    def select_profile(self, _event=None):
        if self.recording() or self.pending_profile is not None:
            self.profile.set(self.active_profile or CURRENT_PROFILE)
            return
        name = self.profile.get()
        try:
            if name == NEW_PROFILE:
                settings = dict(self.draft if self.draft is not None else self.settings)
                settings.pop("fixed", None)
            else:
                settings = load_device_settings(self.profiles[name])
                # Deployment shares this file and still needs the two target IDs.
                if settings.get("feedback_only") is True and not self.require_targets:
                    for side in ARM_LABELS:
                        settings.pop(f"{side}_target", None)
            self.assignments(settings)
        except (KeyError, OSError, ValueError) as error:
            self.errors.append(str(error))
            self.state.set("设备配置无效")
            self.profile.set(self.active_profile or CURRENT_PROFILE)
            return
        if name == self.active_profile and settings == self.settings and not self.selection_error:
            return
        self.queue_configuration(name, settings, discover=name == NEW_PROFILE and name != self.active_profile)

    @staticmethod
    def assignments(settings):
        cameras = {name: settings[name] for name in CAMERA_LABELS if settings.get(name)}
        if any(not isinstance(serial, str) for serial in cameras.values()):
            raise ValueError("相机序列号必须是字符串")
        if len(set(cameras.values())) != len(cameras):
            raise ValueError("同一台相机只能分配一个位置")
        bindings = {}
        pairs = arm_pairs(settings)
        for name, pair in pairs.items():
            feedback = pair.follower - JOINT_IDS[0]
            target = pair.leader - TARGET_IDS[0] if pair.leader is not None else None
            if feedback not in OFFSETS or (target is not None and target not in OFFSETS):
                raise ValueError("机械臂 CAN ID 超出支持范围")
            bindings[name] = (pair.port, feedback, target)
        for i in (1, 2):
            ids = [(binding[0], binding[i]) for binding in bindings.values() if binding[i] is not None]
            if len(set(ids)) != len(ids):
                raise ValueError("同一 CAN 接口上的机械臂 ID 重复")
        return cameras, bindings

    def queue_configuration(self, name, settings, *, discover=False):
        self.pending_profile = (name, settings, discover)
        self.selection_error = ""
        self.return_live()
        self.state.set("正在切换设备配置")
        if self.session:
            self.session.disconnect()
        self.refresh_controls()

    def apply_pending_profile(self):
        if self.closing or self.session is not None or self.scanning or self.pending_profile is None:
            return
        name, settings, discover = self.pending_profile
        if discover:
            self.pending_profile = (name, settings, False)
            self.refresh_devices()
            return
        self.pending_profile = None
        self.active_profile = name
        self.settings = settings
        if name == NEW_PROFILE:
            self.draft = settings
        self.profile.set(name)
        self.populate_devices(reset=True)
        self.show_sample({}, {})
        self.saved_id = None
        self.discarded_id = None
        self.reported_record_error = None
        cameras, bindings = self.assignments(settings)
        if cameras or bindings:
            self.session = CaptureSession(self.store, cameras, bindings, require_targets=self.require_targets,
                                          require_all_sources=settings.get("feedback_only") is True)
            self.session_ports = {binding[0] for binding in bindings.values()}
            self.state.set("等待设备数据")
        else:
            self.state.set("请选择设备")

    def refresh_edit_choices(self):
        if self.active_profile == NEW_PROFILE and self.pending_profile is None:
            self.refresh_devices()

    def refresh_devices(self):
        if self.scanning or self.closing:
            return
        self.scanning = True
        ports = self.session_ports.copy() if self.session else set()
        Thread(target=self.find_devices, args=(ports,), daemon=True).start()

    def find_devices(self, occupied_ports):
        arms, cameras, errors = [], {}, []
        try:
            arms, errors = discover_arms(exclude_ports=occupied_ports)
        except (OSError, RuntimeError, ValueError) as error:
            errors.append(str(error))
        try:
            cameras = camera_devices()
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            errors.append(str(error))
        self.scan_queue.put((arms, set(cameras), errors, occupied_ports))

    def finish_scan(self):
        if not self.scanning:
            return
        try:
            arms, cameras, errors, occupied_ports = self.scan_queue.get_nowait()
        except Empty:
            return
        self.scanning = False
        self.errors = list(dict.fromkeys(self.errors + errors))
        self.available_arms = {key: arm for key, arm in self.available_arms.items() if arm.port in occupied_ports}
        self.available_arms.update({arm.key: arm for arm in arms})
        self.available_cameras = cameras
        if self.active_profile == NEW_PROFILE and self.pending_profile is None:
            self.populate_devices(reset=False)

    def populate_devices(self, *, reset):
        arms = self.available_arms.copy() if self.active_profile == NEW_PROFILE else {}
        cameras = set(self.available_cameras) if self.active_profile == NEW_PROFILE else set()
        pairs = arm_pairs(self.settings)
        ports = socketcan_ports()
        for pair in pairs.values():
            arm = ArmChannel(pair.port, pair.follower, ports.get(pair.port))
            arms.setdefault(arm.key, arm)
        for name in CAMERA_LABELS:
            serial = self.settings.get(name)
            if serial:
                cameras.add(serial)
        if not reset:
            # Keep unfinished edits visible while a dropdown refreshes its choices.
            for var in self.arm_vars.values():
                arm = self.arm_choices.get(var.get())
                if arm:
                    arms.setdefault(arm.key, arm)
            cameras.update(var.get() for var in self.camera_vars.values() if var.get() != NONE)
        self.arm_choices = {self.arm_label(arm): arm for arm in arms.values()}
        labels = {arm.key: label for label, arm in self.arm_choices.items()}
        for name, field in self.arm_boxes.items():
            field.configure(values=(NONE, *self.arm_choices))
            if reset:
                pair = pairs.get(name)
                self.arm_vars[name].set(labels[f"{pair.port}:{pair.follower:X}"] if pair else NONE)
                target = NONE if pair is None else (FEEDBACK_ONLY if pair.leader is None else hex_id(pair.leader))
                self.target_vars[name].set(target)
        for name, field in self.camera_boxes.items():
            field.configure(values=(NONE, *sorted(cameras)))
            if reset:
                self.camera_vars[name].set(self.settings.get(name) or NONE)

    def arm_label(self, arm):
        alias = self.aliases.get(arm.arm_id)
        return " · ".join(part for part in (hex_id(arm.arm_id), alias, arm.interface or arm.port) if part)

    def edit_draft(self, changed_arm=None):
        if self.active_profile != NEW_PROFILE or self.pending_profile is not None or self.recording():
            return
        settings = {name: var.get() for name, var in self.camera_vars.items() if var.get() != NONE}
        for name, var in self.arm_vars.items():
            arm = self.arm_choices.get(var.get())
            if arm is None:
                self.target_vars[name].set(NONE)
                continue
            target = self.target_vars[name].get()
            if name == changed_arm:
                target = FEEDBACK_ONLY
                self.target_vars[name].set(target)
            settings[name] = arm.key
            if target in TARGET_OFFSETS:
                settings[f"{name}_target"] = target
        try:
            self.assignments(settings)
        except ValueError as error:
            self.selection_error = str(error)
            self.state.set(self.selection_error)
            self.refresh_controls()
            return
        if settings != self.settings:
            self.queue_configuration(NEW_PROFILE, settings)
        else:
            self.selection_error = ""
            self.refresh_controls()

    def show_sample(self, sample, sources, history=(), can_ids=None):
        cameras = sample.get("cameras", {})
        visible = tuple(self.previews)
        if visible != self.visible_cameras:
            for preview in self.previews.values():
                preview.frame.pack_forget()
            for name in visible:
                self.previews[name].frame.pack(side="left", fill="both", expand=True, padx=3)
            self.visible_cameras = visible
        for name in visible:
            preview = self.previews[name]
            status = sources.get(name, {})
            label = ""
            if sources:
                if status.get("error"):
                    label = "报错"
                elif cameras.get(name):
                    label = f"{status['rate']:.1f} FPS"
                else:
                    label = "等待画面" if status else "未连接"
            preview.show(cameras.get(name), label)
        for arm, label in (("left", "左主从"), ("right", "右主从")):
            source = sources.get(arm, {})
            ids = (can_ids or {}).get(arm)
            details = "\n".join(hex_id(address) for address in ids) if ids else ""
            if source.get("error"):
                details = f"{details}\n报错".strip()
            elif sources and not source:
                details = "未连接"
            elif source and (source["age_ms"] is None or source["age_ms"] >= 800):
                details = f"{details}\n无反馈".strip()
            elif source:
                details = f"{details}\n关节 {source['rate']:g} Hz\n夹爪 {source['gripper_rate']:g} Hz".strip()
                if self.require_targets or source.get("target_age_ms") is not None:
                    t_rate = source.get("target_rate", 0.0)
                    tg_rate = source.get("target_gripper_rate", 0.0)
                    if source.get("target_ready") and t_rate == 0 and tg_rate == 0:
                        details = f"{details}\n目标 保持中".strip()
                    else:
                        details = f"{details}\n目标 {t_rate:g}/{tg_rate:g} Hz".strip()
            if ids and len(ids) == 1:
                label = ARM_LABELS[arm]
            self.pair_labels[arm].set(f"{label}\n{details}" if details else label)
        self.curves.show(history, sample.get("time", 0))

    def start_recording(self):
        if (self.session and not self.session.stop.is_set() and self.replay is None
                and self.pending_profile is None and not self.selection_error):
            try:
                self.session.monitor.start_episode()
            except (OSError, RuntimeError) as error:
                self.errors.append(str(error))
                self.state.set(f"录制失败：{error}")
            self.refresh_controls(self.session.monitor.snapshot())

    def stop_recording(self):
        if self.session and self.session.monitor.writer is not None:
            self.session.monitor.stop_episode()
            self.refresh_controls(self.session.monitor.snapshot())

    def discard_recording(self):
        # This acts on the current/latest recording, never the playback selection.
        if self.session and self.session.monitor.writer is not None and self.replay is None:
            self.session.monitor.discard_episode()
            self.refresh_controls(self.session.monitor.snapshot())

    def update_episodes(self, selected_id=None):
        self.episodes = {}
        for item in self.store.list():
            if item["frames"] == 0:
                continue
            label = f"{item['id'][8:]} · {item['frames']} 帧"
            self.episodes[label] = item
            if item["id"] == selected_id:
                self.selected_episode.set(label)
        self.episode_box.configure(values=tuple(self.episodes))
        self.replay_label.configure(text=f"回放（{len(self.episodes)} 条）" if self.episodes else "回放")
        if self.selected_episode.get() not in self.episodes:
            self.selected_episode.set(next(iter(self.episodes), ""))

    def select_episode(self, _event=None):
        if self.recording():
            return
        self.pause()
        self.stop_seek_repeat()
        self.replay = self.episodes.get(self.selected_episode.get())
        if self.replay:
            self.seek.configure(to=max(1, self.replay["frames"] - 1))
            self.show_frame(0)
        self.refresh_controls()

    def show_frame(self, index):
        if not self.replay:
            return
        try:
            self.replay_data = self.store.read_frame(self.replay["id"], index, desktop=True)
            self.show_sample(self.replay_data["sample"], {}, self.replay_data["history"], self.replay.get("can_ids"))
        except (OSError, IndexError, ValueError, sqlite3.Error) as error:
            self.errors.append(str(error))
            self.return_live()
            self.state.set("回放失败")
            return
        self.frame_index = index
        self.position.set(f"{index + 1} / {self.replay['frames']}")
        self.setting_seek = True
        self.seek.set(index)
        self.setting_seek = False

    def seek_frame(self, value):
        if self.replay and not self.setting_seek:
            self.pause()
            self.show_frame(min(round(float(value)), self.replay["frames"] - 1))

    def bind_replay_keys(self):
        tag = "PiPERReplayKeys"
        for key in ("Left", "Right"):
            self.root.bind_class(tag, f"<KeyPress-{key}>", self.press_seek_key)
            self.root.bind_class(tag, f"<KeyRelease-{key}>", self.release_seek_key)
        self.root.bind("<FocusOut>", lambda _event: self.stop_seek_repeat(), add="+")

        def add_tag(widget):
            widget.bindtags((tag, *widget.bindtags()))
            for child in widget.winfo_children():
                add_tag(child)

        add_tag(self.root)

    def press_seek_key(self, event):
        if self.replay is None:
            return
        if self.held_seek is None or self.held_seek[0] != event.keysym:
            self.stop_seek_repeat()
            delta = 10 if event.state & 0x0001 else 1
            if event.keysym == "Left":
                delta = -delta
            self.held_seek = (event.keysym, delta)
            self.step_replay(delta)
            if self.held_seek:
                self.seek_job = self.root.after(300, self.repeat_seek)
        return "break"

    def release_seek_key(self, event):
        if self.held_seek and self.held_seek[0] == event.keysym:
            self.stop_seek_repeat()
        if self.replay is not None:
            return "break"

    def repeat_seek(self):
        self.seek_job = None
        if self.held_seek and self.replay:
            self.step_replay(self.held_seek[1])
            if self.held_seek:
                self.seek_job = self.root.after(65, self.repeat_seek)

    def stop_seek_repeat(self):
        self.held_seek = None
        if self.seek_job is not None:
            self.root.after_cancel(self.seek_job)
            self.seek_job = None

    def step_replay(self, delta):
        self.pause()
        if self.replay:
            index = max(0, min(self.frame_index + delta, self.replay["frames"] - 1))
            if index != self.frame_index:
                self.show_frame(index)

    def toggle_play(self):
        self.stop_seek_repeat()
        if self.playing:
            self.pause()
        else:
            if self.replay is None:
                self.select_episode()
            elif self.frame_index + 1 == self.replay["frames"]:
                self.show_frame(0)
            if self.replay:
                self.playing = True
                self.restart_playback_clock()
        self.refresh_controls()

    def restart_playback_clock(self, _event=None):
        if not self.playing or not self.replay:
            return
        if self.play_job is not None:
            self.root.after_cancel(self.play_job)
        self.play_clock = monotonic(), self.replay_data["sample"]["time"]
        self.play_next()

    def play_next(self):
        self.play_job = None
        if not self.playing or not self.replay:
            return
        if self.frame_index + 1 >= self.replay["frames"]:
            self.pause()
            self.refresh_controls()
            return
        start, reference = self.play_clock
        speed = PLAY_SPEEDS[self.speed.get()]
        frame = self.replay_data
        next_frame = frame["sample"]["time"] - reference + (frame["next_delay_ms"] or 0) / 1000
        delay = (start + next_frame / speed - monotonic()) * 1000
        self.play_job = self.root.after(max(1, round(delay)), self.advance)

    def advance(self):
        self.play_job = None
        self.show_frame(self.frame_index + 1)
        self.play_next()

    def pause(self):
        self.playing = False
        if self.play_job is not None:
            self.root.after_cancel(self.play_job)
            self.play_job = None

    def return_live(self):
        self.pause()
        self.stop_seek_repeat()
        self.replay = None
        self.replay_data = None
        self.position.set("")
        if not self.session:
            self.state.set("未配置设备")
            self.show_sample({}, {})
        self.refresh_controls()

    def show_errors(self):
        messages = list(self.errors)
        if self.session:
            data = self.session.monitor.snapshot()
            messages.extend(f"{name} · {source['error']}" for name, source in data["sources"].items() if source["error"])
            messages.extend(data["readiness_issues"])
        messagebox.showinfo("报错", "\n".join(dict.fromkeys(messages)) or "无", parent=self.root)

    def recording(self):
        writer = self.session.monitor.writer if self.session else None
        return writer is not None and not writer.done.is_set()

    @staticmethod
    def arm_connection(source, *, active=True, require_targets=False):
        if not active or not source:
            return "● 未连接", "#dc2626"
        if source.get("error"):
            return "● 连接异常", "#dc2626"
        age = source.get("age_ms")
        if age is not None and age < 800 and source.get("rate", 0) > 0:
            if require_targets:
                if not source.get("target_ready"):
                    return "● 晃主臂激活", "#d97706"
                if source.get("target_rate", 0) <= 0:
                    return "● 已连接(保持)", "#15803d"
            return "● 已连接", "#15803d"
        return "● 未连接", "#dc2626"

    def refresh_controls(self, snapshot=None):
        session = self.session
        active = session is not None and not session.stop.is_set()
        if snapshot is None and active:
            snapshot = session.monitor.snapshot()
        switching = self.pending_profile is not None or self.closing
        recording = self.recording()
        editable = self.active_profile == NEW_PROFILE and not switching and not recording
        for field in (*self.arm_boxes.values(), *self.camera_boxes.values(), *self.target_boxes.values()):
            field.configure(state="readonly" if editable else "disabled")
        self.profile_box.configure(state="disabled" if switching or recording else "readonly")
        can_save_profile = (editable and self.settings_path is not None and bool(self.settings)
                            and not self.selection_error)
        self.save_profile_button.configure(state="normal" if can_save_profile else "disabled")
        ready = snapshot and snapshot["record_ready"]
        can_record = (active and ready and not recording and not switching
                      and not self.replay and not self.selection_error)
        self.record_button.configure(state="normal" if can_record else "disabled")
        rec = snapshot.get("recording") if snapshot else None
        self.stop_button.configure(state="normal" if rec and rec["active"] else "disabled")
        can_discard = (rec and not rec["discarded"] and not rec["discarding"]
                       and self.replay is None and not switching)
        self.discard_button.configure(state="normal" if can_discard else "disabled")
        self.episode_box.configure(state="disabled" if recording or not self.episodes else "readonly")
        self.play_button.configure(state="normal" if self.episodes and not recording else "disabled",
                                   text="暂停" if self.playing else "播放")
        self.seek.configure(state="normal" if self.replay else "disabled")
        self.speed_box.configure(state="readonly" if self.replay else "disabled")
        self.live_button.configure(state="normal" if self.replay else "disabled")
        for side, label in self.arm_status_labels.items():
            source = snapshot["sources"].get(side, {}) if snapshot else {}
            text, color = self.arm_connection(source, active=active, require_targets=self.require_targets)
            label.configure(text=text, foreground=color)

    def tick(self):
        self.finish_scan()
        snapshot = self.session.monitor.snapshot() if self.session else None
        if snapshot:
            rec = snapshot["recording"]
            if rec and rec["discarded"] and self.discarded_id != rec["id"]:
                self.discarded_id = rec["id"]
                self.update_episodes()
            if rec and rec["saved"] and self.saved_id != rec["id"]:
                self.saved_id = rec["id"]
                self.update_episodes(rec["id"])
            if rec and rec["error"] and self.reported_record_error != (rec["id"], rec["error"]):
                self.reported_record_error = (rec["id"], rec["error"])
                self.errors.append(rec["error"])
            if self.replay is None:
                self.show_sample(snapshot["sample"], snapshot["sources"], snapshot["history"],
                                 snapshot["layout"].get("can_ids"))
                live_cameras = any(snapshot["sample"]["cameras"].values())
                latest = snapshot["history"][-1] if snapshot["history"] else {}
                live_arms = any(value is not None for kind in ("axes", "targets")
                                for axes in latest.get(kind, {}).values() for value in axes)
                status = "已连接" if live_cameras or live_arms else "等待数据"
                counts = snapshot["counts"]
                if counts["received"]:
                    status = f"{status} · 已配对 {counts['paired']} · 缺测 {counts['missed']}"
                if rec:
                    if rec["discarding"]:
                        status = "删除中"
                    elif rec["discarded"]:
                        status = "已删除本次录制 · 可重新录制"
                    elif rec["active"]:
                        status = f"录制中 · {rec['frames']} 帧"
                    elif rec["finishing"]:
                        status = "保存中"
                    elif rec["saved"]:
                        status = f"已保存 · {rec['frames']} 帧"
                    elif rec["error"]:
                        status = "删除失败" if self.session.monitor.writer.discard_requested.is_set() else "录制失败"
                if snapshot["readiness_issues"] and (not rec or rec["saved"] or rec["discarded"]):
                    status = snapshot["readiness_issues"][0]
                if self.session.stop.is_set():
                    status = "读取配置" if self.pending_profile else "断开中"
                self.state.set(self.selection_error or status)
            if self.session.stopped:
                self.session = None
                self.session_ports.clear()
                snapshot = None
        self.apply_pending_profile()
        if self.replay is not None:
            self.state.set("回放")
            self.show_sample(self.replay_data["sample"], {}, self.replay_data["history"], self.replay.get("can_ids"))
        if self.closing and not self.scanning and self.session is None:
            self.root.destroy()
            return
        self.refresh_controls(snapshot)
        self.root.after(90, self.tick)

    def close(self):
        self.closing = True
        self.pause()
        self.stop_seek_repeat()
        if self.session:
            self.session.disconnect()


def main(argv=None):
    parser = argparse.ArgumentParser(description="PiPER 桌面数据采集与回放")
    parser.add_argument(
        "--episode-root",
        default=None,
        help="覆盖录制存储目录（优先级高于 PIPER_EPISODE_ROOT，默认仓库 data/）",
    )
    parser.add_argument(
        "--require-targets",
        action="store_true",
        default=os.environ.get("PIPER_REQUIRE_TARGETS", "").strip().lower() in {"1", "true", "yes"},
        help="正式采集模式：强制要求三相机、双从臂及双主臂目标全部在线且配对",
    )
    args = parser.parse_args(argv)
    store = EpisodeStore(resolve_episode_root(args.episode_root))
    root = tk.Tk()
    try:
        CaptureApp(root, store=store, settings_path=SETTINGS_PATH, require_targets=args.require_targets)
    except (OSError, ValueError) as error:
        messagebox.showerror("PiPER 数据采集", str(error), parent=root)
        root.destroy()
        return 1
    root.mainloop()
