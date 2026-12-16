"""Windows controls for the PiPER V3 debug session."""

from functools import partial
import tkinter as tk
from tkinter import messagebox, simpledialog, ttk

from piperx_toolkit.runtime.device_mapping import SIDES, fixed_arm_pairs, load_device_settings
from piperx_toolkit.runtime.windows_candle import (
    GROUPS, OFFSETS, STEP_DEGREES, CandleBus, Profile, Session, hex_id,
    load_aliases, load_profiles, save_aliases, save_profiles, scan_adapters, usb_port,
)


ROLES = {"主臂": "leader", "从臂": "follower"}
ROLE_TEXT = {role: label for label, role in ROLES.items()}
OFFSET_TEXT = tuple(f"0x{offset:02X}" for offset in OFFSETS)


class DebugApp:
    def __init__(self, root):
        self.root = root
        self.profiles = load_profiles()
        self.aliases = load_aliases()
        self.pairs = fixed_arm_pairs(load_device_settings())
        self.adapter_choices = {}
        self.active_port = None
        self.session = None
        self.connected = False
        self.closing = False
        self.selected = None
        self.root.title("PiPER 调试台")
        self.root.geometry("780x550")
        self.root.minsize(770, 540)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        root.option_add("*Font", "{Microsoft YaHei UI} 10")
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("Treeview", rowheight=24)
        style.configure("TButton", padding=(7, 3))

        self.adapter = tk.StringVar()
        self.role = tk.StringVar()
        self.offsets = [tk.StringVar() for _ in range(3)]
        self.angles = [tk.StringVar(value="—") for _ in range(6)]
        self.angle_title = tk.StringVar(value="角度（°）")
        self.connection = tk.StringVar(value="未连接")
        self.enable_count = tk.StringVar()
        self.errors = tk.StringVar(value="报错 0")
        self.error_messages = []
        self.buttons = {}
        self.build()
        self.scan()
        self.refresh()
        self.root.after(120, self.tick)

    def button(self, parent, key, label, callback):
        button = ttk.Button(parent, text=label, command=callback)
        self.buttons[key] = button
        return button

    def build(self):
        body = ttk.Frame(self.root, padding=12)
        body.pack(fill="both", expand=True)
        bar = ttk.Frame(body)
        bar.pack(fill="x")
        ttk.Label(bar, text="USB-CAN").pack(side="left")
        self.adapter_box = ttk.Combobox(bar, textvariable=self.adapter, width=18,
                                        postcommand=self.scan, state="readonly")
        self.adapter_box.pack(side="left", padx=(6, 12))
        self.button(bar, "connect", "连接", self.connect).pack(side="left", padx=6)
        self.button(bar, "disconnect", "断开", self.disconnect).pack(side="left")
        self.button(bar, "alias", "设置别名", self.edit_alias).pack(side="left", padx=6)
        ttk.Label(bar, textvariable=self.connection).pack(side="right")

        self.table = ttk.Treeview(body, columns=("alias", "arm", "role", "ids", "state"), show="headings",
                                  height=6, selectmode="browse")
        for key, label, width in (("alias", "别名", 135), ("arm", "机械臂 ID", 110), ("role", "类型", 100),
                                   ("ids", "关节 CAN ID", 200), ("state", "状态", 85)):
            self.table.heading(key, text=label, anchor="w")
            self.table.column(key, width=width, minwidth=width, stretch=key == "ids")
        self.table.pack(fill="x", pady=(10, 8))
        self.table.bind("<<TreeviewSelect>>", self.select_row)

        config = ttk.LabelFrame(body, text="选中机械臂", padding=(8, 5))
        config.pack(fill="x")
        self.form_fields = []
        for column, (label, var, values) in enumerate(zip(
            ("角色", "反馈偏移", "控制偏移", "地址偏移"), (self.role, *self.offsets),
            (tuple(ROLES), OFFSET_TEXT, OFFSET_TEXT, OFFSET_TEXT),
        )):
            config.columnconfigure(column, weight=1)
            ttk.Label(config, text=label).grid(row=0, column=column, sticky="w", padx=(0, 8))
            field = ttk.Combobox(config, textvariable=var, values=values, width=8, state="readonly")
            field.grid(row=1, column=column, sticky="ew", padx=(0, 8))
            self.form_fields.append(field)
        self.button(config, "control", "控制此臂", self.toggle_control).grid(row=0, column=4, sticky="ew")
        self.button(config, "write", "写入", self.write_profile).grid(row=1, column=4, sticky="ew")

        joints = ttk.LabelFrame(body, text="关节点动", padding=(8, 5))
        joints.pack(fill="x", pady=(8, 0))
        ttk.Label(joints, textvariable=self.angle_title).grid(row=0, column=0, sticky="w")
        self.jog_buttons = []
        for axis, angle in enumerate(self.angles):
            col = axis + 1
            joints.columnconfigure(col, weight=1)
            ttk.Label(joints, text=f"J{col}").grid(row=0, column=col)
            ttk.Label(joints, textvariable=angle, width=8, anchor="center").grid(row=1, column=col, pady=3)
            for row, sign, delta in ((2, "−", -STEP_DEGREES), (3, "+", STEP_DEGREES)):
                button = ttk.Button(joints, text=sign, width=4,
                                    command=lambda i=axis, step=delta: self.submit("nudge", (i, step)))
                button.grid(row=row, column=col, pady=2)
                self.jog_buttons.append(button)
        ttk.Label(joints, text=f"±{STEP_DEGREES:g}°").grid(row=2, column=0, rowspan=2, sticky="w")

        actions = ttk.Frame(body)
        actions.pack(fill="x", pady=(8, 0))
        self.button(actions, "enable", "使能", lambda: self.submit("enable")).pack(side="left")
        ttk.Label(actions, textvariable=self.enable_count, width=4, anchor="center").pack(side="left")
        self.button(actions, "disable", "失能", self.disable).pack(side="left")
        self.button(actions, "home", "回零", self.home).pack(side="left", padx=6)
        self.button(actions, "resume", "恢复联动", self.resume_master).pack(side="left")
        self.button(actions, "emergency", "急停", lambda: self.submit("emergency")).pack(side="left", padx=6)
        ttk.Button(actions, textvariable=self.errors, command=self.show_errors).pack(side="right")

    def show_errors(self):
        view = self.snapshot()
        messages = [f"CAN · {view.get('errors', 0)}", *self.error_messages[-8:]]
        messagebox.showinfo("报错", "\n".join(messages), parent=self.root)

    def scan(self):
        try:
            adapters = {usb_port(adapter, index): index for index, adapter in enumerate(scan_adapters())}
        except (OSError, ValueError, RuntimeError) as error:
            self.error_messages.append(str(error))
            return
        previous = self.adapter_choices.get(self.adapter.get())
        self.adapter_choices = {}
        fixed_ports = {pair.port for pair in self.pairs.values()}
        for side, pair in self.pairs.items():
            index = adapters.get(pair.port)
            label = f"{SIDES[side]}主从 · " + (f"CAN {index}" if index is not None else "未接")
            self.adapter_choices[label] = pair.port
        for port, index in adapters.items():
            if port not in fixed_ports:
                self.adapter_choices[f"CAN {index}"] = port
        self.adapter_box.configure(values=tuple(self.adapter_choices))
        preferred = previous or next(iter(adapters), None)
        choice = next((label for label, port in self.adapter_choices.items() if port == preferred),
                      next(iter(self.adapter_choices), ""))
        self.adapter.set(choice)

    def connect(self):
        if self.session is not None:
            return
        port = self.adapter_choices.get(self.adapter.get())
        if port is None:
            self.scan()
            port = self.adapter_choices.get(self.adapter.get())
        try:
            entry = next(((index, adapter) for index, adapter in enumerate(scan_adapters())
                          if usb_port(adapter, index) == port), None)
        except (OSError, ValueError, RuntimeError) as error:
            self.error_messages.append(str(error))
            return
        if entry is None:
            self.error_messages.append("找不到所选 USB-CAN")
            return
        index, adapter = entry
        self.error_messages.clear()
        self.active_port = port
        self.session = Session(index, self.profiles, bus_factory=partial(CandleBus, device=adapter))
        self.connection.set("连接中")
        self.refresh()
        self.session.thread.start()

    def disconnect(self):
        if self.session:
            self.session.stop.set()
            self.connection.set("断开中")
            self.refresh()

    def close(self):
        self.closing = True
        self.disconnect()

    def snapshot(self):
        if self.connected and self.session:
            return self.session.snapshot or {}
        return {}

    def select_row(self, _event):
        selection = self.table.selection()
        arm_id = int(selection[0], 16) if selection else None
        if arm_id != self.selected:
            self.selected = arm_id
            self.load_form()
            self.refresh()

    def edit_alias(self):
        arm_id = self.selected
        if arm_id is None:
            return
        name = simpledialog.askstring(
            f"别名 · {hex_id(arm_id)}", "别名", initialvalue=self.aliases.get(arm_id, ""), parent=self.root,
        )
        if name is None:
            return
        try:
            aliases = load_aliases()
            if name.strip():
                aliases[arm_id] = name.strip()
            else:
                aliases.pop(arm_id, None)
            save_aliases(aliases)
        except (OSError, ValueError) as error:
            self.error_messages.append(str(error))
        else:
            self.aliases = aliases
        self.refresh()

    def load_form(self):
        profile = self.profiles.get(self.selected)
        if self.selected is None:
            self.role.set("")
            values = ("", "", "")
        elif profile is not None:
            self.role.set(ROLE_TEXT[profile.role])
            values = tuple(f"0x{offset:02X}" for offset in (profile.feedback, profile.control, profile.linkage))
        else:
            role, offset, _ = GROUPS[self.selected]
            self.role.set(ROLE_TEXT[role])
            group_offset = f"0x{offset:02X}"
            values = (group_offset, "", "") if role == "follower" else ("", "", group_offset)
        for field, value in zip(self.offsets, values):
            field.set(value)

    def write_profile(self):
        try:
            args = [int(field.get(), 16) for field in self.offsets]
            profile = Profile(ROLES[self.role.get()], *args)
        except (KeyError, ValueError):
            return
        self.submit("write_profile", profile)

    def disable(self):
        self.confirm_action("失能", "机械臂已支撑？", "disable")

    def home(self):
        role = GROUPS[self.selected][0]
        self.confirm_action("回零", "运动区域无障碍？", "master_home" if role == "leader" else "zero")

    def toggle_control(self):
        control_id = self.snapshot().get("control_id")
        if control_id is None:
            self.confirm_action("控制此臂", "总线仅连接目标臂？", "start_control")
        else:
            self.submit("stop_control", arm_id=control_id)

    def resume_master(self):
        control_id = self.snapshot().get("control_id")
        if control_id is not None:
            self.submit("master_resume", arm_id=control_id)

    def confirm_action(self, title, prompt, action):
        session, arm_id = self.session, self.selected
        confirmed = messagebox.askyesno(f"{title} · {hex_id(arm_id)}", prompt, parent=self.root)
        if confirmed and self.session is session and self.selected == arm_id:
            self.submit(action)

    def submit(self, action, value=None, arm_id=None):
        target = self.selected if arm_id is None else arm_id
        if self.connected and self.session and target is not None and not self.session.stop.is_set():
            self.session.actions.put((action, target, value))

    def refresh(self):
        view = self.snapshot()
        rows = dict(view.get("rows", {}))
        for arm_id in sorted(view.get("silent_leaders", ())):
            rows[arm_id] = None
        present = view.get("present", set())
        control_id = view.get("control_id")
        column_ids = {hex_id(arm_id) for arm_id in rows}
        existing = set(self.table.get_children())
        for removed in existing - column_ids:
            self.table.delete(removed)
        for arm_id, values in rows.items():
            role, _, ids = GROUPS[arm_id]
            key = hex_id(arm_id)
            kind = "联动指令" if role == "leader" else "关节反馈"
            for side, pair in self.pairs.items():
                if pair.port == self.active_port and arm_id in (pair.leader, pair.follower):
                    kind = f"{SIDES[side]}主臂" if arm_id == pair.leader else f"{SIDES[side]}从臂"
                    break
            if arm_id not in present:
                state = "指令静默"
            else:
                state = "控制中" if arm_id == control_id else "在线" if values is not None else "待反馈"
            row = self.aliases.get(arm_id, ""), key, kind, " / ".join(map(hex_id, ids)), state
            if key in existing:
                self.table.item(key, values=row)
            else:
                self.table.insert("", "end", iid=key, values=row)
        if self.connected:
            online_ids = tuple(hex_id(arm_id) for arm_id, angles in rows.items() if angles is not None)
            self.session.displayed_groups = self.table.get_children(), online_ids
        if self.selected not in rows:
            self.selected = control_id if control_id in rows else next((key for key in rows if key in present), None)
            self.load_form()
            if self.selected is not None:
                self.table.selection_set(hex_id(self.selected))
        angles = rows.get(self.selected)
        for field, value in zip(self.angles, angles if angles is not None else [None] * 6):
            field.set("—" if value is None else f"{value:.2f}")
        role = GROUPS[self.selected][0] if self.selected is not None else None
        self.angle_title.set("联动目标（°）" if role == "leader" else "角度（°）")
        live = bool(self.connected and self.session and not self.session.stop.is_set())
        selected_control = live and control_id is not None and control_id == self.selected
        target = selected_control and present == {self.selected} and angles is not None
        busy = view.get("busy", False)
        enabled = sum(value is True for value in view.get("enabled", []))
        follower = target and role == "follower"
        configured = follower and self.selected in self.profiles
        ready = configured and enabled == 6 and not busy
        leader = target and role == "leader"
        self.enable_count.set(f"{enabled}/6" if follower else "")
        self.errors.set(f"报错 {view.get('errors', 0) + len(self.error_messages)}")
        self.adapter_box.configure(state="disabled" if self.session else "readonly")
        self.buttons["control"].configure(text="控制此臂" if control_id is None else "退出控制")
        for field in self.form_fields:
            field.configure(state="readonly" if target and not busy else "disabled")
        allowed = {
            "connect": not self.session,
            "disconnect": self.session and not self.session.stop.is_set(),
            "alias": live and self.selected in rows,
            "control": live and not busy and (
                control_id is not None or present == {self.selected}
            ),
            "write": target and not busy and all(field.get() for field in self.offsets),
            "enable": configured and not busy,
            "disable": follower and not busy,
            "home": ready or (leader and not busy),
            "resume": live and control_id is not None and not busy and (
                leader or (control_id == view.get("homed_leader") and not present)
            ),
            "emergency": configured,
        }
        for key, state in allowed.items():
            self.buttons[key].configure(state="normal" if state else "disabled")
        for button in self.jog_buttons:
            button.configure(state="normal" if ready else "disabled")

    def tick(self):
        if self.session:
            while not self.session.messages.empty():
                kind, value = self.session.messages.get_nowait()
                if kind == "connected":
                    self.connected = True
                    self.connection.set("已连接")
                elif kind == "error":
                    self.error_messages.append(value)
                elif kind == "fatal":
                    self.error_messages.append(value)
                    self.connection.set("连接中断" if self.connected else "连接失败")
                elif kind == "profiles":
                    self.profiles = value
                    self.load_form()
                    try:
                        save_profiles(self.profiles)
                    except OSError as error:
                        self.error_messages.append(str(error))
                elif kind == "closed":
                    self.connected = False
                    self.session = None
                    self.active_port = None
                    if self.connection.get() == "断开中":
                        self.connection.set("未连接")
                    break
        if self.closing and not self.session:
            self.root.destroy()
            return
        self.refresh()
        self.root.after(120, self.tick)


def main():
    root = tk.Tk()
    try:
        DebugApp(root)
    except (OSError, ValueError) as error:
        messagebox.showerror("PiPER 调试台", str(error), parent=root)
        root.destroy()
        return 1
    root.mainloop()
    return 0
