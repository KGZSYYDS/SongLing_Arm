"""Live and recorded joint curves drawn directly in Tk."""

import tkinter as tk

from .sync_monitor import ARM_NAMES


MASTER = "#2464BA"
FOLLOWER = "#117C5C"
AXES = ("J1", "J2", "J3", "J4", "J5", "J6", "夹爪")
SECONDS = 6


class JointCurves(tk.Canvas):
    def __init__(self, parent):
        super().__init__(parent, height=238, background="#F3F5F7", highlightthickness=0)
        self.history = ()
        self.timestamp = 0
        self.bind("<Configure>", lambda _event: self.draw())

    def show(self, history, timestamp):
        if history == self.history and timestamp == self.timestamp:
            return
        self.history = history
        self.timestamp = timestamp
        self.draw()

    def draw(self):
        self.delete("all")
        width, height = self.winfo_width(), self.winfo_height()
        if width < 100 or height < 100:
            return
        cell_width = width / len(AXES)
        cell_height = height / len(ARM_NAMES)
        for row, arm in enumerate(ARM_NAMES):
            for axis, name in enumerate(AXES):
                x, y = axis * cell_width, row * cell_height
                self.draw_axis(arm, axis, name, x, y, cell_width, cell_height)

    def draw_axis(self, arm, axis, name, x, y, width, height):
        left, right = x + 7, x + width - 7
        top, bottom = y + 38, y + height - 10
        self.create_rectangle(x + 2, y + 2, x + width - 2, y + height - 2,
                              fill="#FFFFFF", outline="#D8DEE5")
        self.create_text(left, y + 8, text=name, anchor="nw", fill="#263344")
        series = [
            self.samples(arm, axis, "targets", "target_units"),
            self.samples(arm, axis, "axes", "gripper_units"),
        ]
        units = [points[-1][2] if points else None for points in series]
        values = [[value for _, value, unit in points if value is not None and unit == units[index]]
                  for index, points in enumerate(series)]
        split = all(units) and units[0] != units[1] and all(values)
        self.create_line(left, (top + bottom) / 2, right, (top + bottom) / 2, fill="#DFE5EC")
        for index, color in enumerate((MASTER, FOLLOWER)):
            points = series[index]
            value = points[-1][1] if points else None
            unit = " mm" if units[index] == "mm" else "°"
            label = f"{value:.2f}{unit}" if value is not None else "—"
            label_x, anchor = (left, "nw") if index == 0 else (right, "ne")
            self.create_text(label_x, y + 22, text=label, anchor=anchor, fill=color, font=("TkDefaultFont", 8))
            bounds = values[index] if split else values[0] + values[1]
            if bounds:
                upper = (top + bottom) / 2 if split and index == 1 else top
                lower = (top + bottom) / 2 if split and index == 0 else bottom
                self.draw_line(points, units[index], bounds, left, right, upper + 2, lower - 2, color)

    def samples(self, arm, axis, key, unit_key):
        points = []
        for row in self.history:
            vector = row.get(key, {}).get(arm)
            value = vector[axis] if vector else None
            unit = "deg" if axis < 6 else row.get(unit_key, {}).get(arm)
            points.append((row["time"], value, unit))
        # Keep the last valid unit through a gap, while leaving the data missing.
        last_unit = next((unit for _, value, unit in reversed(points) if value is not None), None)
        if points and points[-1][1] is None:
            points[-1] = (points[-1][0], None, last_unit)
        return points

    def draw_line(self, points, unit, bounds, left, right, top, bottom, color):
        minimum, maximum = min(bounds), max(bounds)
        padding = max((maximum - minimum) * .08, .25)
        minimum, maximum = minimum - padding, maximum + padding
        start = self.timestamp - SECONDS
        line = []
        last_time = None

        def flush():
            if len(line) >= 4:
                self.create_line(*line, fill=color, width=1.5)
            elif line:
                x, y = line
                self.create_oval(x - 1, y - 1, x + 1, y + 1, fill=color, outline=color)
            line.clear()

        for stamp, value, sample_unit in points:
            if value is None or sample_unit != unit or (last_time is not None and stamp - last_time > .25):
                flush()
            if value is not None and sample_unit == unit:
                x = left + min(1, max(0, (stamp - start) / SECONDS)) * (right - left)
                y = bottom - (value - minimum) / (maximum - minimum) * (bottom - top)
                line.extend((x, y))
            last_time = stamp
        flush()
