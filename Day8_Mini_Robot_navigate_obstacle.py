# Lab Mini Task - Robot navigates an obstacle course
import math
import heapq
import random
import tkinter as tk
from tkinter import ttk, messagebox

TITLE = " Day8 Mini Task: Obstacle Course"

ARENA = 200.0          # arena is ARENA x ARENA cm
ROBOT_R = 7.0          # robot body radius
OBST_R = 15.0          # every obstacle is a circle of this radius
MARGIN = 6.0           # extra safety space kept around obstacles
GOAL_R = 10.0          # size of the goal zone
GOAL_STOP = 8.0        # robot stops when this close to the goal
TIME_LIMIT = 90.0      # seconds per attempt
MAX_ATTEMPTS = 3
SENSOR_RANGE = 80.0    # range sensor (cm)
DT = 0.05              # simulation step (s)
ACCEL = 160.0          # cm/s^2
MAX_TURN = 3.5         # rad/s

DEFAULT_START = (12.0, 12.0)
DEFAULT_GOAL = (182.0, 178.0)
DEFAULT_OBSTACLES = [(60, 55), (105, 100), (160, 80), (40, 125), (110, 180), (165, 130)]

PRESETS = {
    "2. Preset A - Scattered": dict(
        start=(12, 12), goal=(182, 178),
        obstacles=[(55, 60), (105, 100), (150, 60), (155, 135), (45, 130), (100, 170)]),
    "3. Preset B - Gap run": dict(
        start=(14, 100), goal=(186, 100),
        obstacles=[(100, 25), (100, 55), (100, 85), (100, 150), (100, 180), (55, 140), (150, 45)]),
}

BG, CARD = "white", "aliceblue"
TEXT, MUTED = "gray15", "slategray"
ACCENT, GOOD, WARN, BAD = "dodgerblue3", "forestgreen", "darkorange3", "firebrick"
GRID, BORDER = "gray90", "gray25"
OBST, OBST_RIM = "gray17", "gray17"
START_COL, GOAL_COL = "seagreen", "crimson"
TRAIL_COL, PLAN_COL = "royalblue", "lightsteelblue"


def dist(a, b):
    return math.hypot(b[0] - a[0], b[1] - a[1])


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def clip(v, lo, hi):
    return max(lo, min(hi, v))


class Course:
    # Start, goal, circular obstacles and a smooth planned path.
    def __init__(self, name, start, goal, obstacle_xy):
        self.name = name
        self.start, self.goal = tuple(start), tuple(goal)
        self.obstacles = [(float(o[0]), float(o[1]), float(o[2]) if len(o) > 2 else OBST_R)
                          for o in obstacle_xy]
        self.path, self.waypoints, self.plan_error = None, [], ""
        self._plan()

    def gap(self, x, y):
        if not self.obstacles:
            return float("inf")
        return min(math.hypot(x - ox, y - oy) - r for ox, oy, r in self.obstacles)

    def free(self, x, y, need):
        # keep the robot off the walls, except near start/goal (they may sit on an edge)
        pad = ROBOT_R if min(dist((x, y), self.start), dist((x, y), self.goal)) > 25 else 0.0
        return pad <= x <= ARENA - pad and pad <= y <= ARENA - pad and self.gap(x, y) >= need

    def visible(self, p, q, need, step=1.0):
        n = max(1, int(dist(p, q) / step))
        return all(self.free(p[0] + (q[0] - p[0]) * i / n, p[1] + (q[1] - p[1]) * i / n, need)
                   for i in range(n + 1))

    def ray(self, x, y, ang, max_range=SENSOR_RANGE):
        # exact distance from (x, y) along `ang` to the first obstacle
        dx, dy = math.cos(ang), math.sin(ang)
        best = max_range
        for ox, oy, r in self.obstacles:
            cx, cy = ox - x, oy - y
            proj = cx * dx + cy * dy
            if proj < 0:
                continue
            perp2 = cx * cx + cy * cy - proj * proj
            if perp2 > r * r:
                continue
            best = min(best, max(0.0, proj - math.sqrt(r * r - perp2)))
        return best

    def _plan(self):
        # A* on inflated map -> line-of-sight shortcut -> corner smoothing
        need, res = ROBOT_R + MARGIN, 2.0
        n = int(ARENA / res) + 1
        cell = lambda p: (round(p[0] / res), round(p[1] / res))
        pos = lambda c: (c[0] * res, c[1] * res)
        blocked = lambda c: not (0 <= c[0] < n and 0 <= c[1] < n) or not self.free(*pos(c), need)
        s, g = cell(self.start), cell(self.goal)
        if blocked(s):
            self.plan_error = "Start is too close to an obstacle."
            return
        if blocked(g):
            self.plan_error = "Goal is too close to an obstacle."
            return
        moves = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
        openq, came, cost = [(0, s)], {}, {s: 0.0}
        found = False
        while openq:
            _, cur = heapq.heappop(openq)
            if cur == g:
                found = True
                break
            for dx, dy in moves:
                nb = (cur[0] + dx, cur[1] + dy)
                if blocked(nb):
                    continue
                c = cost[cur] + math.hypot(dx, dy)
                if c < cost.get(nb, 1e18):
                    cost[nb], came[nb] = c, cur
                    heapq.heappush(openq, (c + math.hypot(g[0] - nb[0], g[1] - nb[1]), nb))
        if not found:
            self.plan_error = "No safe route exists - obstacles block the way."
            return
        raw = [g]
        while raw[-1] in came:
            raw.append(came[raw[-1]])
        raw = [pos(c) for c in raw[::-1]]
        raw[0], raw[-1] = self.start, self.goal
        poly, i = [raw[0]], 0
        while i < len(raw) - 1:
            j = len(raw) - 1
            while j > i + 1 and not self.visible(raw[i], raw[j], need):
                j -= 1
            poly.append(raw[j])
            i = j
        self.waypoints = poly
        best = self._resample(poly)
        need_s = ROBOT_R + 0.6 * MARGIN
        for rounds in range(1, 6):
            cand = self._resample(self._chaikin(poly, rounds))
            if all(self.free(x, y, need_s) for x, y in cand):
                best = cand
            else:
                break
        self.path = best

    @staticmethod
    def _chaikin(pts, rounds):
        for _ in range(rounds):
            new = [pts[0]]
            for a, b in zip(pts, pts[1:]):
                new.append((0.75 * a[0] + 0.25 * b[0], 0.75 * a[1] + 0.25 * b[1]))
                new.append((0.25 * a[0] + 0.75 * b[0], 0.25 * a[1] + 0.75 * b[1]))
            new.append(pts[-1])
            pts = new
        return pts

    @staticmethod
    def _resample(pts, ds=2.0):
        out, carry = [pts[0]], 0.0
        for a, b in zip(pts, pts[1:]):
            seg = dist(a, b)
            if seg < 1e-9:
                continue
            d = ds - carry
            while d <= seg:
                t = d / seg
                out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
                d += ds
            carry = seg - (d - ds)
        if dist(out[-1], pts[-1]) > 1e-6:
            out.append(pts[-1])
        return out


def random_course(rng=None):
    rng = rng or random.Random()
    while True:
        n = rng.randint(5, 8)
        obs, tries = [], 0
        while len(obs) < n and tries < 2000:
            tries += 1
            x, y, r = rng.uniform(25, 175), rng.uniform(25, 175), rng.uniform(13, 19)
            if dist((x, y), DEFAULT_START) < 55 or dist((x, y), DEFAULT_GOAL) < 55:
                continue
            if any(dist((x, y), (o[0], o[1])) < r + o[2] + 26 for o in obs):
                continue
            obs.append((round(x), round(y), round(r)))
        c = Course("Random", DEFAULT_START, DEFAULT_GOAL, obs)
        if c.path:
            return c


class Sim:
    def __init__(self, course, vmax=30.0, noise=0.0, follow=True, rng=None):
        self.course, self.vmax, self.noise, self.follow = course, vmax, noise, follow
        self.rng = rng or random.Random()
        self.reset()

    def reset(self):
        c = self.course
        self.x, self.y = c.start
        ref = c.path[min(8, len(c.path) - 1)] if c.path else c.goal
        self.theta = math.atan2(ref[1] - self.y, ref[0] - self.x)
        self.v, self.t, self.hits = 0.0, 0.0, 0
        self.in_contact, self.finished = False, False
        self.status = "Running"
        self.idx, self.was_following = 0, False
        self.reached_wp = set()
        self.ahead = SENSOR_RANGE

    @property
    def to_goal(self):
        return dist((self.x, self.y), self.course.goal)

    def _read(self, ang):
        d = self.course.ray(self.x, self.y, ang)
        if self.noise > 0:
            d = clip(d + self.rng.gauss(0, self.noise), 0, SENSOR_RANGE)
        return d

    def step(self):
        if self.finished:
            return
        c, goal = self.course, self.course.goal
        pos = (self.x, self.y)
        d_goal = self.to_goal
        self.ahead = self._read(self.theta)
        for k, p in enumerate(c.waypoints):
            if dist(pos, p) < 15:
                self.reached_wp.add(k)
        if self.follow and c.path:                     # waypoint following (pure pursuit)
            path = c.path
            if not self.was_following:
                self.idx = min(range(len(path)), key=lambda k: dist(pos, path[k]))
            self.was_following = True
            for k in range(self.idx, min(self.idx + 40, len(path))):
                if dist(pos, path[k]) < dist(pos, path[self.idx]):
                    self.idx = k
            tgt = path[-1]
            for k in range(self.idx, len(path)):
                if dist(pos, path[k]) >= 25:
                    tgt = path[k]
                    break
            alpha = wrap(math.atan2(tgt[1] - self.y, tgt[0] - self.x) - self.theta)
            curv = 2 * math.sin(alpha) / max(dist(pos, tgt), 1e-3)
            if abs(alpha) > math.radians(80):
                v_cmd, w = 0.0, math.copysign(3.0, alpha)
            else:
                v_cmd = self.vmax / (1 + 250 * abs(curv))
                w = self.v * curv if self.v > 2 else 2.0 * alpha
        else:                                          # reactive (sensors only)
            self.was_following = False
            left = self._read(self.theta + math.radians(40))
            right = self._read(self.theta - math.radians(40))
            err = wrap(math.atan2(goal[1] - self.y, goal[0] - self.x) - self.theta)
            if self.ahead < 45 or left < 24 or right < 24:
                v_cmd = 0.45 * self.vmax
                w = 2.5 if left > right else -2.5
            else:
                v_cmd = self.vmax * max(0.3, math.cos(err))
                w = 3.0 * err
        v_cmd = min(v_cmd, 10 + 1.4 * d_goal)          # ease into the goal
        if self.ahead < 14:                            # safety layer
            v_cmd = min(v_cmd, 6.0)
        w = clip(w, -MAX_TURN, MAX_TURN)
        self.v += clip(v_cmd - self.v, -ACCEL * DT, ACCEL * DT)
        self.theta = wrap(self.theta + w * DT)
        self.x += self.v * math.cos(self.theta) * DT
        self.y += self.v * math.sin(self.theta) * DT
        self.t += DT
        # arena walls + obstacle contact (push out, count each new touch as one hit)
        self.x, self.y = clip(self.x, 0, ARENA), clip(self.y, 0, ARENA)
        touching = False
        for ox, oy, r in c.obstacles:
            d = math.hypot(self.x - ox, self.y - oy)
            if d < r + ROBOT_R:
                touching = True
                if d < 1e-6:
                    d, ux, uy = 1e-6, 1.0, 0.0
                else:
                    ux, uy = (self.x - ox) / d, (self.y - oy) / d
                self.x, self.y = ox + ux * (r + ROBOT_R), oy + uy * (r + ROBOT_R)
        if touching and not self.in_contact:
            self.hits += 1
        self.in_contact = touching
        if self.to_goal < GOAL_STOP:
            self.status, self.finished, self.v = "Goal reached", True, 0.0
        elif self.t >= TIME_LIMIT:
            self.status, self.finished, self.v = "Time out", True, 0.0

    def stop(self):
        if not self.finished:
            self.status, self.finished, self.v = "Stopped", True, 0.0

    def score(self):
        reached = self.status == "Goal reached"
        goal_pts = 40.0 if reached else 0.0
        hit_pts = max(0.0, 30.0 - 10.0 * self.hits)
        time_pts = 15.0 * clip((TIME_LIMIT - self.t) / (TIME_LIMIT - 30.0), 0, 1) if reached else 0.0
        pos_pts = 10.0 * clip((40.0 - self.to_goal) / 30.0, 0, 1)
        total = goal_pts + hit_pts + time_pts + pos_pts
        return dict(total=round(total), goal=goal_pts, hits_pts=hit_pts, time_pts=round(time_pts, 1),
                    pos_pts=round(pos_pts, 1), hits=self.hits, time=self.t,
                    final=(self.x, self.y), reached=reached)


class SetupDialog(tk.Toplevel):
    # Pop-up where the user types start, goal, number of obstacles and their positions.
    def __init__(self, parent, start, goal, obstacles):
        super().__init__(parent)
        self.title("Course inputs")
        self.configure(bg=BG, padx=18, pady=16)
        self.resizable(False, False)
        self.transient(parent)
        self.result = None
        lab = dict(bg=BG, fg=TEXT, font=("Segoe UI", 10))
        ent = dict(bg="white", fg=TEXT, insertbackground=TEXT, relief="solid", bd=1, width=8,
                   font=("Courier New", 11))
        tk.Label(self, text="Set up your obstacle course", bg=BG, fg=ACCENT,
                 font=("Segoe UI Semibold", 14)).grid(row=0, column=0, columnspan=3, sticky="w")
        tk.Label(self, text=f"Arena is 0 - {ARENA:.0f} cm in both X and Y.", bg=BG, fg=MUTED,
                 font=("Segoe UI", 9)).grid(row=1, column=0, columnspan=3, sticky="w", pady=(0, 10))
        self.e = {}
        for r, (label, key, val) in enumerate([
                ("Start position (x y)", "start", start), ("Goal position (x y)", "goal", goal)], start=2):
            tk.Label(self, text=label, **lab).grid(row=r, column=0, sticky="w", pady=4)
            ex, ey = tk.Entry(self, **ent), tk.Entry(self, **ent)
            ex.insert(0, f"{val[0]:g}")
            ey.insert(0, f"{val[1]:g}")
            ex.grid(row=r, column=1, padx=(10, 4))
            ey.grid(row=r, column=2)
            self.e[key] = (ex, ey)
        tk.Label(self, text="Number of obstacles", **lab).grid(row=4, column=0, sticky="w", pady=4)
        self.n_entry = tk.Entry(self, **ent)
        self.n_entry.insert(0, str(len(obstacles)))
        self.n_entry.grid(row=4, column=1, padx=(10, 4))
        tk.Label(self, text="Obstacle positions - one 'x y' per line", **lab).grid(
            row=5, column=0, columnspan=3, sticky="w", pady=(10, 2))
        self.text = tk.Text(self, width=30, height=8, bg="white", fg=TEXT, insertbackground=TEXT,
                            relief="solid", bd=1, font=("Courier New", 11))
        self.text.insert("1.0", "\n".join(f"{o[0]:g} {o[1]:g}" for o in obstacles))
        self.text.grid(row=6, column=0, columnspan=3, sticky="ew")
        self.err = tk.Label(self, text="", bg=BG, fg=GOAL_COL, font=("Segoe UI", 9),
                            wraplength=330, justify="left")
        self.err.grid(row=7, column=0, columnspan=3, sticky="w", pady=(8, 0))
        row = tk.Frame(self, bg=BG)
        row.grid(row=8, column=0, columnspan=3, sticky="e", pady=(10, 0))
        tk.Button(row, text="Cancel", command=self.destroy, bg=CARD, fg=TEXT, relief="flat",
                  padx=14, pady=5, bd=0, font=("Segoe UI", 10)).pack(side="left", padx=6)
        tk.Button(row, text="Load course", command=self._ok, bg=ACCENT, fg="white", relief="flat",
                  padx=14, pady=5, bd=0, font=("Segoe UI Semibold", 10)).pack(side="left")
        self.bind("<Return>", lambda _e: self._ok())
        self.update_idletasks()
        self.geometry(f"+{parent.winfo_rootx() + 80}+{parent.winfo_rooty() + 60}")
        self.wait_visibility()
        self.grab_set()

    def _num_pair(self, key, name):
        try:
            x, y = float(self.e[key][0].get()), float(self.e[key][1].get())
        except ValueError:
            raise ValueError(f"{name}: please type two numbers.")
        if not (0 <= x <= ARENA and 0 <= y <= ARENA):
            raise ValueError(f"{name} must be inside the arena (0 - {ARENA:.0f}).")
        return x, y

    def _ok(self):
        try:
            start, goal = self._num_pair("start", "Start"), self._num_pair("goal", "Goal")
            if dist(start, goal) < 30:
                raise ValueError("Start and goal are too close together.")
            try:
                n = int(float(self.n_entry.get()))
            except ValueError:
                raise ValueError("Number of obstacles must be a whole number.")
            if not 0 <= n <= 20:
                raise ValueError("Number of obstacles must be between 0 and 20.")
            lines = [l.replace(",", " ").split() for l in self.text.get("1.0", "end").splitlines() if l.strip()]
            if len(lines) != n:
                raise ValueError(f"You said {n} obstacles but typed {len(lines)} positions.")
            obs = []
            for i, parts in enumerate(lines, 1):
                if len(parts) != 2:
                    raise ValueError(f"Obstacle {i}: type exactly two numbers 'x y'.")
                try:
                    x, y = float(parts[0]), float(parts[1])
                except ValueError:
                    raise ValueError(f"Obstacle {i}: numbers only.")
                if not (0 <= x <= ARENA and 0 <= y <= ARENA):
                    raise ValueError(f"Obstacle {i} must be inside the arena.")
                obs.append((x, y))
            problem = Course("check", start, goal, obs).plan_error
            if problem:
                raise ValueError(problem + " Move the start, goal or an obstacle.")
        except ValueError as exc:
            self.err.config(text=str(exc))
            return
        self.result = (start, goal, obs)
        self.destroy()


ML, MT, S, MB, MR = 44, 14, 560, 34, 14      # canvas margins (px) and arena size in px
MONO = ("Courier New", 10)


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(TITLE)
        self.configure(bg=BG)
        self.resizable(False, False)
        self.custom = dict(start=DEFAULT_START, goal=DEFAULT_GOAL, obstacles=list(DEFAULT_OBSTACLES))
        self.course, self.sim, self.attempt, self.last_pt = None, None, 0, None
        self.records = [None] * MAX_ATTEMPTS
        self.var_follow = tk.BooleanVar(value=True)
        self.var_speed = tk.DoubleVar(value=30)
        self.var_noise = tk.DoubleVar(value=0)
        self.course_names = ["1. Custom (my inputs)"] + list(PRESETS) + ["4. Random (bonus)"]
        self.var_course = tk.StringVar(value=self.course_names[0])
        self.prev_choice = self.course_names[0]
        self._build_ui()
        self.after(150, self._startup)
        self.after(20, self._tick)

    def _btn(self, parent, text, cmd, bg):
        return tk.Button(parent, text=text, command=cmd, bg=bg, fg=TEXT, relief="flat", bd=0,
                         activebackground="#dbe7fb", activeforeground=TEXT, cursor="hand2",
                         font=("Segoe UI", 9), padx=6, pady=4, highlightthickness=1,
                         highlightbackground="#d5dce8")

    def _slider(self, parent, text, var, lo, hi, res, fmt):
        lbl = tk.Label(parent, text=text, bg=BG, fg=TEXT, font=("Segoe UI", 9))
        lbl.pack(anchor="w", pady=(6, 0))
        tk.Scale(parent, variable=var, from_=lo, to=hi, resolution=res, orient="horizontal",
                 showvalue=False, bg=BG, troughcolor="#d5dce8", highlightthickness=0, bd=0,
                 activebackground=ACCENT, sliderrelief="flat", length=250,
                 command=lambda v: lbl.config(text=fmt % float(v))).pack(anchor="w")

    def _build_ui(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TCombobox", fieldbackground="white", background=CARD, foreground=TEXT,
                        arrowcolor=TEXT, bordercolor="#c5cddb", lightcolor="white", darkcolor="white")
        style.map("TCombobox", fieldbackground=[("readonly", "white")], foreground=[("readonly", TEXT)])
        style.configure("TSeparator", background="#d5dce8")
        left = tk.Frame(self, bg=BG)
        left.pack(side="left", padx=(12, 6), pady=12)
        self.canvas = tk.Canvas(left, width=ML + S + MR, height=MT + S + MB, bg=BG, highlightthickness=0)
        self.canvas.pack()
        right = tk.Frame(self, bg=BG)
        right.pack(side="left", fill="y", padx=(6, 16), pady=12)
        tk.Label(right, text="Course:", bg=BG, fg=TEXT, font=("Segoe UI Semibold", 10)).pack(anchor="w")
        self.combo = ttk.Combobox(right, textvariable=self.var_course, values=self.course_names,
                                  state="readonly", font=("Segoe UI", 10), width=26)
        self.combo.pack(anchor="w", pady=(2, 4))
        self.combo.bind("<<ComboboxSelected>>", self._on_course_choice)
        row = tk.Frame(right, bg=BG)
        row.pack(fill="x", pady=(0, 4))
        self._btn(row, "Edit inputs...", self._edit_inputs, CARD).pack(side="left", expand=True, fill="x", padx=(0, 3))
        self._btn(row, "New random", self._new_random, CARD).pack(side="left", expand=True, fill="x", padx=(3, 0))
        tk.Checkbutton(right, text="Follow waypoints", variable=self.var_follow, bg=BG, fg=TEXT,
                       activebackground=BG, selectcolor="white", font=("Segoe UI", 10),
                       command=self._on_toggle).pack(anchor="w")
        ttk.Separator(right, orient="horizontal").pack(fill="x", pady=8)
        for text, cmd, col in (("Attempt finished", self._finish, "#e3f6e8"),
                               ("Retry this attempt", self._retry, CARD),
                               ("Next attempt", self._next, "#e3eefc"),
                               ("Reset all attempts", self._reset_all, "#fde8e8")):
            self._btn(right, text, cmd, col).pack(fill="x", pady=2)
        self._slider(right, "Speed  (30 cm/s)", self.var_speed, 10, 60, 1, "Speed  (%.0f cm/s)")
        self._slider(right, "Sensor noise (cm)   (0.0)", self.var_noise, 0, 5, 0.1, "Sensor noise (cm)   (%.1f)")
        ttk.Separator(right, orient="horizontal").pack(fill="x", pady=8)
        grid = tk.Frame(right, bg=BG)
        grid.pack(anchor="w")
        names = [("Attempt", "attempt"), ("Status", "status"), ("Time", "time"), ("x", "x"), ("y", "y"),
                 ("Heading", "head"), ("Ahead", "ahead"), ("To goal", "togoal"), ("Waypoint", "wp"),
                 ("Hits", "hits")]
        self.sv, self.val_labels = {}, {}
        for r, (k, key) in enumerate(names):
            tk.Label(grid, text=f"{k:<8}:", bg=BG, fg=TEXT, font=MONO, anchor="w").grid(row=r, column=0, sticky="w")
            self.sv[key] = tk.StringVar(value="")
            lbl = tk.Label(grid, textvariable=self.sv[key], bg=BG, fg=TEXT, font=MONO, anchor="w")
            lbl.grid(row=r, column=1, sticky="w")
            self.val_labels[key] = lbl
        ttk.Separator(right, orient="horizontal").pack(fill="x", pady=8)
        self.score_var = tk.StringVar(value="")
        tk.Label(right, textvariable=self.score_var, bg=BG, fg=TEXT, font=MONO, justify="left",
                 anchor="w").pack(anchor="w")

    def px(self, x):
        return ML + x * S / ARENA

    def py(self, y):
        return MT + (ARENA - y) * S / ARENA

    def pr(self, r):
        return r * S / ARENA

    def _circle(self, x, y, r):
        return (self.px(x) - self.pr(r), self.py(y) - self.pr(r),
                self.px(x) + self.pr(r), self.py(y) + self.pr(r))

    def _startup(self):
        if not self._open_dialog():
            self.var_course.set(self.course_names[1])
            self._load(self._preset_course(self.course_names[1]))
        self.prev_choice = self.var_course.get()

    def _open_dialog(self):
        d = SetupDialog(self, self.custom["start"], self.custom["goal"], self.custom["obstacles"])
        self.wait_window(d)
        if d.result is None:
            return False
        start, goal, obs = d.result
        self.custom = dict(start=start, goal=goal, obstacles=obs)
        self.var_course.set(self.course_names[0])
        self._load(Course("Custom", start, goal, obs))
        return True

    def _preset_course(self, name):
        p = PRESETS[name]
        return Course(name, p["start"], p["goal"], p["obstacles"])

    def _on_course_choice(self, _e=None):
        choice = self.var_course.get()
        ok = True
        if choice == self.course_names[0]:
            ok = self._open_dialog()
        elif choice in PRESETS:
            self._load(self._preset_course(choice))
        else:
            self._load(random_course())
        if ok:
            self.prev_choice = self.var_course.get()
        else:
            self.var_course.set(self.prev_choice)

    def _edit_inputs(self):
        self._open_dialog()
        self.prev_choice = self.var_course.get()

    def _new_random(self):
        self.var_course.set(self.course_names[-1])
        self.prev_choice = self.course_names[-1]
        self._load(random_course())

    def _load(self, course):
        self.course = course
        if course.plan_error:
            messagebox.showwarning("Planner", course.plan_error + "\nThe robot will use sensors only.")
            self.var_follow.set(False)
        self.records = [None] * MAX_ATTEMPTS
        self.attempt = 0
        self._draw_static()
        self._new_attempt()

    def _new_attempt(self):
        self.sim = Sim(self.course, self.var_speed.get(), self.var_noise.get(), self.var_follow.get())
        self.canvas.delete("trail")
        self.last_pt = (self.sim.x, self.sim.y)
        self._draw_robot()
        self._update_ui()

    def _draw_static(self):
        c, course = self.canvas, self.course
        c.delete("all")
        c.create_rectangle(ML, MT, ML + S, MT + S, fill="white", outline=BORDER, width=2)
        for v in range(0, int(ARENA) + 1, 25):
            if 0 < v < ARENA:
                c.create_line(self.px(v), MT, self.px(v), MT + S, fill=GRID)
                c.create_line(ML, self.py(v), ML + S, self.py(v), fill=GRID)
            c.create_text(self.px(v), MT + S + 13, text=str(v), fill=MUTED, font=("Segoe UI", 8))
            c.create_text(ML - 15, self.py(v), text=str(v), fill=MUTED, font=("Segoe UI", 8))
        if course.path:                                # planned route (faint, only with Follow on)
            pts = [q for p in course.path[::2] for q in (self.px(p[0]), self.py(p[1]))]
            if len(pts) >= 4:
                c.create_line(*pts, fill=PLAN_COL, dash=(5, 4), width=2, tags="plan")
            for wx, wy in course.waypoints:
                c.create_oval(self.px(wx) - 3, self.py(wy) - 3, self.px(wx) + 3, self.py(wy) + 3,
                              fill=PLAN_COL, outline="", tags="plan")
        for ox, oy, r in course.obstacles:
            c.create_oval(*self._circle(ox, oy, r), fill=OBST, outline=OBST_RIM)
        sx, sy = course.start
        c.create_oval(self.px(sx) - 8, self.py(sy) - 8, self.px(sx) + 8, self.py(sy) + 8,
                      fill=START_COL, outline=START_COL)
        c.create_text(self.px(sx) + 6, self.py(sy) + 20, text="Start", fill=START_COL,
                      font=("Segoe UI Semibold", 10))
        gx, gy = course.goal
        c.create_oval(*self._circle(gx, gy, GOAL_R), outline=GOAL_COL, width=1, dash=(4, 3))
        c.create_oval(self.px(gx) - 3, self.py(gy) - 3, self.px(gx) + 3, self.py(gy) + 3,
                      fill=GOAL_COL, outline="")
        c.create_text(self.px(gx), self.py(gy) - self.pr(GOAL_R) - 9, text="Goal", fill=GOAL_COL,
                      font=("Segoe UI Semibold", 10))
        self._on_toggle()

    def _draw_robot(self):
        # robot is drawn as a plain circle: no beam, no heading line
        c, s = self.canvas, self.sim
        c.delete("robot")
        x, y, rr = self.px(s.x), self.py(s.y), self.pr(ROBOT_R)
        c.create_oval(x - rr, y - rr, x + rr, y + rr, fill="#2f8fd8", outline="#1f2937", width=2, tags="robot")
        c.tag_raise("robot")

    def _on_toggle(self):
        self.canvas.itemconfigure("plan", state="normal" if self.var_follow.get() else "hidden")
        if self.sim:
            self._draw_robot()
            self._update_ui()

    def _tick(self):
        s = self.sim
        if s and not s.finished:
            s.vmax, s.noise, s.follow = self.var_speed.get(), self.var_noise.get(), self.var_follow.get()
            s.step()
            self.canvas.create_line(self.px(self.last_pt[0]), self.py(self.last_pt[1]),
                                    self.px(s.x), self.py(s.y), fill=TRAIL_COL, width=2,
                                    capstyle="round", tags="trail")
            self.last_pt = (s.x, s.y)
            self._draw_robot()
            self._update_ui()
            if s.finished:
                self._record()
        self.after(20, self._tick)

    def _record(self):
        if self.records[self.attempt] is None:
            self.records[self.attempt] = self.sim.score()
        self._update_ui()

    def _finish(self):
        if self.sim:
            self.sim.stop()
            self._record()

    def _retry(self):
        self.records[self.attempt] = None
        self._new_attempt()

    def _next(self):
        if self.sim and self.records[self.attempt] is None:
            self.sim.stop()
            self._record()
        if self.attempt >= MAX_ATTEMPTS - 1:
            messagebox.showinfo("Attempts", f"All {MAX_ATTEMPTS} attempts are used.\n"
                                            "Press 'Reset all attempts' to start over.")
            return
        self.attempt += 1
        self._new_attempt()

    def _reset_all(self):
        self.records = [None] * MAX_ATTEMPTS
        self.attempt = 0
        self._new_attempt()

    def _update_ui(self):
        s = self.sim
        if not s:
            return
        sv = self.sv
        sv["attempt"].set(f"{self.attempt + 1} of {MAX_ATTEMPTS}")
        sv["status"].set(s.status)
        self.val_labels["status"].config(fg={"Running": WARN, "Goal reached": GOOD,
                                             "Time out": BAD}.get(s.status, MUTED))
        sv["time"].set(f"{s.t:5.1f} s (limit {TIME_LIMIT:.0f})")
        sv["x"].set(f"{s.x:6.1f} cm")
        sv["y"].set(f"{s.y:6.1f} cm")
        sv["head"].set(f"{math.degrees(s.theta) % 360:6.1f} deg")
        sv["ahead"].set(f"{s.ahead:6.1f} cm" if s.ahead < SENSOR_RANGE else f"  >{SENSOR_RANGE:.0f} cm")
        sv["togoal"].set(f"{s.to_goal:6.1f} cm")
        wps = self.course.waypoints
        if self.var_follow.get() and self.course.path and wps:
            sv["wp"].set(f"{min(len(s.reached_wp) + 1, len(wps))} of {len(wps)}")
        else:
            sv["wp"].set("off")
        sv["hits"].set(str(s.hits))
        self.val_labels["hits"].config(fg=BAD if s.hits else TEXT)
        lines, best = ["SCORES  (best attempt counts)"], None
        for i, rec in enumerate(self.records, 1):
            if rec is None:
                continue
            lines.append(f"#{i}: {rec['total']}/95  hits {rec['hits']}  {rec['time']:.1f}s")
            lines.append(f"    final pos ({rec['final'][0]:.0f}, {rec['final'][1]:.0f})")
            best = rec["total"] if best is None else max(best, rec["total"])
        if best is None:
            lines.append("(no attempt finished yet)")
        else:
            lines.append(f"Best: {best}/95" + ("  (+5 code marks)" if best >= 95 else ""))
        self.score_var.set("\n".join(lines))


if __name__ == "__main__":
    App().mainloop()