import tkinter as tk
import random
import pickle
import os
import time
import json
from collections import deque

# ======== 可调参数 ========
CELL = 20
GRID_W = 25
GRID_H = 20
PADDING = 10

TICK_MS = 90                 # GUI帧间隔
MODEL_PATH = "qtable.pkl"
MODELS_DIR = "models"
STATE_SCHEMA_ID = "snake_q_v2_space_bucket_starve"
LEGACY_SCHEMA_IDS = {"snake_q_v1_basic11"}

# 奖励（可按效果微调）
R_EAT = 20.0
R_DIE = -20.0
R_STEP = -0.01
R_LOOP = -0.2               # 短周期重复位置惩罚
R_STARVE = -0.02            # 长时间未吃到食物惩罚
RECENT_VISIT_WINDOW = 24
STARVE_STEPS = 100

SNAKE_COLOR = "#2ecc71"
SNAKE_HEAD = "#58d68d"
FOOD_COLOR = "#e74c3c"
BG_COLOR = "#111111"
GRID_COLOR = "#1f1f1f"
TEXT_COLOR = "#dddddd"
BTN_BG = "#1f2d2b"
BTN_ACTIVE = "#2ecc71"
BTN_TEXT = "#000000"


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def copy_qtable(q):
    # q: dict[state] -> [q0,q1,q2]
    return {k: v[:] for k, v in q.items()}


class SnakeEnv:
    """
    训练用环境（无GUI），动作：0直走 1左转 2右转
    方向索引：0右 1下 2左 3上
    """
    DIRS = [(1, 0), (0, 1), (-1, 0), (0, -1)]

    def __init__(self, w=GRID_W, h=GRID_H):
        self.w = w
        self.h = h
        self.reset()

    def reset(self):
        cx, cy = self.w // 2, self.h // 2
        self.snake = [(cx, cy), (cx - 1, cy), (cx - 2, cy)]
        self.dir_idx = 0  # 向右
        self.food = self._spawn_food()
        self.done = False
        self.score = 0
        self.steps_since_eat = 0
        self.recent_heads = deque([self.snake[0]], maxlen=RECENT_VISIT_WINDOW)
        return self.state()

    def _spawn_food(self):
        occ = set(self.snake)
        while True:
            x = random.randint(0, self.w - 1)
            y = random.randint(0, self.h - 1)
            if (x, y) not in occ:
                return (x, y)

    def _turn(self, action):
        if action == 1:      # left
            self.dir_idx = (self.dir_idx - 1) % 4
        elif action == 2:    # right
            self.dir_idx = (self.dir_idx + 1) % 4

    def _next_head(self, dir_idx=None):
        if dir_idx is None:
            dir_idx = self.dir_idx
        dx, dy = self.DIRS[dir_idx]
        hx, hy = self.snake[0]
        return (hx + dx, hy + dy)

    def _collides(self, pos, consider_tail_moving=True):
        x, y = pos
        if x < 0 or x >= self.w or y < 0 or y >= self.h:
            return True
        body = self.snake
        # 若本步不吃食物，尾巴会移动，预测碰撞时可不把尾巴算作障碍
        if consider_tail_moving:
            body = self.snake[:-1]
        return pos in body

    def state(self):
        """
        离散状态：14维特征
        danger_straight, danger_left, danger_right (3)
        food_left, food_right, food_up, food_down (4)
        dir_right, dir_down, dir_left, dir_up (4)
        free_straight_bucket, free_left_bucket, free_right_bucket (3), 取值0/1/2
        """
        hx, hy = self.snake[0]
        fx, fy = self.food

        straight = self.dir_idx
        left = (self.dir_idx - 1) % 4
        right = (self.dir_idx + 1) % 4

        danger_straight = 1 if self._collides(self._next_head(straight)) else 0
        danger_left = 1 if self._collides(self._next_head(left)) else 0
        danger_right = 1 if self._collides(self._next_head(right)) else 0

        food_left = 1 if fx < hx else 0
        food_right = 1 if fx > hx else 0
        food_up = 1 if fy < hy else 0
        food_down = 1 if fy > hy else 0

        dir_right = 1 if self.dir_idx == 0 else 0
        dir_down = 1 if self.dir_idx == 1 else 0
        dir_left = 1 if self.dir_idx == 2 else 0
        dir_up = 1 if self.dir_idx == 3 else 0
        free_straight_bucket = self._free_space_bucket(straight)
        free_left_bucket = self._free_space_bucket(left)
        free_right_bucket = self._free_space_bucket(right)

        return (
            danger_straight, danger_left, danger_right,
            food_left, food_right, food_up, food_down,
            dir_right, dir_down, dir_left, dir_up,
            free_straight_bucket, free_left_bucket, free_right_bucket
        )

    def _free_space_bucket(self, dir_idx):
        start = self._next_head(dir_idx)
        if self._collides(start):
            return 0

        blocked = set(self.snake[:-1])
        q = deque([start])
        visited = {start}
        while q:
            x, y = q.popleft()
            for dx, dy in self.DIRS:
                nx, ny = x + dx, y + dy
                nxt = (nx, ny)
                if nx < 0 or nx >= self.w or ny < 0 or ny >= self.h:
                    continue
                if nxt in blocked or nxt in visited:
                    continue
                visited.add(nxt)
                q.append(nxt)

        ratio = len(visited) / (self.w * self.h)
        if ratio < 0.15:
            return 0
        if ratio < 0.35:
            return 1
        return 2

    def step(self, action):
        if self.done:
            return self.state(), 0.0, True

        self._turn(action)
        new_head = self._next_head()

        if self._collides(new_head):
            self.done = True
            return self.state(), R_DIE, True

        self.snake.insert(0, new_head)
        reward = R_STEP

        if new_head == self.food:
            self.score += 1
            reward += R_EAT
            self.food = self._spawn_food()
            self.steps_since_eat = 0
        else:
            self.snake.pop()
            self.steps_since_eat += 1
            if self.steps_since_eat >= STARVE_STEPS:
                reward += R_STARVE

        if new_head in self.recent_heads:
            reward += R_LOOP
        self.recent_heads.append(new_head)

        return self.state(), reward, False


class QLearner:
    def __init__(self):
        self.q = {}

    def get_qs(self, s):
        if s not in self.q:
            self.q[s] = [0.0, 0.0, 0.0]
        return self.q[s]

    def act(self, s, eps=0.0):
        if random.random() < eps:
            return random.randint(0, 2)
        qs = self.get_qs(s)
        m = max(qs)
        best = [i for i, v in enumerate(qs) if v == m]
        return random.choice(best)

    def save(self, path=MODEL_PATH):
        with open(path, "wb") as f:
            pickle.dump(self.q, f)

    def load(self, path=MODEL_PATH):
        with open(path, "rb") as f:
            self.q = pickle.load(f)


class SnakeGameGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Snake (Menu + AI Demo)")
        self.root.configure(bg=BG_COLOR)

        self.selected_model_var = tk.StringVar(value="")
        self.status_var = tk.StringVar(value="Please select a mode from the menu")
        self.current_model_name = "No model loaded"
        self.current_model_schema = STATE_SCHEMA_ID
        self.speed_scale = 1.0
        self.base_tick_ms = TICK_MS
        self.last_score = 0
        self.best_score = 0
        self.game_state = "menu"  # menu, running, paused, gameover
        self.ai_mode = False
        self.paused = False
        self.last_done_state = False
        self.popup_open = False

        self.top_bar = tk.Frame(root, bg=BG_COLOR)
        self.top_bar.pack(fill="x", padx=8, pady=(8, 4))
        tk.Label(
            self.top_bar,
            textvariable=self.status_var,
            fg=TEXT_COLOR,
            bg=BG_COLOR,
            font=("Arial", 12),
            anchor="w",
            justify="left",
        ).pack(fill="x")

        w_px = GRID_W * CELL + PADDING * 2
        h_px = GRID_H * CELL + PADDING * 2
        self.canvas = tk.Canvas(root, width=w_px, height=h_px, bg=BG_COLOR, highlightthickness=0)
        self.canvas.pack(padx=6, pady=(0, 6))

        self.env = SnakeEnv()
        self.agent = QLearner()
        self.model_ready = False
        self._ensure_model_dir()
        self.menu_frame = None
        self.model_menu = None

        self._bind_keys()
        self._build_menu()
        self.refresh_model_list()
        self.show_menu()
        self.loop()

    def _ensure_model_dir(self):
        os.makedirs(MODELS_DIR, exist_ok=True)

    def _model_path(self, model_name, ext=".pkl"):
        return os.path.join(MODELS_DIR, f"{model_name}{ext}")

    def _model_meta_path(self, model_name):
        return os.path.join(MODELS_DIR, f"{model_name}.json")

    def _read_model_meta(self, model_name):
        p = self._model_meta_path(model_name)
        if not os.path.exists(p):
            return {}
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)

    def _available_models(self):
        names = set()
        for fn in os.listdir(MODELS_DIR):
            if fn.endswith(".pkl"):
                names.add(os.path.splitext(fn)[0])
        return sorted(names)

    def _check_model_schema(self, model_name):
        meta = self._read_model_meta(model_name)
        if not meta:
            return True, "Missing metadata. Using current schema by default.", STATE_SCHEMA_ID
        schema = meta.get("state_schema")
        if schema == STATE_SCHEMA_ID:
            return True, "Model schema check passed", schema
        if schema in LEGACY_SCHEMA_IDS:
            return True, f"Legacy schema detected ({schema}). Running in compatibility mode.", schema
        return False, f"Model schema mismatch: {schema}", schema

    def _state_for_model(self, s):
        if self.current_model_schema in LEGACY_SCHEMA_IDS:
            return s[:11]
        return s

    def _bind_keys(self):
        self.root.bind("<Up>", lambda e: self.set_abs_dir(3))
        self.root.bind("<Down>", lambda e: self.set_abs_dir(1))
        self.root.bind("<Left>", lambda e: self.set_abs_dir(2))
        self.root.bind("<Right>", lambda e: self.set_abs_dir(0))
        self.root.bind("<w>", lambda e: self.set_abs_dir(3))
        self.root.bind("<a>", lambda e: self.set_abs_dir(2))
        self.root.bind("<s>", lambda e: self.set_abs_dir(1))
        self.root.bind("<d>", lambda e: self.set_abs_dir(0))
        self.root.bind("<Escape>", lambda e: self.on_esc())
        self.root.bind("<FocusOut>", lambda e: self.on_focus_out())

    def _styled_button(self, parent, text, command, width=None):
        kwargs = {
            "text": text,
            "command": command,
            "bg": BTN_BG,
            "fg": BTN_TEXT,
            "activebackground": BTN_ACTIVE,
            "activeforeground": BG_COLOR,
            "relief": "flat",
            "bd": 0,
            "highlightthickness": 0,
            "padx": 10,
            "pady": 6,
            "font": ("Arial", 11, "bold"),
        }
        if width is not None:
            kwargs["width"] = width
        return tk.Button(parent, **kwargs)

    def _build_menu(self):
        self.menu_frame = tk.Frame(self.root, bg=BG_COLOR)
        tk.Label(self.menu_frame, text="Snake", fg=TEXT_COLOR, bg=BG_COLOR, font=("Arial", 26, "bold")).pack(pady=(18, 8))
        tk.Label(
            self.menu_frame,
            text="Choose a mode: Manual / AI Demo\nLoad a model before starting AI Demo",
            fg=TEXT_COLOR,
            bg=BG_COLOR,
            font=("Arial", 12),
            justify="center",
        ).pack(pady=(0, 14))

        ctrl = tk.Frame(self.menu_frame, bg=BG_COLOR)
        ctrl.pack()
        self.model_menu = tk.OptionMenu(ctrl, self.selected_model_var, "")
        self.model_menu.config(
            width=22,
            bg=BTN_BG,
            fg=BTN_TEXT,
            activebackground=BTN_ACTIVE,
            activeforeground=BG_COLOR,
            highlightthickness=0
        )
        self.model_menu.grid(row=0, column=0, padx=4, pady=4)
        self._styled_button(ctrl, "Refresh Models", self.refresh_model_list).grid(row=0, column=1, padx=4, pady=4)
        self._styled_button(ctrl, "Load Model", self.load_model).grid(row=0, column=2, padx=4, pady=4)

        speed_ctrl = tk.Frame(self.menu_frame, bg=BG_COLOR)
        speed_ctrl.pack(pady=(8, 4))
        self._styled_button(speed_ctrl, "Slower", lambda: self.set_speed(self.speed_scale / 1.25), width=10).pack(side="left", padx=4)
        self._styled_button(speed_ctrl, "Faster", lambda: self.set_speed(self.speed_scale * 1.25), width=10).pack(side="left", padx=4)

        self._styled_button(self.menu_frame, "Start Manual Mode", lambda: self.start_game(False), width=22).pack(pady=(10, 4))
        self._styled_button(self.menu_frame, "Start AI Demo", lambda: self.start_game(True), width=22).pack(pady=4)

    def set_status(self, extra=""):
        if self.game_state == "menu":
            base = (
                f"Menu | Loaded Model: {self.current_model_name} | Speed: {self.speed_scale:.2f}x | "
                f"Last Score: {self.last_score} | Best Score: {self.best_score}"
            )
            self.status_var.set(base + (f"\n{extra}" if extra else ""))
            return
        mode = "AI Demo" if self.ai_mode else "Manual"
        base = f"Mode: {mode} | Score: {self.env.score} | Length: {len(self.env.snake)} | Model: {self.current_model_name} | Speed: {self.speed_scale:.2f}x"
        if self.game_state == "paused":
            base += " | Paused"
        if self.game_state == "gameover":
            base += " | Game Over"
        self.status_var.set(base + (f" | {extra}" if extra else ""))

    def refresh_model_list(self):
        models = self._available_models()
        menu = self.model_menu["menu"]
        menu.delete(0, "end")
        if not models:
            self.selected_model_var.set("")
            menu.add_command(label="(no models)", command=lambda: self.selected_model_var.set(""))
            self.set_status("Model folder is empty. Train and generate a model first.")
            return
        for name in models:
            menu.add_command(label=name, command=lambda v=name: self.selected_model_var.set(v))
        if self.selected_model_var.get() not in models:
            self.selected_model_var.set(models[0])
        self.set_status(f"Available models: {len(models)} | Selected: {self.selected_model_var.get()}")

    def load_model(self):
        model_name = self.selected_model_var.get().strip()
        if not model_name:
            if os.path.exists(MODEL_PATH):
                self.agent.load(MODEL_PATH)
                self.current_model_name = "legacy:qtable.pkl"
                self.current_model_schema = STATE_SCHEMA_ID
                self.model_ready = True
                self.set_status("Loaded legacy model qtable.pkl")
            else:
                self.set_status("Please select a model from the dropdown first")
            return

        model_path = self._model_path(model_name, ".pkl")
        if not os.path.exists(model_path):
            self.set_status(f"Model not found: {model_name}")
            return

        ok, msg, schema = self._check_model_schema(model_name)
        if not ok:
            self.set_status(msg)
            return

        self.agent.load(model_path)
        self.current_model_name = model_name
        self.current_model_schema = schema
        self.model_ready = True
        self.set_status(f"Loaded model: {model_name} ({schema})")

    def show_menu(self):
        self.game_state = "menu"
        self.paused = False
        self.ai_mode = False
        self.menu_frame.pack(fill="both", expand=True, padx=6, pady=6)
        self.set_status("Please choose a mode")

    def hide_menu(self):
        self.menu_frame.pack_forget()

    def start_game(self, ai_mode):
        if ai_mode and not self.model_ready:
            self.set_status("Load a model before starting AI Demo")
            return
        self.hide_menu()
        self.ai_mode = ai_mode
        self.game_state = "running"
        self.paused = False
        self.last_done_state = False
        self.env.reset()
        self.set_status("Game started")

    def restart_current(self):
        self.env.reset()
        self.paused = False
        self.last_done_state = False
        self.game_state = "running"
        self.set_status("Restarted")

    def return_to_menu(self):
        self.show_menu()

    def set_abs_dir(self, dir_idx):
        if self.game_state != "running":
            return
        if self.ai_mode:
            self.set_status("Arrow keys are disabled in AI mode")
            return
        if (dir_idx + 2) % 4 == self.env.dir_idx:
            self.set_status("Immediate reverse move is not allowed")
            return
        self.env.dir_idx = dir_idx

    def ai_choose_action_relative(self):
        if not self.model_ready:
            return random.randint(0, 2)
        s = self._state_for_model(self.env.state())
        return self.agent.act(s, eps=0.0)

    def on_esc(self):
        if self.game_state == "running":
            self.pause_game("Paused with ESC")

    def on_focus_out(self):
        if self.game_state == "running":
            self.pause_game("Window lost focus. Game auto-paused.")

    def pause_game(self, reason):
        if self.popup_open:
            return
        self.game_state = "paused"
        self.paused = True
        self.set_status(reason)
        self.show_pause_dialog()

    def resume_game(self):
        self.paused = False
        self.game_state = "running"
        self.set_status("Resumed")

    def set_speed(self, value):
        self.speed_scale = max(0.25, min(3.0, value))
        self.set_status(f"Speed set to {self.speed_scale:.2f}x")

    def show_pause_dialog(self):
        self.popup_open = True
        dlg = tk.Toplevel(self.root)
        dlg.title("Game Paused")
        dlg.transient(self.root)
        dlg.grab_set()
        dlg.configure(bg=BG_COLOR)

        tk.Label(dlg, text="Game Paused", fg=TEXT_COLOR, bg=BG_COLOR, font=("Arial", 14, "bold")).pack(padx=18, pady=(14, 8))
        tk.Label(dlg, text=f"Current speed: {self.speed_scale:.2f}x", fg=TEXT_COLOR, bg=BG_COLOR).pack(pady=(0, 12))

        row = tk.Frame(dlg, bg=BG_COLOR)
        row.pack(pady=4)
        self._styled_button(row, "Slower", lambda: self.set_speed(self.speed_scale / 1.25), width=10).pack(side="left", padx=4)
        self._styled_button(row, "Faster", lambda: self.set_speed(self.speed_scale * 1.25), width=10).pack(side="left", padx=4)

        actions = tk.Frame(dlg, bg=BG_COLOR)
        actions.pack(pady=(10, 14))

        def close_and(cb):
            if dlg.winfo_exists():
                dlg.destroy()
            self.popup_open = False
            cb()

        self._styled_button(actions, "Resume", lambda: close_and(self.resume_game), width=10).pack(side="left", padx=4)
        self._styled_button(actions, "Restart", lambda: close_and(self.restart_current), width=10).pack(side="left", padx=4)
        self._styled_button(actions, "Main Menu", lambda: close_and(self.return_to_menu), width=10).pack(side="left", padx=4)
        dlg.protocol("WM_DELETE_WINDOW", lambda: close_and(self.resume_game))

    def show_gameover_dialog(self):
        if self.popup_open:
            return
        self.last_score = self.env.score
        self.best_score = max(self.best_score, self.last_score)
        self.popup_open = True
        self.game_state = "gameover"
        dlg = tk.Toplevel(self.root)
        dlg.title("Game Over")
        dlg.transient(self.root)
        dlg.grab_set()
        dlg.configure(bg=BG_COLOR)

        tk.Label(dlg, text="Game Over", fg=TEXT_COLOR, bg=BG_COLOR, font=("Arial", 16, "bold")).pack(padx=20, pady=(14, 8))
        tk.Label(
            dlg,
            text=f"Score: {self.env.score} | Length: {len(self.env.snake)} | Best: {self.best_score}",
            fg=TEXT_COLOR,
            bg=BG_COLOR
        ).pack(pady=(0, 12))

        btns = tk.Frame(dlg, bg=BG_COLOR)
        btns.pack(pady=(0, 14))

        def close_and(cb):
            if dlg.winfo_exists():
                dlg.destroy()
            self.popup_open = False
            cb()

        self._styled_button(btns, "Restart", lambda: close_and(self.restart_current), width=12).pack(side="left", padx=4)
        self._styled_button(btns, "Main Menu", lambda: close_and(self.return_to_menu), width=12).pack(side="left", padx=4)
        dlg.protocol("WM_DELETE_WINDOW", lambda: close_and(self.return_to_menu))

    def loop(self):
        if self.game_state == "running" and not self.env.done:
            if self.ai_mode:
                self.env.step(self.ai_choose_action_relative())
            else:
                self.env.step(0)

        self.draw()
        if self.game_state == "running":
            self.set_status("")

        if self.game_state == "running" and self.env.done and not self.last_done_state:
            self.last_done_state = True
            self.set_status("Game Over")
            self.show_gameover_dialog()

        delay = int(max(10, self.base_tick_ms / self.speed_scale))
        self.root.after(delay, self.loop)

    def draw_cell(self, x, y, color):
        x1 = PADDING + x * CELL
        y1 = PADDING + y * CELL
        x2 = x1 + CELL
        y2 = y1 + CELL
        self.canvas.create_rectangle(x1, y1, x2, y2, fill=color, outline="")

    def draw(self):
        self.canvas.delete("all")
        for gx in range(GRID_W + 1):
            x = PADDING + gx * CELL
            self.canvas.create_line(x, PADDING, x, PADDING + GRID_H * CELL, fill=GRID_COLOR)
        for gy in range(GRID_H + 1):
            y = PADDING + gy * CELL
            self.canvas.create_line(PADDING, y, PADDING + GRID_W * CELL, y, fill=GRID_COLOR)

        fx, fy = self.env.food
        self.draw_cell(fx, fy, FOOD_COLOR)
        for i, (sx, sy) in enumerate(self.env.snake):
            self.draw_cell(sx, sy, SNAKE_HEAD if i == 0 else SNAKE_COLOR)

        if self.env.done:
            w = GRID_W * CELL + PADDING * 2
            h = GRID_H * CELL + PADDING * 2
            self.canvas.create_text(
                w // 2,
                h // 2,
                text="GAME OVER",
                fill=TEXT_COLOR,
                font=("Arial", 24, "bold"),
                justify="center",
            )


def main():
    root = tk.Tk()
    root.resizable(False, False)
    SnakeGameGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
