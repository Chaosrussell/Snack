import argparse
import json
import os
import pickle
import random
import time

GRID_W = 25
GRID_H = 20
MODELS_DIR = "models"
STATE_SCHEMA_ID = "snake_q_v1_basic11"

# 与你提供的代码一致的默认训练参数
TRAIN_EPISODES_DEFAULT = 100000
ALPHA = 0.12
GAMMA = 0.90
EPS_START = 1.0
EPS_MIN = 0.05
EPS_DECAY = 0.99985
MAX_STEPS_PER_EP = 5000
PRINT_EVERY_EP = 1000

# 奖励
R_EAT = 10.0
R_DIE = -10.0
R_STEP = -0.05
R_CLOSER = 0.2
R_FARTHER = -0.2


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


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
        self.dir_idx = 0
        self.food = self._spawn_food()
        self.done = False
        self.score = 0
        return self.state()

    def _spawn_food(self):
        occ = set(self.snake)
        while True:
            x = random.randint(0, self.w - 1)
            y = random.randint(0, self.h - 1)
            if (x, y) not in occ:
                return (x, y)

    def _turn(self, action):
        if action == 1:
            self.dir_idx = (self.dir_idx - 1) % 4
        elif action == 2:
            self.dir_idx = (self.dir_idx + 1) % 4

    def _next_head(self, dir_idx=None):
        if dir_idx is None:
            dir_idx = self.dir_idx
        dx, dy = self.DIRS[dir_idx]
        hx, hy = self.snake[0]
        return hx + dx, hy + dy

    def _collides(self, pos, consider_tail_moving=True):
        x, y = pos
        if x < 0 or x >= self.w or y < 0 or y >= self.h:
            return True
        body = self.snake[:-1] if consider_tail_moving else self.snake
        return pos in body

    def state(self):
        """
        离散状态：11维0/1特征
        danger_straight, danger_left, danger_right (3)
        food_left, food_right, food_up, food_down (4)
        dir_right, dir_down, dir_left, dir_up (4)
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

        return (
            danger_straight, danger_left, danger_right,
            food_left, food_right, food_up, food_down,
            dir_right, dir_down, dir_left, dir_up
        )

    def step(self, action):
        if self.done:
            return self.state(), 0.0, True

        prev_dist = manhattan(self.snake[0], self.food)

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
        else:
            self.snake.pop()

        new_dist = manhattan(self.snake[0], self.food)
        if new_dist < prev_dist:
            reward += R_CLOSER
        elif new_dist > prev_dist:
            reward += R_FARTHER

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

    def update(self, s, a, r, s2, done):
        qs = self.get_qs(s)
        target = r
        if not done:
            target = r + GAMMA * max(self.get_qs(s2))
        qs[a] = (1 - ALPHA) * qs[a] + ALPHA * target


def train(episodes, max_steps):
    env = SnakeEnv()
    agent = QLearner()
    eps = EPS_START
    best_score = 0
    t0 = time.time()

    for ep in range(1, episodes + 1):
        s = env.reset()
        done = False
        steps = 0
        total_r = 0.0

        while not done and steps < max_steps:
            a = agent.act(s, eps=eps)
            s2, r, done = env.step(a)
            agent.update(s, a, r, s2, done)
            s = s2
            total_r += r
            steps += 1

        eps = max(EPS_MIN, eps * EPS_DECAY)
        best_score = max(best_score, env.score)

        if ep == 1 or ep == episodes or (PRINT_EVERY_EP > 0 and ep % PRINT_EVERY_EP == 0):
            elapsed = max(1e-9, time.time() - t0)
            print(
                f"[TRAIN] ep {ep}/{episodes} | eps={eps:.3f} | "
                f"score={env.score} | len={len(env.snake)} | best={best_score} | "
                f"steps={steps} | R={total_r:.1f} | states={len(agent.q)} | "
                f"{(ep / elapsed):.1f} ep/s",
                flush=True,
            )

    return agent.q


def save_model(model_name, q_table, episodes, max_steps):
    os.makedirs(MODELS_DIR, exist_ok=True)
    pkl_path = os.path.join(MODELS_DIR, f"{model_name}.pkl")
    meta_path = os.path.join(MODELS_DIR, f"{model_name}.json")

    with open(pkl_path, "wb") as f:
        pickle.dump(q_table, f)

    meta = {
        "name": model_name,
        "state_schema": STATE_SCHEMA_ID,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "q_states": len(q_table),
        "trainer": "train_model.py",
        "episodes": episodes,
        "max_steps_per_ep": max_steps,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"[TRAIN] saved model: {pkl_path}")
    print(f"[TRAIN] saved meta : {meta_path}")


def main():
    parser = argparse.ArgumentParser(description="Train a snake Q-table with basic 11-dim state.")
    parser.add_argument("--name", default="basic11_model", help="Save as models/<name>.pkl")
    parser.add_argument("--episodes", type=int, default=TRAIN_EPISODES_DEFAULT, help="Training episodes")
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS_PER_EP, help="Max steps per episode")
    args = parser.parse_args()

    model_name = args.name.strip().replace(" ", "_")
    if not model_name:
        raise ValueError("model name cannot be empty")

    q_table = train(args.episodes, args.max_steps)
    save_model(model_name, q_table, args.episodes, args.max_steps)


if __name__ == "__main__":
    main()
