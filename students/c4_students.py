"""
c4_students.py: the shared parts of the student notebooks.

Every student notebook imports this file, so every model gets exactly the same
data, training recipe, tests and W&B metric names. The models themselves are
built inside each notebook, so you can see them there.

What is in here:
  1. Settings that every model shares (RECIPE, NEAR_TIE, GAMES, EVAL_SEED)
  2. load_teacher_and_data()   the teacher and its 13,287 labelled boards
  3. show_params()             a per-layer parameter table for any model
  4. train()                   the standard training recipe, logged to W&B
  5. policy_match()            how often the model picks the teacher's move
  6. play_bots()               win / draw / loss against the three bots
"""

import math, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import wandb
from connect_four_gymnasium import ConnectFourEnv
from connect_four_gymnasium.players import BabySmarterPlayer, ChildSmarterPlayer, TeenagerPlayer


# ---------------------------------------------------------------------------
# 1. Settings shared by every model
# ---------------------------------------------------------------------------

# The one training recipe that every student uses.
RECIPE = {
    'loss': 'kl',          # match the teacher's softened move preferences (KL divergence)
    'tau': 0.02,           # temperature that softens the teacher's Q-values into probabilities
    'optimizer': 'adam',
    'lr': 1e-3,
    'batch_size': 256,
    'max_epochs': 300,
    'patience': 30,        # stop after 30 epochs with no new best validation score
}

NEAR_TIE = 0.02            # a move counts as a near-tie match if the teacher scored it within 0.02 of its best
GAMES = 1000               # games against each bot
EVAL_SEED = 1234           # every model plays the same sequence of bot moves
BOTS = {'BabySmarter': BabySmarterPlayer, 'ChildSmarter': ChildSmarterPlayer, 'Teenager': TeenagerPlayer}
PHASES = [(0, 7), (8, 15), (16, 23), (24, 31), (32, 42)]   # pieces on the board
FULL = -1e9                # score given to full columns so they are never picked


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# 2. The teacher and its data
# ---------------------------------------------------------------------------

class Teacher(nn.Module):
    """The DQN teacher: 42 -> 128 -> 128 -> 7. Layer names match teacher_v1.pt."""
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(42, 128)
        self.layer2 = nn.Linear(128, 128)
        self.layer3 = nn.Linear(128, 7)

    def forward(self, x):
        return self.layer3(F.relu(self.layer2(F.relu(self.layer1(x)))))


def load_teacher_and_data(folder, teacher_file='teacher_v1.pt', data_file='teacher_data_v1.npz'):
    """Returns (teacher, data). data holds the boards as rows of 42 numbers (X),
    legal columns (M), the teacher's 7 Q-values (Q), pieces on the board, and
    the row numbers of the train / val / test piles."""
    teacher = Teacher()
    teacher.load_state_dict(torch.load(folder + teacher_file, map_location='cpu', weights_only=True))
    teacher.eval()

    d = np.load(folder + data_file)
    data = {
        'X': torch.tensor(d['boards'], dtype=torch.float32).reshape(-1, 42),   # 1 = mover, -1 = opponent, 0 = empty
        'M': torch.tensor(d['masks']),                                         # True = column has room
        'Q': torch.tensor(d['q'], dtype=torch.float32),                        # teacher's score per column
        'pieces': torch.tensor((d['boards'] != 0).sum(axis=(1, 2))),
    }
    for pile in ['train', 'val', 'test']:
        data[pile] = torch.tensor(np.where(d['split'] == pile)[0])

    with torch.no_grad():   # check: the teacher reproduces its own labels
        assert (teacher(data['X']) - data['Q']).abs().max() < 1e-4, 'teacher does not match the stored Q-values'
    return teacher, data


# ---------------------------------------------------------------------------
# 3. Parameter table
# ---------------------------------------------------------------------------

TEACHER_PARAMS = 22919

def show_params(model):
    """Prints every layer with its shape and parameter count. Returns the total."""
    total = 0
    print(f'{"layer":28s} {"shape":>18s} {"params":>8s}')
    for name, layer in model.named_modules():
        n = sum(p.numel() for p in layer.parameters(recurse=False))
        if n:
            shape = ' x '.join(str(s) for s in layer.weight.shape)
            print(f'{name + " (" + type(layer).__name__ + ")":28s} {shape:>18s} {n:8,d}')
            total += n
    print(f'{"TOTAL":28s} {"":>18s} {total:8,d}')
    print(f'Size vs teacher: {total / TEACHER_PARAMS:.1%} (1/{TEACHER_PARAMS / total:.0f})')
    return total


# ---------------------------------------------------------------------------
# 4. Training (the same recipe for every model)
# ---------------------------------------------------------------------------

def pick(scores, legal):
    """The chosen column = highest score among the legal columns."""
    return scores.masked_fill(~legal, FULL).argmax(1)


def kl_loss(student_scores, teacher_q, legal, tau):
    """How far the student's move probabilities are from the teacher's softened ones."""
    p_teacher = (teacher_q / tau).masked_fill(~legal, FULL).softmax(1)
    log_p_student = student_scores.masked_fill(~legal, FULL).log_softmax(1)
    return (p_teacher * (p_teacher.clamp_min(1e-12).log() - log_p_student)).sum(1).mean()


@torch.no_grad()
def top1(model, data, pile):
    model.eval()
    idx = data[pile]
    return (pick(model(data['X'][idx]), data['M'][idx]) == pick(data['Q'][idx], data['M'][idx])).float().mean().item()


def train(model, data, recipe=RECIPE):
    """Trains with the standard recipe and keeps the epoch with the best validation agreement.
    Logs train/loss, train/top1 and val/top1 to the open W&B run every epoch."""
    opt = torch.optim.Adam(model.parameters(), lr=recipe['lr'])
    X, M, Q, train_idx = data['X'], data['M'], data['Q'], data['train']
    best, best_epoch, best_state, waited = -1.0, 0, None, 0

    for epoch in range(1, recipe['max_epochs'] + 1):
        model.train()
        order = train_idx[torch.randperm(len(train_idx))]
        total = 0.0
        for i in range(0, len(order), recipe['batch_size']):
            b = order[i:i + recipe['batch_size']]
            loss = kl_loss(model(X[b]), Q[b], M[b], recipe['tau'])
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(b)

        val = top1(model, data, 'val')
        wandb.log({'epoch': epoch, 'train/loss': total / len(train_idx),
                   'train/top1': top1(model, data, 'train'), 'val/top1': val})

        if val > best:
            best, best_epoch, waited = val, epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited >= recipe['patience']:
                break
        if epoch % 25 == 0:
            print(f'epoch {epoch:3d} | loss {total / len(train_idx):.4f} | val agreement {val:.1%} | best {best:.1%}')

    model.load_state_dict(best_state)
    model.eval()
    print(f'Stopped at epoch {epoch}. Kept epoch {best_epoch} (val agreement {best:.1%}).')
    wandb.run.summary['best_epoch'] = best_epoch
    return best_epoch


# ---------------------------------------------------------------------------
# 5. Policy match: does the model pick the teacher's move?
# ---------------------------------------------------------------------------

@torch.no_grad()
def policy_match(model, data):
    """Agreement with the teacher on the test pile (and train pile, to show memorizing).
    top1      = picks the teacher's best column
    near_tie  = picks a column the teacher scored within NEAR_TIE of its best
    regret    = average teacher score given up by the model's pick (0 = perfect)"""
    model.eval()
    idx = data['test']
    X, M, Q = data['X'][idx], data['M'][idx], data['Q'][idx]
    mine, teachers = pick(model(X), M), pick(Q, M)
    regret = Q.masked_fill(~M, FULL).max(1).values - Q.gather(1, mine[:, None])[:, 0]

    res = {'test_top1': (mine == teachers).float().mean().item(),
           'test_near_tie': (regret <= NEAR_TIE).float().mean().item(),
           'test_regret': regret.mean().item(),
           'train_top1': top1(model, data, 'train')}
    pieces = data['pieces'][idx]
    for lo, hi in PHASES:
        sel = (pieces >= lo) & (pieces <= hi)
        if sel.any():
            res[f'test_top1_pieces_{lo}-{hi}'] = (mine[sel] == teachers[sel]).float().mean().item()
    return res


# ---------------------------------------------------------------------------
# 6. Real games against the bots
# ---------------------------------------------------------------------------

def wilson(wins, n, z=1.96):
    """95% interval for a win rate."""
    p = wins / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


@torch.no_grad()
def play_bots(model, n_games=GAMES):
    """Plays n_games against each bot (who moves first is random) and returns win / draw / loss rates."""
    model.eval()
    res = {}
    for bot_name, Bot in BOTS.items():
        random.seed(EVAL_SEED); np.random.seed(EVAL_SEED)
        env = ConnectFourEnv(opponent=Bot())
        w = d = l = 0
        for _ in range(n_games):
            board, _ = env.reset()
            done = False
            while not done:
                scores = model(torch.tensor(board, dtype=torch.float32).reshape(1, 42))[0]
                legal = torch.zeros(7, dtype=torch.bool)
                legal[env.get_valid_actions()] = True
                col = int(scores.masked_fill(~legal, FULL).argmax())
                board, reward, term, trunc, _ = env.step(col)
                done = term or trunc
            w += reward > 0; l += reward < 0; d += reward == 0
        lo, hi = wilson(w, n_games)
        res.update({f'{bot_name}_win': w / n_games, f'{bot_name}_draw': d / n_games,
                    f'{bot_name}_loss': l / n_games, f'{bot_name}_win_lo': lo, f'{bot_name}_win_hi': hi})
        print(f'{bot_name:13s} win {w / n_games:6.1%}  draw {d / n_games:5.1%}  loss {l / n_games:6.1%}'
              f'   (95% interval for win: {lo:.1%} to {hi:.1%})')
    return res
