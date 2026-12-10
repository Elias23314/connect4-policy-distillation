# Policy Distillation in Connect Four: Does Agreeing With the Teacher Mean Winning?

## Project summary

We trained a Deep Q-Network (DQN) teacher to play Connect Four, then distilled its policy into six smaller "student" networks: five MLPs from 1/56 of the teacher's size up to the same size, plus a small CNN with 4×4 kernels. Students learn by supervised learning on 13,287 boards labeled with the teacher's Q-values, using a KL-divergence loss on the teacher's Q-values softened at temperature τ = 0.02 (Rusu et al., 2016). We tested the hypothesis that students that agree more often with the teacher also win more often. They don't. Top-1 agreement rose steadily with size (66.3% for the Tiny MLP to 77.9% for the Same-size MLP), but win rate against the library's TeenagerPlayer bot plateaued at about 60–62% for every MLP from Small upward. The CNN, at 1/12 of the teacher's size, had one of the lowest agreement rates (71.6%) but matched the teacher's win rate (66.2% vs 65.3%). Even the Tiny MLP kept 85% of the teacher's win rate. Agreement alone is a poor measure of a student's quality, and an architecture suited to the task mattered more than size.

## Codebase map

```
.
├── README.md                         # This file
├── requirements.txt                  # Packages for running outside Colab
├── teacher/
│   ├── DQN.ipynb                     # Trains the teacher DQN and generates the labeled boards
│   ├── teacher_v1.pt                 # Trained teacher weights
│   └── teacher_data_v1.npz           # 13,287 boards labeled with the teacher's Q-values and legal moves
├── students/
│   ├── c4_students.py                # Shared code: data loading, training, metrics, games vs bots
│   ├── 00_Teacher_and_Baseline.ipynb # Scores the teacher and the center-first rule
│   ├── 01_Tiny_MLP.ipynb             # 42 → 8 → 7             (407 params)
│   ├── 02_Small_MLP.ipynb            # 42 → 16 → 16 → 7       (1,079 params)
│   ├── 03_CNN.ipynb                  # 2×6×7 → 8@4×4 → 16 → 7 (1,935 params)
│   ├── 04_Medium_MLP.ipynb           # 42 → 32 → 32 → 7       (2,663 params)
│   ├── 05_Large_MLP.ipynb            # 42 → 64 → 64 → 7       (7,367 params)
│   ├── 06_Same_Size_MLP.ipynb        # 42 → 128 → 128 → 7     (22,919 params)
│   ├── 07_Compare_in_WandB.ipynb     # Pulls every run from W&B and builds a comparison table
│   ├── README.md                     # Notebook-level setup notes and W&B metric names
│   └── models/                       # Trained students, seed 0 (cnn-s0.pt … tiny-s0.pt)
├── distill/
│   ├── Distill_Students.ipynb        # The runs behind the report: 6 students × 3 seeds, loss/τ sweep
│   └── final_runs_summary.csv        # One row per final run, exported from W&B
├── analysis/
│   ├── make_charts.py                # Builds the report charts from final_runs_summary.csv
│   ├── make_charts_wandb.py          # Same charts in W&B styling
│   ├── TAKEAWAYS.md                  # What each chart shows
│   ├── report_tables.docx            # Report tables, including the loss/τ sweep
│   └── figures/                      # The 12 generated charts
├── walkthroughs/
│   ├── Tiny_MLP.ipynb                # Early step-by-step walkthrough: train the Tiny MLP by hand
│   └── Large_MLP.ipynb               # Same walkthrough for the Large MLP (run Tiny_MLP first)
├── figures/                          # Teacher training loop, architecture, softmax and KL-loss diagrams
├── transcripts/                      # Chat logs of the AI-assisted work (see AI disclosure)
└── paper/
    └── Connect_4_Policy_Distillation.pdf  # The final paper
```

| Path | Purpose |
|---|---|
| `teacher/DQN.ipynb` | Trains the teacher from scratch with Q-learning (30,000 episodes vs ChildSmarterPlayer, replay memory, target network, legal-move masking), then plays 200 games against four bots to build the labeled dataset, split by game into 10,412 train / 1,378 val / 1,497 test boards. |
| `teacher/teacher_v1.pt`, `teacher/teacher_data_v1.npz` | The frozen teacher and its labeled boards (`boards`, `masks`, `q`, `split`). Every student notebook loads these, so you can train students without retraining the teacher. |
| `students/c4_students.py` | Shared module that every student notebook imports: loads the teacher and checks that it reproduces the stored labels, prints a per-layer parameter table, trains with the standard recipe (KL loss, τ = 0.02, Adam, early stopping), measures agreement with the teacher, and plays 1,000 games against each bot with 95% Wilson intervals. |
| `students/00`–`06` notebooks | One model per notebook. Only Step 3 (building the model) differs, so the results line up side by side in the W&B project `connect4-students`. |
| `students/07_Compare_in_WandB.ipynb` | Reads every finished run from W&B, averages each model over seeds, and logs one comparison table and three charts. It retrains nothing. |
| `students/models/` | The seed-0 weights of each student, written by Step 8 of each notebook. |
| `distill/Distill_Students.ipynb` | The notebook that produced the report's numbers (W&B project `connect4-distill`). Checkpoints go to `distill/checkpoints/`, which git ignores. |
| `walkthroughs/` | The first, heavily commented notebooks written before `c4_students.py`. They read the teacher from `teacher/` and save to `walkthroughs/results/` (git-ignored). Not needed to reproduce the results. |
| `analysis/` | `python analysis/make_charts.py` regenerates `analysis/figures/` from `distill/final_runs_summary.csv`. It runs from any working directory. |

## Architecture diagrams

### Pipeline

```mermaid
flowchart LR
    A["Connect Four env<br/>gymnasium-connect-four 1.3.5"] -->|"30,000 episodes vs<br/>ChildSmarterPlayer"| B["Teacher DQN<br/>42→128→128→7<br/>22,919 params"]
    B -->|"200 games vs 4 bots<br/>90% random moves"| C["Labeled boards<br/>teacher Q-values + legal mask<br/>13,287 unique boards"]
    C --> D["Split by game<br/>10,412 train / 1,378 val / 1,497 test"]
    D -->|"KL loss, τ = 0.02<br/>Adam, early stopping"| E["6 students × 3 seeds"]
    E --> F["Agreement on test boards<br/>top-1, near-tie, regret"]
    E --> G["1,000 games each vs<br/>ChildSmarter and Teenager"]
```

### Teacher and MLP students

All five MLP students share the teacher's input and output and differ only in their hidden layers. ReLU follows every hidden layer, and full columns are masked to −∞ before choosing a move.

```mermaid
flowchart LR
    IN["Board 6×7<br/>+1 mine, −1 opponent, 0 empty<br/>flattened to 42"] --> H1["Linear → ReLU<br/>h units"]
    H1 --> H2["Linear → ReLU<br/>h units<br/>(not in Tiny)"]
    H2 --> OUT["Linear → 7<br/>one score per column"]
    OUT --> MASK["Mask full columns<br/>→ argmax = move"]
```

| Model | Layers | Parameters | Size vs teacher |
|---|---|---:|---:|
| Teacher (DQN) | 42 → 128 → 128 → 7 | 22,919 | 1 |
| Tiny MLP | 42 → 8 → 7 | 407 | 1/56 |
| Small MLP | 42 → 16 → 16 → 7 | 1,079 | 1/21 |
| Medium MLP | 42 → 32 → 32 → 7 | 2,663 | 1/9 |
| Large MLP | 42 → 64 → 64 → 7 | 7,367 | 1/3 |
| Same-size MLP | 42 → 128 → 128 → 7 | 22,919 | 1 |

### CNN student

```mermaid
flowchart LR
    IN["Board<br/>42 values"] --> P["Two 6×7 planes<br/>my pieces / opponent's pieces"]
    P --> C["Conv2d 2→8<br/>4×4 kernel, no padding<br/>→ 8×3×4 = 96 outputs<br/>ReLU"]
    C --> H["Linear 96→16<br/>ReLU"]
    H --> O["Linear 16→7<br/>column scores"]
```

A 4×4 kernel without padding fits in 3 × 4 = 12 positions, which together cover every possible horizontal, vertical and diagonal line of four. The same weights apply across the board, so a pattern learned in one place carries over everywhere.

### Distillation loss

```mermaid
flowchart LR
    Q["Teacher Q-values<br/>(legal columns)"] --> PT["P = softmax(Q / τ)<br/>τ = 0.02"]
    S["Student scores<br/>(legal columns)"] --> PS["S = softmax(scores)"]
    PT --> L["KL(P ‖ S)<br/>averaged over the batch"]
    PS --> L
```

Drawn version of the student architectures (from the report):

![Student architectures](figures/student_architectures_light.png)

## Setup and run instructions

Everything runs on **Google Colab** (CPU is enough; the networks are tiny), with the repo on **Google Drive** and logging to **Weights & Biases**.

### 1. Put the repo on Google Drive

Clone this repo into the top of your Drive, so it sits at `My Drive/connect4-policy-distillation/`. One way is to run this once in a Colab cell:

```python
from google.colab import drive
drive.mount('/content/drive')
!git clone https://github.com/Elias23314/connect4-policy-distillation.git /content/drive/MyDrive/connect4-policy-distillation
```

Every notebook builds its paths from one line in its settings cell:

```python
REPO_ROOT = '/content/drive/MyDrive/connect4-policy-distillation/'

This was changed from the original project done in Collab for ease of replicability by claude.
```

If you put the repo somewhere else, change only that line. The student notebooks then read the teacher from `REPO_ROOT + 'teacher/'`, import `c4_students.py` from `REPO_ROOT + 'students/'`, and save models to `students/models/`. `Distill_Students.ipynb` reads the teacher from the same folder.

### 2. Add your W&B key

In Colab, open **Secrets** (key icon), add `WANDB_API_KEY`, and turn on notebook access for it. Every notebook logs in with it and logs to the W&B project `connect4-students`.

### 3. Install dependencies

The first cell of every notebook installs these. `gymnasium-connect-four` pins an old pygame, so it is installed without dependencies:

```bash
pip install -q pygame wandb jax-jumpy
pip install -q gymnasium-connect-four --no-deps   # Lucas Bertola's environment, v1.3.5
```

Colab already provides PyTorch, NumPy and pandas.

### 4. (Optional) Retrain the teacher

Open `teacher/DQN.ipynb` and run it top to bottom. This overwrites `teacher_v1.pt` and `teacher_data_v1.npz`, so skip it to reproduce our students on the same teacher.

### 5. Train and evaluate the students

1. Run `students/00_Teacher_and_Baseline.ipynb` once. It scores the teacher and the center-first rule with the same tests the students get.
2. Run `01` to `06` with `SEED = 0` (Step 1b), then again with `SEED = 1` and `SEED = 2` for seed spread. Each notebook:
   - loads the teacher and checks that it reproduces the stored Q-values,
   - trains with KL loss at τ = 0.02, Adam (lr 0.001), batch 256, up to 300 epochs, keeping the best validation epoch and stopping after 30 epochs without improvement,
   - measures top-1 agreement, near-tie agreement, regret, train agreement and agreement by game phase on the test boards,
   - plays 1,000 games against BabySmarter, ChildSmarter and Teenager (same game seed, 1234, for every model),
   - saves the model to `students/models/<model>-s<seed>.pt`.
3. Run `students/07_Compare_in_WandB.ipynb` for the comparison table and charts.

## Results summary

Mean of three seeds, evaluated on the 1,497 test boards and 1,000 games per bot. Each win rate has a 95% interval of about ±3 points. These are the report's runs, which used lr 0.003 for the Tiny MLP and weight decay 0.0001 for the Large and Same-size MLPs; the notebooks here use lr 0.001 and no weight decay for every model, so a rerun can differ by a point or two.

| Model | Parameters | Top-1 agreement | Near-tie agreement | Win vs ChildSmarter | Win vs Teenager |
|---|---:|---:|---:|---:|---:|
| Tiny MLP | 407 | 66.3% | 74.5% | 66.4% | 55.5% |
| Small MLP | 1,079 | 71.6% | 79.7% | 70.7% | 60.3% |
| **CNN** | **1,935** | **71.6%** | **80.0%** | **75.5%** | **66.2%** |
| Medium MLP | 2,663 | 72.6% | 80.9% | 72.0% | 61.3% |
| Large MLP | 7,367 | 76.2% | 84.0% | 72.3% | 59.8% |
| Same-size MLP | 22,919 | 77.9% | 86.1% | 72.1% | 61.6% |
| Teacher (DQN) | 22,919 | 100% | 100% | 76.9% | 65.3% |
| Center-first rule | 0 | 46.0% | n/a | n/a | 4.1% |

Key findings:

- **Agreement rises with size, win rate does not.** Agreement climbed about 6.4 points per tenfold increase in parameters, but every MLP from Small upward won 60–62% against Teenager.
- **The CNN matches the teacher** at 1/12 of its size, with all three seeds above every MLP's average, despite one of the lowest agreement rates.
- **Bigger MLPs memorize.** The Same-size MLP agreed with the teacher on 92.2% of training boards but only 77.9% of test boards. The Tiny MLP's gap is under 1 point.
- **Soft targets win the loss sweep.** KL at τ = 0.02 reached 81.3% validation near-tie agreement, against 79.9% for hard labels and 71.1% for MSE on raw Q-values.

![Win rate vs model size](analysis/figures/01_size_vs_winrate_wandb.png)

![Agreement vs win rate](analysis/figures/02_agreement_vs_winrate_wandb.png)

See the full report for agreement by game phase, the loss sweep and the discussion. The write-up is in [`paper/Connect_4_Policy_Distillation.pdf`](paper/Connect_4_Policy_Distillation.pdf).

## References

- Rusu, A. A., et al. (2016). Policy distillation. *ICLR*. https://arxiv.org/abs/1511.06295
- Czarnecki, W. M., et al. (2019). Distilling policy distillation. *AISTATS*. https://arxiv.org/abs/1902.02186
- Mnih, V., et al. (2013). Playing Atari with deep reinforcement learning. https://arxiv.org/abs/1312.5602
- Mnih, V., et al. (2015). Human-level control through deep reinforcement learning. *Nature*, 518, 529–533.
- Paszke, A., & Towers, M. Reinforcement learning (DQN) tutorial. PyTorch Tutorials. https://docs.pytorch.org/tutorials/intermediate/reinforcement_q_learning.html
- Bertola, L. (2023). gymnasium-connect-four (v1.3.5). https://github.com/lucasBertola/Connect-4-Gym-env-Reinforcement-learning

## AI disclosure

| Tool | What we used it for |
|---|---|
| Claude | Turning the Colab/Google Drive project into this repository: replacing hard-coded Drive paths with a single `REPO_ROOT` setting in every notebook, making the chart scripts find their files relative to the repo, adding `requirements.txt` and `.gitignore`, and this README. We checked that the student notebooks still load the teacher and their saved models through the new paths and reproduce their saved test results, and that the chart scripts reproduce the figures. |
| Claude | organizing file structure. Debugging and fixing pathing problems in the subagent. Implementing changes such as writing code to switch optimizers or other parts of the agent architecture. Move paper from google docs to latex and convert equations into latex friendly formats.|

Transcripts of these AI conversations are in [`transcripts/`](transcripts/).
