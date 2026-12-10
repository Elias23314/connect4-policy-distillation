# Connect 4 student notebooks

One notebook per model. Every model uses the same data, training recipe, tests and W&B metric names, so the results line up side by side in W&B.

| Notebook | Model | Shape | Parameters |
|---|---|---|---|
| 00_Teacher_and_Baseline | Teacher (DQN) and center-first rule | 42 → 128 → 128 → 7 | 22,919 / 0 |
| 01_Tiny_MLP | Tiny MLP | 42 → 8 → 7 | 407 |
| 02_Small_MLP | Small MLP | 42 → 16 → 16 → 7 | 1,079 |
| 03_CNN | CNN | 2×6×7 → 8 filters 4×4 → 16 → 7 | 1,935 |
| 04_Medium_MLP | Medium MLP | 42 → 32 → 32 → 7 | 2,663 |
| 05_Large_MLP | Large MLP | 42 → 64 → 64 → 7 | 7,367 |
| 06_Same_Size_MLP | Same-size MLP | 42 → 128 → 128 → 7 | 22,919 |
| 07_Compare_in_WandB | Comparison table and charts from all runs | | |

## Setup
1. Clone the repo into `My Drive/connect4-policy-distillation/` (see the main README). Each notebook sets `REPO_ROOT` in Step 1b; the teacher and data are read from `REPO_ROOT/teacher/` and `c4_students.py` from `REPO_ROOT/students/`. If your clone is elsewhere, change only `REPO_ROOT`.
2. Add your W&B key in Colab Secrets (key icon) as `WANDB_API_KEY` and turn on notebook access for it. Every notebook logs in with it.
3. Run 00 once, then 01 to 06 (each with `SEED = 0`; rerun with 1 and 2 for seed spread), then 07.

## What every student notebook does
1. Install and settings
2. Load the teacher and its 13,287 labelled boards (10,412 train / 1,378 val / 1,497 test)
3. Build the model and print its parameters, layer by layer
4. Start the W&B run (project `connect4-students`, grouped by model)
5. Train with the standard recipe: KL loss on the teacher's Q-values at temperature 0.02, Adam lr 0.001, batch 256, up to 300 epochs, keep the best validation epoch, stop after 30 epochs without improvement
6. Policy match: test agreement (top-1), near-tie agreement, regret, train agreement, agreement by game phase
7. Games: win / draw / loss over 1,000 games against BabySmarter, ChildSmarter and Teenager, same game seed for every model
8. Save the model to `students/models/` and finish the run

## W&B names
- Config: `model`, `architecture`, `params`, `params_vs_teacher`, `seed`, and the recipe
- Every epoch: `train/loss`, `train/top1`, `val/top1`
- Summary: `match/test_top1`, `match/test_near_tie`, `match/test_regret`, `match/train_top1`, `match/test_top1_pieces_<range>`, `games/<Bot>_win`, `games/<Bot>_draw`, `games/<Bot>_loss`, `games/<Bot>_win_lo`, `games/<Bot>_win_hi`, `best_epoch`
