# Learning to run in HalfCheetah

How quickly can a controller learn to run, and how reliably does it learn across training seeds? This project compares PPO, SAC, and TD3 on Gymnasium’s MuJoCo environment `HalfCheetah-v5`. At each step the controller observes 17 position and velocity measurements and sends six continuous joint commands. The reward is forward speed minus a penalty for large commands.

## Watch the trained policies

[Play or download the side-by-side video](HalfCheetah-policies-train0-reset0.mp4). The panels show **PPO on the left, SAC in the middle, and TD3 on the right**. Each policy was trained with seed 0 and starts from the same robot state. Each camera follows its robot, so use the distance counters to compare progress. At 10 seconds, PPO has traveled 9.0 m, SAC 46.1 m, and TD3 14.2 m.

The [demo notebook](HalfCheetah-policy-comparison.ipynb) contains the same video as a saved output. To generate another comparison, open it locally, set `TRAIN_SEED` to 0, 1, or 2, choose a `RESET_SEED`, and run all cells. It loads the three corresponding [saved policies](models/) and renders one 1,000-step episode per policy.

## Read the results

![Learning curves for PPO, SAC, and TD3 over 200,000 training steps](figures/comparison.png)

Each algorithm had a budget of 200,000 environment steps for each of three training seeds. Every 5,000 steps, we evaluated the current policy for five episodes with deterministic actions. Each line shows the average across training seeds. Shading shows one standard deviation.

| Algorithm | Final return, mean ± SD | First checkpoint with mean return ≥ 1,000 |
| --- | ---: | ---: |
| PPO | 729 ± 99 | Below threshold throughout |
| SAC | 5,047 ± 335 | 35,000 steps |
| TD3 | 2,135 ± 1,201 | 45,000 steps |

For each seed, **final return** averages the last five evaluation checkpoints, from 180,000 through 200,000 steps. SAC reached the threshold earliest and finished with the highest return. TD3 had the largest variation across seeds. The [individual runs](figures/comparison_seeds.png) show that spread, and the [TensorBoard figure](figures/tensorboard-comparison.png) shows the recorded evaluation returns. A separate [SAC learning-rate experiment](figures/sac_lr.png) compares three rates over the first 100,000 steps using seeds 0 and 1.

## Run locally

The experiments used Python 3.12 and CPU training. For a fresh checkout on macOS or Linux, run these commands from the project root. If the project environment is already installed, start at the activation command and launch JupyterLab.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab
```

In JupyterLab or VS Code, select the project’s Python environment as the notebook kernel.

- **Review or reproduce the full experiment.** Open the [training notebook](HalfCheetah-full-local.ipynb). The saved outputs already contain the plots and numerical summaries. **Run All** launches a short pilot, nine main runs (three algorithms × three seeds), and four additional SAC learning-rate runs. Each execution writes its models, evaluations, figures, and TensorBoard logs into a new subdirectory of `full-runs/`. The setup cell prints its path.
- **Try one training run.** With the environment active, the commands below run a short TD3 experiment in its own directory and open TensorBoard. At 10,000 steps you should see evaluations at steps 5,000 and 10,000 and a saved model in the run’s `models/` directory. Use `--steps 200000` for the main experiment’s budget.

```sh
mkdir -p full-runs/td3-example
cd full-runs/td3-example
python ../../train.py --algo td3 --seed 0 --steps 10000
tensorboard --logdir tb
```

The [trainer](train.py) accepts `--algo ppo`, `--algo sac`, or `--algo td3`. Use `--lr` to set the learning rate and `--tag` to distinguish variants. The repository’s [13 model checkpoints](models/) include all nine main policies and the four additional SAC policies. The demo uses the main checkpoints.
