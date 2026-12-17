# SuperMario-RL

用 Pygame 手玩 World 1-1 和地下关 World 1-2，或按 `Tab` 让 PPO 接管。按 `V` 可以看到智能体感知的障碍、每个动作的概率和当前状态估值。

Play two levels by hand or press **Tab** to let a pretrained PPO agent take over. Press **V** to inspect its observations, action probabilities and value estimate. This Python course project includes PyTorch implementations of PPO, DQN and Double DQN.

## AI 自动通关 · PPO playthrough

![PPO 连续通过 World 1-1 和 1-2，右上角显示实时感知雷达，结算得分 43,050](docs/ai-playthrough.gif)

**World 1-1 → 1-2** · 43,050 分 · 7 枚金币 · 剩余 3 条命

两关由 PPO 连续接管，未跳关或使用作弊功能。实机录像以 2 倍速播放，缩短了计分和加载等待时间。

PPO cleared both levels in one run with no skips or cheats. The replay runs at 2× speed with shorter scoring and loading sequences. [查看静态截图 · View a still frame](docs/gameplay-preview.png)

## 快速开始 · Quick start

在独立的 Python 环境中运行。已在 Windows、Python 3.13.9 和 Pygame 2.6.1 下测试。两关的权重都随仓库提供，可直接用 CPU 运行。

Run these commands in a fresh Python environment. Both checkpoints are included and run on CPU.

```powershell
git clone https://github.com/Charles-Ziang/SuperMario-RL.git
cd SuperMario-RL
python -m pip install -r requirements.txt
python mario_level_1.py
```

| 按键 · Key | 操作 | Action |
| --- | --- | --- |
| `Enter` / `2` | 确认菜单选择 / 直达地下关 | Confirm selection / start World 1-2 |
| `←` `→` / `Space` / `Shift` | 移动 / 跳跃 / 加速 | Move / jump / run |
| `Tab` / `V` | 切换 AI 托管 / 切换面板详情 | Toggle autopilot / detailed view |
| `Esc` / `F6` / `F9` | 暂停并管理三个槽位 / 快存 / 快读 | Pause and manage saves / quicksave / quickload |
| `F12` / `Shift+F12` | 截取窗口 / 隐藏界面截图 | Capture the window / game only |

## 评测与训练 · Evaluation and training

用以下命令分别评测两关。加上 `--render` 可打开游戏窗口观看回放。示例训练命令会在 `rl_runs/` 下创建一次新训练的记录。

Evaluate each checkpoint headlessly or append `--render` to watch. The last command starts a new training run. Choose `ppo`, `dqn` or `ddqn` with `--algo`.

```powershell
python -m rl.evaluate --level level1 --checkpoint rl_runs/ppo_v5_l1_robust/best_model.pt --episodes 1 --device cpu
python -m rl.evaluate --level level2 --checkpoint rl_runs/ppo_v5_l2_master/best_model.pt --episodes 1 --device cpu

python -m rl.train --algo ppo --level level1 --episodes 600 --random-noop-max 20
```

## 实验记录 · Experiments

![DQN、Double DQN 与 PPO 训练曲线对比](experiments/comparison_plots/compare_dqn_ddqn_ppo.png)

[17 组训练日志与曲线 · Training metrics and plots](experiments/runs/) · [历史评测记录 · Evaluation results](experiments/summaries/evaluations/)

## 测试 · Tests

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

[操作说明 · Controls](操作说明.md) · [项目结构 · Project structure](PROJECT_STRUCTURE.md)

## 致谢 · Credits

本项目基于 Justin Armstrong 的 [Mario-Level-1](https://github.com/justinmeister/Mario-Level-1) 扩展，保留了原作者署名。游戏角色、图像、音频和字体归各自权利人所有。

Based on [Mario-Level-1](https://github.com/justinmeister/Mario-Level-1) by Justin Armstrong. Characters, graphics, audio and fonts belong to their respective owners.
