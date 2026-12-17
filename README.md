# SuperMario-RL

在 Pygame 中手玩 World 1-1 和地下关 World 1-2，或在主菜单选择 **AI AUTO PLAY** 观看 PPO 连续通关。游戏中随时按 `Tab` 切换控制权，按 `V` 查看 AI 感知的地形、动作概率和实际执行的动作。

Play both levels or select **AI AUTO PLAY** to watch a pretrained PPO agent. Press **Tab** to take over and **V** to inspect its decisions. This Python course project includes PyTorch implementations of PPO, DQN and Double DQN.

## V6 自动通关 · V6 playthrough

![V6 连续通过两关，依次展示简洁状态条、感知雷达、动作概率和通关结算](docs/ai-playthrough.gif)

**World 1-1 → 1-2** · 43,750 分 · 7 枚金币 · 剩余 3 条命 · 未跳关或使用作弊功能

实机录像以 2 倍速播放，缩短了计分和加载等待时间。 [V5 历史录像](https://github.com/Charles-Ziang/SuperMario-RL/blob/3edb013f3089529d01247c015224edc9ec8d19a3/docs/ai-playthrough.gif)

V6 cleared both levels in one run without skips or cheats. The replay runs at 2× speed with shorter scoring and loading sequences.

## 游戏界面 · Screenshots

| 主菜单 · AI auto play | 第一关 · Status |
| :---: | :---: |
| ![主菜单选中 AI AUTO PLAY](docs/screenshots/menu.png) | ![第一关左上角的简洁托管状态条](docs/screenshots/status.png) |
| **地下关 · Radar** | **动作概率 · Presentation** |
| ![地下关的感知雷达与模型建议](docs/gameplay-preview.png) | ![大字模式中高亮显示大跳动作](docs/screenshots/presentation.png) |
| **键位速查 · Help** | **通关结算 · Results** |
| ![暂停时打开的操作键位速查](docs/screenshots/help.png) | ![两关通关结算，显示分数和辅助记录](docs/screenshots/results.png) |

## 快速开始 · Quick start

在独立的 Python 环境中运行。已在 Windows、Python 3.13.9 和 Pygame 2.6.1 下测试。两关的权重都随仓库提供，可直接用 CPU 运行。

Run these commands in a fresh Python environment. V5 and V6 checkpoints for both levels are included and run on CPU.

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
| `Tab` / `V` | 切换托管 / 循环显示状态条、雷达、大字模式 | Toggle autopilot / cycle the three AI views |
| `H` | 暂停并查看键位，再按一次继续 | Pause for help / resume |
| `Esc` / `F6` / `F9` | 暂停并管理三个槽位 / 快存 / 快读 | Pause and manage saves / quicksave / quickload |
| `F12` / `Shift+F12` | 截取窗口 / 隐藏界面截图 | Capture the window / game only |

## V6 接管实验 · Robust takeover

在两关共 64 个固定的模拟玩家扰动快照中，完整 V6 通关 **61 次**。同样的前瞻控制器搭配 V5 权重也通关 61 次，说明这组实验的主要提升来自控制器。

| 权重 · Weights | 控制器 · Controller | 1-1 | 1-2 | 合计 · Clears |
| --- | --- | ---: | ---: | ---: |
| V5 | V5 | 17/32 | 14/32 | 31/64 |
| V6 | V5 | 16/32 | 17/32 | 33/64 |
| V5 | V6 | 31/32 | 30/32 | 61/64 |
| V6 | V6 | 31/32 | 30/32 | **61/64** |

The V6 controller cleared 61 of 64 fixed handoff scenarios with either set of weights. These results cover two specific maps and simulated inputs. [评测方法、逐局数据与复现命令 · Methods and data](experiments/takeover_v6/README.md)

## 评测与训练 · Evaluation and training

第一条命令比较四组接管配置。随后两条命令单独评测 V6 权重，不启用前瞻控制器，加上 `--render` 可观看回放。最后一条命令开始新的训练，在 `rl_runs/` 下保存模型与 CSV 指标。

Run the takeover benchmark first, or use `rl.evaluate` to test individual policies without lookahead. Choose `ppo`, `dqn` or `ddqn` with `--algo` for training.

```powershell
python -m rl.evaluate_takeover --out rl_runs/recheck

python -m rl.evaluate --level level1 --checkpoint rl_runs/ppo_v6_l1_takeover/best_model.pt --episodes 1 --device cpu
python -m rl.evaluate --level level2 --checkpoint rl_runs/ppo_v6_l2_takeover/best_model.pt --episodes 1 --device cpu

python -m rl.train --algo ppo --level level1 --episodes 600 --random-noop-max 20
```

## 历史实验 · Earlier experiments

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
