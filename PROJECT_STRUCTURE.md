# Super Mario Bros · RL Edition 项目文件结构说明

本项目基于 Pygame 与纯 PyTorch（无需外部 Gym/SB3 依赖）实现，包含**双关卡有限状态机（World 1-1 + 瓦片拼图 World 1-2 地下关）**、**3 槽位跨关存取档与一键截图**、**任天堂红白机风格 UI / 开发者作弊面板**以及 **DQN / Double DQN / 独立双主干 PPO 强化学习引擎与游戏内实时 AI 托管 HUD**。

---

## 一、 项目整体目录树

```text
SuperMario-RL/
├── mario_level_1.py              # 主程序入口（启动游戏窗口、配置 OpenMP 环境变量）
├── PROJECT_STRUCTURE.md          # 本文件：项目目录结构与模块职责总览
├── data/                         # 游戏核心引擎（MVC / 有限状态机架构）
│   ├── constants.py              # 全局物理常量、状态枚举、键值与关卡标识 (LEVEL1 / LEVEL2)
│   ├── setup.py                  # 绝对路径资源加载、安全音频降级、关闭中文输入法冲突
│   ├── main.py                   # 顶层有限状态机注册表 (MAIN_MENU / LOAD_SCREEN / LEVEL1 / LEVEL2)
│   ├── tools.py                  # 主循环 Control、虚拟时钟 step_frame、快捷键、作弊与 AI 调度
│   ├── game_sound.py             # 背景音乐与音效状态机
│   ├── save_manager.py           # 3 槽位版本化 JSON 跨关存档管理器（含缩略图与校验）
│   ├── screenshot_manager.py     # 窗口截图与纯净帧的 PNG 保存
│   ├── run_history.py           # 随存档保存的通关与辅助使用记录
│   ├── ai_controller.py          # 游戏内 Tab 键 AI 托管控制器（按关卡切换权重 + 贴墙卡死自动后撤助跑脱困）
│   ├── levels/
│   │   └── level2.json           # World 1-2 地下关数据驱动地图配置（地面/深坑/水管/砖箱/敌波）
│   ├── states/                   # 有限状态机各游戏状态
│   │   ├── main_menu.py          # 主菜单（1-1 开始、读档、1-2 地下关直选，支持自定义封面）
│   │   ├── load_screen.py        # 过关/复活过渡加载屏（按 CURRENT_LEVEL 动态路由 1-1 / 1-2）
│   │   ├── level1.py             # World 1-1 主关卡（通关进城堡后自动流转至 World 1-2）
│   │   ├── level2.py             # World 1-2 地下关（继承 Level1，由 tile_set.png 动态拼图生成）
│   │   └── results.py            # 双关结算页面
│   └── components/               # 面向对象实体与 UI 组件
│       ├── mario.py              # 马里奥角色状态机（走/跑/跳/大马里奥/火力花/无敌/旗杆）
│       ├── enemies.py            # 板栗仔 (Goomba) 与乌龟 (Koopa) 敌人实体
│       ├── bricks.py             # 普通砖块、多金币砖、无敌星砖与碎块粒子
│       ├── coin_box.py           # 问号箱（金币/超级蘑菇/火焰花/1UP 蘑菇）
│       ├── powerups.py           # 道具实体（蘑菇、火焰花、无敌星、火球）
│       ├── collider.py           # 地形/水管/台阶碰撞体
│       ├── flagpole.py           # 终点旗杆、旗帜与旗顶
│       ├── castle_flag.py        # 终局城堡升旗动画
│       ├── checkpoint.py         # 刷怪波次、旗杆与城堡触发检查点
│       ├── coin.py               # 顶箱弹出金币动画
│       ├── flashing_coin.py      # 顶部 HUD 闪烁金币图标
│       ├── score.py              # 击杀/顶箱/拉旗浮动得分特效
│       ├── info.py               # 顶部红白机像素信息栏（动态显示 WORLD 1-1 / 1-2）
│       └── ui_overlay.py         # 任天堂红白机风格叠加层（金色键帽提示栏、PPO 雷达 HUD、作弊面板、存取档弹窗）
├── rl/                           # 纯 PyTorch 强化学习引擎（与主游戏解耦，支持无头高速训练）
│   ├── __init__.py               # 惰性导出接口（导入时不初始化 Pygame 窗口）
│   ├── mario_env.py              # Gymnasium 风格 MDP 环境：4x13x16 语义网格 + 16 维雷达 + 6 动作 + 多关卡 + 随机开局抖动
│   ├── ppo_agent.py              # 独立 Actor/Critic 双主干 PPO（GAE + Clip + Huber Critic + 线性退火）
│   ├── ddqn_agent.py             # Vanilla DQN / Double DQN 对照基线与 uint8 经验回放池
│   ├── logger.py                 # 训练指标 CSV 记录器与 300 DPI Matplotlib 曲线/多算法对比绘图
│   ├── train.py                  # 统一无头 GPU 训练 CLI（支持 --algo / --level / --reward-mode / --random-noop-max）
│   └── evaluate.py               # 统一模型评测与 60 FPS 实机观摩 CLI
├── rl_runs/                      # 游戏运行期实际加载的精简正式模型权重（仅 2 个文件，约 14.7 MB）
│   ├── ppo_v5_l1_robust/
│   │   └── best_model.pt         # World 1-1 鲁棒通关权重（随机开局 100% 通关，自动用于 1-1 托管）
│   └── ppo_v5_l2_master/
│       └── best_model.pt         # World 1-2 地下关专属权重（随机开局 100% 通关，自动用于 1-2 托管）
├── experiments/                  # 独立归档的实验过程数据与图表（直接用于课程设计报告撰写）
│   ├── comparison_plots/         # 多算法 300 DPI 横向对比图（compare_dqn_ddqn_ppo.png 等）
│   ├── summaries/                # 实验汇总表、吞吐率统计与 evaluations/ 评测记录 CSV
│   └── runs/                     # 17 组实验各自的 metrics.csv 及 reward / max_x / loss_q 三张曲线图
│       ├── dqn_baseline/         # Vanilla DQN 基线实验
│       ├── ddqn_main/            # Double DQN 对比实验
│       ├── ppo_clear_main/       # 共享主干 PPO 消融实验
│       ├── ppo_v2_clear/         # 独立双主干 PPO 速通版（100% 通关）
│       ├── ppo_v4_master/        # 拟人化全能版（限速 + 能耗约束 + 主动踩怪顶箱）
│       ├── ppo_v5_l1_robust/     # 最终 World 1-1 20 帧随机开局鲁棒版训练记录
│       └── ppo_v5_l2_master/     # 最终 World 1-2 地下关 20 帧随机开局训练记录（及其他历史对照实验）
├── tests/                        # 自动化单元测试套件
│   ├── test_phase1.py            # 阶段 1 测试（7 项）：虚拟时钟、多键跳跃、存取档、损坏存档容错、截图
│   ├── test_phase2.py            # 阶段 2 测试（8 项）：观测/动作空间、防刷分高水位奖励、限速、DDQN/PPO 闭环
│   ├── test_phase3.py            # 阶段 3 测试（6 项）：地下关、跨关联动、AI 托管、作弊面板、通关记录及存档覆盖确认
│   └── test_ai_recovery.py       # AI 脱困回归测试（4 项）：贴高水管后撤助跑、后方深坑/敌人安全检测与 Tab 重置
├── resources/                    # 游戏静态美术、音效、音乐与像素字体资源
│   ├── graphics/                 # 精灵图集（tile_set.png、mario_bros.png、enemies.png 等）
│   ├── music/                    # 背景音乐 (.ogg)
│   ├── sound/                    # 游戏音效 (.ogg)
│   └── fonts/                    # 复古像素字体 (Fixedsys500c.ttf)
├── saves/                        # 运行时生成的 3 槽位存档 JSON 与缩略图 (slot_1..3)
└── screenshots/                  # 运行时按 F12 生成的游戏截图 (.png)
```

---

## 二、 常用运行与验证命令

在项目根目录执行。测试使用的无窗口模式仅建议在单独的终端中启用。

```powershell
# 1. 启动主游戏（支持手玩、Tab AI 双关连刷托管、C 作弊面板、F6/F9 存取档、F12 截图）
python mario_level_1.py

# 2. 运行全部自动化单元测试
$env:KMP_DUPLICATE_LIB_OK="TRUE"; $env:SDL_VIDEODRIVER="dummy"; $env:SDL_AUDIODRIVER="dummy"
python -m unittest discover -s tests -p "test_*.py" -v

# 3. 单独 60 FPS 观摩 World 1-1 或 World 1-2 训练模型
python -m rl.evaluate --checkpoint rl_runs/ppo_v5_l1_robust/best_model.pt --level level1 --render --episodes 1
python -m rl.evaluate --checkpoint rl_runs/ppo_v5_l2_master/best_model.pt --level level2 --render --episodes 1
```
