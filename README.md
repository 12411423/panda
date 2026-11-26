# Panda MuJoCo：课件任务重建与 SAC/PPO 对比

独立工程位于 `/home/sustech/panda_sac_project`。当前包含官方 Panda 资产、派生场景、45 维观测、3 维动作、阻尼伪逆 IK、真实物理积分、课件表 6 奖励，以及共用同一任务的 Stable Baselines3 SAC/PPO 训练、评测和渲染入口。

实现标识为 `guide_reconstruction_v1`。文件名 `panda_v13.yaml` 用于对应课件入口，**不是找回的 Windows 原配置**。课件缺失的信息及本次采用的工程假设见 [RECONSTRUCTION_REPORT.md](RECONSTRUCTION_REPORT.md)。

2026-11-17：旧课程 SAC seed0 已完成600k，独立100回合成功率23%。发现旧课程的5障碍仅在进度100%才可抽到，训练实际零曝光；固定验证从300k时25%降到600k时5%。当前仅启动一组 `configs/panda_v14_curriculum.yaml` 的独立300k改进实验，三段各100k，实际样本曝光写入日志；奖励、网络、控制不变。测试固定使用原0.30-0.40m场景。达到300k后退出学习，再自动冻结评测旧300k/旧600k/新300k，不追加下一轮。状态与分析见 [本轮目录](runs/improve_20261117_300k_01/) 和 [统一实验简记](EXPERIMENT_LOG.md)。尚未达到稳定避障的性能验收。

## 快速验证

本轮完成更新（2026-11-17 18:40）：300k训练于18:22停止、18:29完成冻结分析。新配对100回合成功率：旧300k=16%、旧600k=29%、新300k=13%。5障碍实际训练178回合，覆盖缺陷已修复，但本轮课程方案未提高成绩，不提升为有效默认方案，不自动追加训练。[完整分析及限制](runs/improve_20261117_300k_01/analysis/REPORT.md)。

```bash
cd /home/sustech/panda_sac_project
./scripts/python.sh -m pytest -q -p no:cacheprovider tests
./scripts/python.sh -m sac_mujoco.envs.panda_paper_like --smoke-test
./scripts/python.sh train_panda.py --algorithm sac --dry-run
```

短算法检查会实际学习 32 步，使用 CPU、小缓存及 8 步回合，记录为 `functional`；不用于成绩比较。下列目录必须尚不存在：

```bash
./scripts/python.sh train_panda.py --algorithm sac --smoke-test --output-dir runs/my_sac_smoke
./scripts/python.sh train_panda.py --algorithm ppo --smoke-test --output-dir runs/my_ppo_smoke
```

渲染无训练的 IK/执行器运动；不足一个回合的片段明确标记 `complete=false`、`success=null`：

```bash
./scripts/python.sh render_panda.py --untrained-demo --backend egl --episodes 1 --num-obstacles 3 --max-steps 100 --output runs/my_task_demo.mp4
```

完整的人工训练与比较指令见 [TRAINING_COMMANDS.txt](TRAINING_COMMANDS.txt)。正式比较默认每个算法/种子 600,000 步、训练种子 0/1/2，共 6 个独立策略、3,600,000 交互步。这里只提供命令，没有启动这些训练。

## 参数和评测约定

- 每个控制步执行 10 次 `mj_step()`，物理步长 0.002 秒，控制周期 0.02 秒。步进时只改执行器目标，不直接改关节位置。
- 官方结构为 `nq=9, nv=9, nu=8`：7 个臂关节、2 个耦合夹爪坐标，7 个臂执行器与 1 个夹爪执行器。三维动作由 IK 转成七关节目标。
- 表 6 奖励各项独立输出，再统一乘 0.1；一次性精度奖励每回合最多一次。没有给出公式的航点奖励默认 0，航点相对位置已进入观测。
- 仅自建派生场景按课件设置臂伺服增益 4500、速度反馈 -450；官方原始 MJCF、质量、惯量、限位和网格保留。
- `safe_rate` 是控制步无碰撞比例；`no_collision` 是整个回合无机器人与障碍接触；`success` 是曾进入目标 0.10 米内且全回合无此类接触。桌面和自碰撞不计入这个障碍指标，仍参与物理求解。
- 固定远目标评测使用 `set_curriculum(1.0)`。每 25,000 训练步用独立验证种子评测 20 回合，按固定验证成功率保存 best；最终预算策略另外测试 100 回合。验证/测试种子分开，两个方法使用配对场景。
- 比较采用最终预算策略的独立测试集，按三个训练种子求均值、标准差；拒绝功能测试、重复策略、预算或源码不一致的记录。best 权重不混入最终预算比较。
- 当前是末端到达/动态避障任务，夹爪保持打开，没有可抓物体、抓取成功判定、力矩控制或实机部署。原 Windows `.pt` 与本工程 SB3 `.zip` 不兼容；没有精确续训入口。

## 独立环境

Python 3.11.15、torch 2.11.0+cu128、MuJoCo 3.17.0、Gymnasium 1.2.0、Stable Baselines3 2.8.0。依赖以 `pyproject.toml` 和 `uv.lock` 为准。

`scripts/python.sh` 清理继承的 `LD_LIBRARY_PATH`、Conda 和 Python 路径变量，只影响子进程；请优先使用它。直接激活 `.venv` 不能消除父 shell 的动态库污染。同步依赖使用 `./scripts/uv.sh sync --locked`。系统 Python、驱动、Toolkit、`.bashrc`、Ballbot、Isaac Lab 和旧 `panda_rl_compare` 均不作为本次修改目标。

## 目录

```text
assets/franka_emika_panda/   官方模型，80 个文件保持原样
assets/PANDA_PROVENANCE.json 官方 commit 与逐文件 SHA256
assets/scenes/paper_panda.xml 默认配置的派生 MJCF 快照
configs/panda_v13.yaml      参数及缺失项的显式假设
src/sac_mujoco/             任务、奖励、IK、SB3 算法、训练/评测/渲染
src/panda_sim/              第一阶段官方模型验证工具
train_panda.py              SAC/PPO 统一训练入口
eval_success.py            回合指标评测
eval_obstacle_sweep.py      相同场景下的过程指标评测
render_panda.py             EGL/GLFW 渲染
make_demo_around.py         课件表 9 筛选；没有合格回合则不生成替代视频
compare_panda.py            六次正式实验的配对比较
scripts/                   独立启动、CUDA/物理检查、基础桌面演示
tests/                     奖励、物理、IK、接口与评测口径检查
runs/reconstruction_20261116/ 本次检查及两个功能测试的原始证据
runs/phase1_20261114/       历史基础环境验证证据
docs/guide_extracted.txt    参考 DOC 的提取文本
pyproject.toml / uv.lock    锁定依赖
.python/ / .venv/ / .cache/ 项目私有 Python、环境和缓存
```

运行时从官方 MJCF 和实际 YAML 在内存中构建场景，保证修改配置能生效；`assets/scenes/paper_panda.xml` 是默认配置快照。历史 [PHASE1_REPORT.md](PHASE1_REPORT.md) 记录当时仅完成基础环境的状态，本次进展以重建报告为准。
