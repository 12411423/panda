# Panda 课件任务重建记录

日期：2026-11-16，Asia/Shanghai。所属项目：`/home/sustech/panda_sac_project`，与 Ballbot、击球、Piper 和 Isaac Lab 实验分开。

**当前状态：工程重建、离线检查和短功能试跑通过；正式训练未执行，学习效果与任务成功率未验收。** 用户选择了“按课件重建，列明缺失项”。本实现为 `guide_reconstruction_v1`，不冒充 Windows 原 v13 源码或原配置。

## 来源与改动范围

已参考历史[系统审计报告](/home/sustech/sac_env_audit/20261112_165518/ubuntu_5090_sac_env_report.md)、本项目 [PHASE1_REPORT.md](PHASE1_REPORT.md) 和[原指导文件](/home/sustech/panda_rl_compare/Panda机械臂SAC避障_小白完整操作指南_Win11_RTX5080.docx)。指导文件 SHA256：`ff5e6ffe032dea9d7b2e8b5ab7412d14fd5bad9371a0ae75135401069d0be9b0`；提取的 685 段文本保存在 `docs/guide_extracted.txt`。文件内容仅作参考，没有照搬 Windows 安装命令或历史成绩。

原来本项目只有基础仿真验证；现在新增 `src/sac_mujoco/`、派生场景、完整参数、训练/评测/渲染入口和测试，更新 README 与训练 TXT。修改前的依赖文件及说明在 `runs/reconstruction_20261116/before/`。未移植或修改旧 `panda_rl_compare`，也不依赖其中的待接入配置。

官方资产仍来自 Google DeepMind Menagerie，commit 为 `370c43965323c0944b433b202aac5058b5f907a9`。本次再次核对原目录 **80 个文件 SHA256 全部不变**。官方质量、惯量、关节限位和执行器力限保留；课件要求的伺服增益仅在新增派生场景生效。原始 `assets/franka_emika_panda/` 未改写。

所有新增安装与文件写入限定在此 Panda 工程内，未执行 sudo、驱动/Toolkit 更新、系统 Python 修改、`.bashrc` 修改或其他项目环境安装。没有为本任务向 Ballbot 的实验时间线追加跨项目结果；也未重新对其他项目做全量功能验收。

## 实际环境

| 组件 | 本项目实际值 |
|---|---|
| Python | 独立 CPython 3.11.15，`.python/` 和 `.venv/` 位于本项目 |
| PyTorch | 2.11.0+cu128，CUDA runtime 12.8 |
| GPU | NVIDIA RTX 5090，CC 12.0；本次实际 CUDA 矩阵乘通过 |
| MuJoCo | 3.17.0，CPU 物理积分 |
| Gymnasium / NumPy | 1.2.0 / 2.4.6 |
| PyYAML | 6.0.3 |
| Stable Baselines3 | 新增 2.8.0，用于 SAC/PPO |
| 视频 | imageio-ffmpeg 0.6.0，H.264 / yuv420p |
| uv | 保留现有 0.11.7 |

3.11.16 在原部署时的 uv 目录不可用，沿用已验收的 3.11.15，没有重复更换 Python。新增 SB3 及其依赖后，**所有先前锁定包的版本均未改变**，`uv pip check` 检查 59 个安装包通过，详见 `dependency_delta.json`、`uv_lock.log`、`uv_sync.log`。

启动统一使用 `./scripts/python.sh`：只清理子进程继承的 Conda/Python/动态库变量。实测 `LD_LIBRARY_PATH=null`、`foreign_conda_libraries=[]`。父 Bash 仍可能打印已有的 Conda `libtinfo` 提示，但本次 Python 中没有加载外部 Conda 库；没有为消除提示而修改全局环境。

## 课件明确给出的参数及实际实现

| 项目 | 实现 |
|---|---|
| 模型结构 | 实际 `nq=9, nv=9, nu=8`；7 臂关节、2 耦合夹爪坐标；未强改维度 |
| 观测 | TCP 位置 3 + 速度 3 + 目标相对位置 3 + 目标速度 3 + 航点相对位置 3 + 5×(障碍相对位置 3、速度 3) = 45；空槽补零 |
| 动作 / IK | `a∈[-1,1]^3`，`Δp=0.08*a`；`dq=Jᵀ(JJᵀ+0.08²I)⁻¹Δp` |
| 物理时序 | `dt=0.002` 秒，10 次真实 `mj_step()` / 控制步；TCP 速度差分除以 0.02 秒 |
| 臂伺服 | 派生场景七臂执行器 `gainprm=4500`、`biasprm=[0,-4500,-450]`，保留原力限；夹爪伺服保留官方参数 |
| 训练建议 | 600,000 步，SAC warmup 5,000；训练种子 0/1/2；batch 256 / buffer 300,000 来自课件建议起点 |
| 回合 / 指标 | 250 步（课件示例与建议范围内选择）；到达 ≤0.10m，精度 ≤0.05m |

关节位置仅在官方 home reset 时设置；运动通过 IK 计算关节目标、写入 `data.ctrl` 后积分。`mj_forward()` 仅刷新积分后的派生量与接触，不代替积分。离线 Jacobian 数值差分测试使用单独的 `MjData`，不用于生成运动。

原文“单步最多 8cm”与公式的向量范数存在歧义：当前按明确公式逐分量乘 0.08，因此三轴同时取 1 时位移**意图**范数为约 0.139m，实际 TCP 位移由伺服/动力学决定。没有擅自增加球面归一化。

### 表 6 奖励

每项原始数值写入 `info.reward_terms`，求和后仅乘一次 0.10。

| 项 | 原始项 |
|---|---|
| 目标距离 | `-500 * 0.5 * d²` |
| 障碍接近 | `-12 * Σ(1/(1+d_obs))^26`，所有活动障碍求和 |
| 进度 | `+6 * (d_prev-d_now)` |
| 近目标吸附 | `+5 * max(0.20-d,0)` |
| 精度命中 | 首次进入 `d<=0.05` 时 `+15`，每回合仅一次 |
| 安全硬罚 | `-70 * max(0,0.07-min(d_obs))`，只罚最近障碍 |
| 真实碰撞 | 控制步的任一子步发生机器人-障碍原生接触时 `-45` |
| 动作平滑 | `-Σ(a_t-a_prev)²`，reset 后前一个动作取零 |
| 回合末放弃 | 截断且最终 `d>0.05` 时 `-40*d` |

`d_obs` 采用 `mj_geomDistance`：每个球障碍与所有启用的机器人碰撞几何的最小有符号表面距离；负值表示穿透。碰撞由 MuJoCo contact 判断，不能用距离阈值冒充原生接触。桌面、自碰撞仍由物理引擎求解，但不纳入课件的机器人-障碍指标。

“截断且未达标”原文没有源代码定义，当前解释为最终误差仍大于精度阈值 0.05m；首次精度奖励则按文字“一次性”实现。航点已经进入观测，但原文没有航点奖励公式/系数，因此 `waypoint_progress=0.0`，不编造原版奖励。回合到 250 步截断，不因短暂到达或碰撞提前结束，避免混淆全回合无碰撞指标。

## 缺失信息与已经采用的工程假设

下列默认值均可在 `configs/panda_v13.yaml` 检查；**可运行不代表与原工程相同**。

| 缺失项 | 当前重建选择 |
|---|---|
| 原 `paper_panda.xml`、基座/桌面、TCP 和初始关节姿态 | 官方 home；hand 局部 TCP `[0,0,0.1034]`；桌面中心 `[0.4,0,-0.03]`、半尺寸 `[0.55,0.60,0.03]`，地面 z=-0.065 |
| 工作空间与球尺寸 | 采样边界 `[0.15,-0.45,0.15]` 到 `[0.75,0.45,0.80]`；球半径 0.04m |
| 目标/障碍运动 | 三轴带种子相位的正弦轨迹；目标振幅 0.015m、频率 0.15Hz；障碍 0.025m、0.20Hz |
| 完整距离与障碍数量课程 | 目标半径从 `[0.10,0.20]` 线性到 `[0.30,0.40]`；最大障碍数 `1+floor(4*progress)`，再均匀抽取 1..最大数 |
| 阻挡墙的具体生成 | 40% 进度后引入（课件有此描述），概率线性升至工程选择的 0.30；墙位于起点到目标中点，球心间距 0.10m；侧向航点额外间距 0.12m，到航点 0.07m 后关闭 |
| reset 几何筛选 | 目标、障碍基准位置在边界内，初始机器人-障碍净距至少 0.02m，至多 500 次重采样；没有宣称全部目标 IK 可达或所有墙必须绕行 |
| SAC 原网络及优化代码 | SB3 SAC；lr=3e-4、gamma=0.99、两层 256 ReLU、tau=0.005、每交互步一次梯度迭代；自动熵，target entropy=-0.20×3（0.20在课件建议范围内） |
| PPO 配置 | 课件未给出 PPO；共用任务，lr/gamma/网络同 SAC；n_steps=1000、batch=250、epochs=10、GAE=0.95、clip=0.20、熵系数 0、vf=0.5、grad clip=0.5 |

正弦轨迹以初始相位为参考，最大偏移可达每轴两倍振幅；目标默认采样留足该余量，障碍基准点检查边界但运动过程不保证始终留在该边界。工作空间是采样边界，不是实机安全围栏。没有添加全局规划器、人工绕行控制或事先验证每个场景可解的机制。

当前官方 home 的 TCP 约 `[0.554499,0,0.521102]`，与课件冒烟示例 `[0.307,0,0.487]` 不同。不能靠篡改输出数字对齐；精确对齐需要原 MJCF、TCP 定义和 home 关节值。

**若要进一步精确复现，最需要补充：** 原工程完整 `panda_v13.yaml`；原场景/TCP/home 定义；目标和障碍的采样/运动/课程代码；航点奖励及切换公式；原 SAC 网络、归一化、熵和终止实现。若确实要做“抓取”，另需物体资产、夹爪动作/闭合时机及抓取成功定义。目前固定打开夹爪，仅实现课件实际描述的三维到达与避障。

## 评测与模型选择

两个方法使用同一个 Gymnasium 环境、观测、动作、奖励、控制周期和课程，按相同环境交互预算比较，算法的优化次数分别记录，不强行当作同一种计数。

- 固定验证：每 25,000 个训练交互步，`set_curriculum(1.0)`，k=1..5 各 4 回合，共 20；种子为 `10000+k*100000+i`。在对应训练更新完成后评测。
- 最终独立测试：最终预算权重，k=1..5 各 20 回合，共 100；种子为 `20000+k*100000+i`；不参与 best 选择。
- best 按固定验证的五档平均成功率选取，而非课程变化下的训练 mean20。这是明确的工程选择，未照搬原版按 mean20 存 best 的缺陷，也未把课件 v14 建议的“10普通+10阻挡、按阻挡成功率”冒充当前实现。
- `reach_rate`：回合曾到目标 0.10m 内；`no_collision_rate`：整回合无机器人-障碍接触；`success_rate`：二者同时成立。`safe` 和 `accuracy` 分母是控制步；两个口径独立检验。
- 支持独立 `--blocked-only` 测试，输出阻挡子集成功率与航点到达率，但“blocked”表示按墙规则构造，未进行几何必绕行认证。
- 六次正式实验完成后，`compare_panda.py` 按三个独立训练种子报告均值/样本标准差；拒绝 functional、重复算法/种子、源代码或配置不同、预算不等或评测场景不配对的记录。

表 9 演示筛选默认 `block-thresh=0.18, min-block=3, min-dist=0.35, reach-tol=0.10, final-tol=0.07`，还要求无碰撞。没有合格回合时只写筛选记录，**不回退生成容易场景的替代成功片**。筛选视频本身不用于统计成绩。

## 实际执行与结果

所有相对证据路径以下列目录为根：`runs/reconstruction_20261116/`。

| 检查 | 结果与证据 |
|---|---|
| 自动化 | `27 passed in 3.43s`，`pytest_final.log`；包括表6数值、一次性奖励、接触、填零、每步10次积分、确定性、IK Jacobian 差分、指标分母及拒绝无效比较 |
| Gymnasium checker | 通过；对无穷观测边界给出两条提示，状态和观测实际值全部检查为有限数 |
| 连续物理 | 1/3/5 障碍三组各 250 控制步，共 7,500 次积分、每组仿真5秒；无 NaN、warning、臂关节越限；最大关节速度约0.308rad/s，最大TCP单步位移约4.07mm；`task_integration.json` |
| 接触记录 | 未训练的正弦演示发生障碍接触；上述三组最大记录穿透约1.88mm，是有限刚度接触，不能写成全程无碰撞或学会避障 |
| CUDA / 库隔离 | 真实 RTX5090 矩阵乘通过，无外部Conda动态库；`runtime.json` |
| SAC，最终代码功能检查 | CPU、32交互步；16梯度迭代；actor/critic/entropy各16次实际optimizer.step，共48次；`verified/functional_sac/result.json` |
| PPO，最终代码功能检查 | CPU、32交互步；4优化epochs、8次实际policy optimizer.step；`verified/functional_ppo/result.json` |
| 权重与评测CLI | 两方法均保存并重新加载.zip、确定性评测自然到达8步测试回合上限；`verified/sac_success.json`、`verified/ppo_success.json` |
| 两把评测尺子 | 同输入的success/sweep逐回合与指标完全相同；`paired_cli_check.json`。重复运行同场景不当作新增独立样本 |
| 渲染与视频 | EGL与GLFW各640×480、50fps、100帧、2秒H.264；全帧解码、首末帧变化检查通过，图像人工检查；`task_egl.mp4`、`task_glfw.mp4`、`video_decode.json` |
| 实际播放 | `/usr/bin/ffplay -an -autoexit` 播放EGL视频，正常exit0；`playback.log` |
| 策略渲染/选片 | PPO短功能权重渲染成功；SAC一回合筛选未找到合格绕行，不生成虚假成功片；`verified/ppo_functional_render.*`、`verified/no_false_success.selection.json` |
| 源码与资产 | 两个最终功能测试指纹一致；运行前后源码哈希不变；官方80资产哈希不变；`final_source_sha256.json`、`task_integration.json` |

为校正统计单位，本轮先执行两个32步试跑，再对最终计数代码各复核一次，累计 **4×32=128 个短功能训练交互步**。前两个目录 `functional_sac/`、`functional_ppo/` 保留原始数据，其中旧字段 `optimizer_updates` 实际是 SB3 `_n_updates`（SAC梯度迭代/PPO优化epochs），不能直接解释为优化器step；最终 `verified/` 同时独立记录学习单位和实际optimizer.step次数。没有源 checkpoint，均从随机初始化开始；不是四个有效性能实验，也不能用这些回合成功率评价算法优劣。

**正式训练预算/实际新增正式更新均为0；未完成600k训练、三种子比较或课件性能复现。** 默认600k×两方法×三种子=3,600,000交互步只是 TXT 中待用户执行的方案，没有自动提交或后台启动。

## 复核命令和后续

```bash
cd /home/sustech/panda_sac_project
./scripts/python.sh -m pytest -q -p no:cacheprovider tests
./scripts/python.sh -m sac_mujoco.envs.panda_paper_like --smoke-test
./scripts/python.sh train_panda.py --algorithm sac --dry-run
./scripts/python.sh train_panda.py --algorithm ppo --dry-run
```

本次实际短试跑命令为 `train_panda.py --algorithm sac|ppo --smoke-test --output-dir runs/reconstruction_20261116/verified/functional_sac|functional_ppo`，由 `scripts/python.sh` 启动；这些输出目录已存在，请勿原样重跑覆盖。其余复核、600k训练、成对评测、视频和六次实验比较的完整可复制命令已写入 [TRAINING_COMMANDS.txt](TRAINING_COMMANDS.txt)。

原 Windows `.pt` 不兼容本工程 `.zip`；未实现保留回放池、优化器、课程与随机状态的精确续训，所以不提供虚构的 `--resume`。未来取得原资料后，先逐项核对上述假设，再创建新实验组，不与当前重建环境混合统计。

实现接口参考 [MuJoCo 官方 API](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html)、[SB3 SAC 2.8.0](https://stable-baselines3.readthedocs.io/en/v2.8.0/modules/sac.html) 与 [SB3 PPO 2.8.0](https://stable-baselines3.readthedocs.io/en/v2.8.0/modules/ppo.html)。具体本机兼容性结论来自上述实际检查。
