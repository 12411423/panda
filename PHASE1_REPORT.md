# Panda MuJoCo 第一阶段部署与验证报告

日期：2026-11-14，Asia/Shanghai。项目目录：`/home/sustech/panda_sac_project`。

**第一阶段基础验收通过。** 已完成项目私有Python与虚拟环境、cu128 PyTorch、MuJoCo3.17、基础依赖、官方Panda完整资产副本、原始执行器运动、物理状态检查、GLFW/EGL渲染、H.264视频生成与桌面播放。13项自动检查通过。没有实现SAC/PPO算法、奖励、IK、自定义观测或正式训练；实际新增训练更新为0。

Python3.11.16在当前uv0.11.7的下载目录中不可取得，精确请求返回`No download found`，按“优先参考”要求改用项目私有CPython3.11.15；其余关键版本匹配本次要求。没有升级全局uv或修改已有Conda来强行对齐补丁版本。

## 1 范围与已有内容的处理

先读取了[此前环境审计](/home/sustech/sac_env_audit/20261112_165518/ubuntu_5090_sac_env_report.md)，确认已有驱动580.173.02、CUDA Toolkit12.6、图形库、uv和官方Menagerie克隆。保留这些可用内容，不重新安装系统软件。`/home/sustech/panda_sac_project`原先不存在，本次只在该新目录补齐缺项。

也只读查看了用户提供的Windows操作指南，完整提取685个非空段落；源文件路径和SHA256保存在[guide_source.json](/home/sustech/panda_sac_project/docs/guide_source.json)。该文件仅用于理解未来任务，不把其中的安装/训练命令视为当前授权。本阶段优先执行用户刚刚列出的基础部署要求，不照搬Windows环境、历史训练结果、奖励或控制参数。

指南涉及的45维观测、3维末端位移动作、阻尼IK、动态目标/障碍及v13训练均留到后续。本次不生成假的`paper_panda.xml`、`panda_paper_like.py`或`panda_v13.yaml`，不把官方MJCF改名当作课件场景。既有`panda_rl_compare`保留不动。

## 2 实际环境版本与兼容性

| 项目 | 实际结果 |
|---|---|
| 系统 | Ubuntu22.04.5 LTS；x86_64；此前已核查glibc2.35 |
| 驱动 / GPU | 580.173.02 / NVIDIA GeForce RTX5090；本次未修改 |
| uv | 0.11.7，使用既有可执行文件；未升级 |
| Python | CPython3.11.15，独立安装到`/home/sustech/panda_sac_project/.python/` |
| 虚拟环境 | `/home/sustech/panda_sac_project/.venv/`；base_prefix位于本项目私有`.python`目录 |
| CUDA编译运行时 | torch.version.cuda=12.8；不是把系统nvcc升级成12.8 |
| CUDA架构 | CC12.0；torch架构列表包含sm_120 |
| torch | 2.11.0+cu128 |
| mujoco | 3.17.0 |
| numpy | 2.4.6 |
| gymnasium | 1.2.0 |
| PyYAML | 6.0.3 |
| imageio | 2.37.3 |
| imageio-ffmpeg | 0.6.0 |
| pytest | 9.1.1 |

`uv sync`实际退出0，耗时491.9秒，主要用于下载PyTorch和CUDA轮子；生成真实`uv.lock`。`uv lock --check --offline`通过，`uv pip check`检查49个已安装发行包，报告全部兼容。锁文件解析涉及的平台分支包数与当前Linux安装数不同，不混为一个计数。

### 进程隔离与真实CUDA测试

`./scripts/python.sh`在启动子进程时清除继承的LD_LIBRARY_PATH、LD_PRELOAD、PYTHONHOME、PYTHONPATH和Conda激活变量，再只加入本项目src路径。`./scripts/uv.sh`也隔离这些变量，并把Python安装位置和uv缓存限定在本项目内。系统环境、`.bashrc`和父进程环境均保持；没有全局导出或永久清理动作。

实际在RTX5090上创建128×128随机张量、执行矩阵乘、同步GPU、检查有限值，并与CPU结果比较，全部通过。检查`/proc/self/maps`及sys.path，未发现其他Conda环境路径；torch、cuBLAS、CUDA runtime和MuJoCo动态库均来自本项目`.venv`，驱动libcuda来自系统580.173.02。完整库路径见[runtime.json](/home/sustech/panda_sac_project/runs/phase1_20261114/runtime.json)。

## 3 官方模型来源与资产完整性

- 官方来源：`https://github.com/google-deepmind/mujoco_menagerie.git`。
- 固定commit：`370c43965323c0944b433b202aac5058b5f907a9`。
- 现有本地源：`/home/sustech/mujoco_menagerie`；核对origin、干净工作区及官方远端main，commit一致。
- 获取方式：复用已经下载的干净官方仓库，通过`git archive <commit> franka_emika_panda`导出到本项目assets；避免重复下载已有内容，不修改原仓库。
- 新路径：`/home/sustech/panda_sac_project/assets/franka_emika_panda/`。
- 共80个原始文件、36,560,830字节；含9份MJCF、所有mesh、夹爪、模型图片、README和许可证。80个文件均与指定commit及原始仓库逐字节一致。
- XML静态引用检查271处均存在；新环境中的9份官方XML都实际由MuJoCo加载成功。
- 来源与逐文件哈希：[PANDA_PROVENANCE.json](/home/sustech/panda_sac_project/assets/PANDA_PROVENANCE.json)；全部运动后哈希仍匹配。

没有修改官方关节、惯性、质量、执行器、求解器或原始MJCF。测试配置只设置外部控制信号、视频尺寸与检查阈值。

## 4 官方结构的实际读回

使用官方`scene.xml`加载`panda.xml`，实际为 **nq=9、nv=9、nu=8、njnt=9、neq=1、nmesh=67**，物理步长0.002秒。数值来自模型读回，没有按课件强行赋值。

七个转动关节为机械臂；两个滑动关节为手指。两个手指通过等式约束联动，由一个tendon伺服控制开合，因此夹爪独立开合控制通道为1。`nv=9`包含两个手指速度坐标，不能直接解释为九个独立控制输入。七个臂关节伺服加一个夹爪伺服，共8个执行器。未来RL的3维动作是更高层接口，与`nu`不同。

| 关节名称 | 类型 | 官方限位 | 本次实测运动范围 | 最大绝对速度 | 范围/速度单位 |
|---|---|---|---|---|---|
| joint1 | 转动 | -2.89730 ～ 2.89730 | 0.494472 | 0.535727 | rad / rad/s |
| joint2 | 转动 | -1.76280 ～ 1.76280 | 0.240758 | 0.184028 | rad / rad/s |
| joint3 | 转动 | -2.89730 ～ 2.89730 | 0.159163 | 0.150012 | rad / rad/s |
| joint4 | 转动 | -3.07180 ～ -0.06980 | 0.006405 | 0.052614 | rad / rad/s |
| joint5 | 转动 | -2.89730 ～ 2.89730 | 0.000427 | 0.003150 | rad / rad/s |
| joint6 | 转动 | -0.01750 ～ 3.75250 | 0.001222 | 0.009656 | rad / rad/s |
| joint7 | 转动 | -2.89730 ～ 2.89730 | 0.000014 | 0.000292 | rad / rad/s |
| finger_joint1 | 滑动 | 0.00000 ～ 0.04000 | 0.039762 | 0.031335 | m / m/s |
| finger_joint2 | 滑动 | 0.00000 ～ 0.04000 | 0.039763 | 0.031292 | m / m/s |

下表记录官方general执行器的实际位置伺服参数。gain类型为FIXED，bias类型为AFFINE，未改成另一种执行器。臂关节gain与位置bias相反，ctrl直接以弧度指定目标；夹爪使用tendon与0～255控制量，不能直接把255解释成米或弧度。

| 执行器 | 传动类型 | gainprm[0] | biasprm[1] | biasprm[2] | ctrl范围 |
|---|---|---|---|---|---|
| actuator1 | mjTRN_JOINT | 4500 | -4500 | -450 | [-2.8973, 2.8973] |
| actuator2 | mjTRN_JOINT | 4500 | -4500 | -450 | [-1.7628, 1.7628] |
| actuator3 | mjTRN_JOINT | 3500 | -3500 | -350 | [-2.8973, 2.8973] |
| actuator4 | mjTRN_JOINT | 3500 | -3500 | -350 | [-3.0718, -0.0698] |
| actuator5 | mjTRN_JOINT | 2000 | -2000 | -200 | [-2.8973, 2.8973] |
| actuator6 | mjTRN_JOINT | 2000 | -2000 | -200 | [-0.0175, 3.7525] |
| actuator7 | mjTRN_JOINT | 2000 | -2000 | -200 | [-2.8973, 2.8973] |
| actuator8 | mjTRN_TENDON | 0.015686275 | -100 | -10 | [0.0, 255.0] |

输出命令：`./scripts/python.sh scripts/inspect_model.py`；完整读回见[model_structure_console.txt](/home/sustech/panda_sac_project/runs/phase1_20261114/model_structure_console.txt)。

## 5 运动与物理验证

从官方home keyframe初始化；初始化后的运动循环只写`data.ctrl`并调用`mj_step()`。每10个原始物理步更新一次目标，即20ms控制周期。前三个臂关节分别施加0.25/0.12/0.08rad的小幅平滑周期目标，其余臂关节保持原home目标，夹爪周期闭合/打开。

积分后额外调用`mj_forward()`刷新当前状态的派生运动学/接触数据，以便渲染和审计；没有在运动循环赋值qpos/qvel，没有用forward代替积分。重置home只发生在初始化。全部控制目标保持在原始ctrl范围内，gain/bias、质量/惯性保持不变。

GLFW与EGL各运行4000个真实物理步、约8秒；两份time/qpos/qvel/ctrl/hand-body轨迹逐值一致，最大绝对差均为0。各自保存完整[trajectory.npz](/home/sustech/panda_sac_project/runs/phase1_20261114/egl_motion/trajectory.npz)。

| 检查 | 实际结果 | 判定 |
|---|---|---|
| 积分时间 | 4000×0.002=8秒；读回7.999999999999341秒 | PASS |
| 状态 | qpos/qvel全有限，无NaN/Inf | PASS |
| MuJoCo警告 | 全部7类warning计数为0 | PASS |
| 最大臂关节速度 | 0.535727rad/s | PASS |
| 两手指最大速度 | 约0.0313m/s | PASS |
| 最大单物理步位置变化 | 臂关节约0.001071rad | PASS |
| 第一关节运动范围 | 0.494472rad | PASS |
| 两手指各自运动范围 | 约0.03976m | PASS |
| 手部刚体最大位移 | 0.195541m；这是hand body参考点，不冒充未来自定义TCP | PASS |
| 关节限位 | 臂关节无越界；一手指边界数值超出约6.30e-7m（0.63微米） | PASS，本阶段阈值内 |
| 接触/穿透采样 | 本轨迹无激活接触，min_contact_distance为null，不伪写为正安全距离 | 本轨迹未见启用碰撞对的穿透 |
| 连续性 | qpos二阶差分RMS约7.81e-6；状态/速度有界，渲染目视未见明显抽跳 | PASS，本轨迹范围 |
| 原始资产 | 全部SHA256保持 | PASS |

阈值已写在[运动检查配置](/home/sustech/panda_sac_project/configs/motion_check.yaml)：最大速度数值5、限位数值容差0.005、接触穿透0.003m、每物理步位置变化数值0.02、臂运动范围至少0.15rad、手指运动范围至少0.015m。转动与滑动坐标单位不同，原始通用检查使用这些数值上界；解释指标时以上表的逐关节单位为准。它们是小幅基础运动的工程检查，不是实机安全或全工作空间认证。

接触检查只覆盖原模型启用的碰撞几何与碰撞对；本次没有加入物体或障碍，也没有测试碰撞响应、抓物稳定性或全臂所有构型。无接触轨迹通过不能作为避障/抓取任务通过。第一帧与运动中帧已人工核图，机械臂、夹爪和地面完整可见，未见明显视觉穿透。

## 6 GLFW EGL 视频与播放

| 项目 | 实测 |
|---|---|
| GLFW | DISPLAY=:1，OpenGL4.6.0 NVIDIA580.173.02，renderer=RTX5090 |
| EGL | 子进程清除DISPLAY/Wayland，EGL vendor=NVIDIA，OpenGL renderer=RTX5090 |
| 输出图像 | 640×480 RGB，非空、非单值；首帧和运动中帧有变化 |
| GLFW视频 | H.264/yuv420p、30fps、240帧、8.0秒、180327字节 |
| EGL视频 | H.264/yuv420p、30fps、240帧、8.0秒、180502字节 |
| 编码器 | 独立环境imageio-ffmpeg自带ffmpeg7.0.2，libx264单线程；未修改系统ffmpeg |
| 完整解码 | 两个视频均逐帧解码240帧，尺寸与帧率正确 |
| 实际播放 | `/usr/bin/ffplay -an -autoexit ...`播放EGL视频；exit0，无stderr |
| 交互窗口 | 3秒受限viewer实际积分1501步/3.002秒，修正关闭顺序后exit0 |

本次新独立环境中GLFW与EGL均能取得完整NVIDIA GL字符串；此前审计里EGL字符串为空的现象没有在这套干净环境重现。证据：[render_backend_identity.json](/home/sustech/panda_sac_project/runs/phase1_20261114/render_backend_identity.json)。

可直接播放：[EGL机械臂运动视频](/home/sustech/panda_sac_project/runs/phase1_20261114/egl_motion/panda_motion.mp4)。也保留[GLFW视频](/home/sustech/panda_sac_project/runs/phase1_20261114/glfw_motion/panda_motion.mp4)、两后端首帧和中间帧及完整视频检查JSON。

## 7 遇到的问题和处理

1. **Python补丁版本不可下载。** 精确请求3.11.16失败，改用uv目录可取得的独立3.11.15。失败输出和成功安装均保留在[python_install.json](/home/sustech/panda_sac_project/runs/phase1_20261114/python_install.json)。没有因此升级全局工具或借用已有Conda解释器。
2. **父shell动态库污染。** 原LD_LIBRARY_PATH包含base/lib与gvhmr CUDA库；不改`.bashrc`，仅通过新项目启动脚本隔离。Python真实maps/sys.path检查通过。外层继承环境的bash仍可能先打印libtinfo版本提示；该提示与隔离后Python已加载库检查分开记录，不假称全局问题已修复。
3. **可选passive viewer第一次退出崩溃。** 运动完成后stdout打印3.002秒，但进程返回-11；原始结果保留[desktop_viewer.json](/home/sustech/panda_sac_project/runs/phase1_20261114/desktop_viewer.json)。检查本机MuJoCo源码可见close仅发退出请求，渲染在daemon线程内清理；项目演示脚本改为close后等待本次新建线程退出，未改MuJoCo包。复测正常exit0，见[desktop_viewer_join_fix.json](/home/sustech/panda_sac_project/runs/phase1_20261114/desktop_viewer_join_fix.json)。该结果支持退出顺序修正有效，未把无堆栈的第一次崩溃唯一归因到某个驱动缺陷。复测仍有Xlib NV-GLX扩展提示；独立GL上下文实际为NVIDIA、窗口和两种视频路径通过，未为提示调整系统图形设置。
4. **并发共享记录变化。** 6059个既有文件基线中6058个哈希相同，唯一变化为Ballbot统一时间线，00:41:51追加的是另一条Ballbot+Piper可行性记录。本轮未写此文件，也没有把它恢复到旧内容；保留并发工作。检查过的旧环境包METADATA/Conda history、其他源文件和配置没有变化；系统Python/CUDA软链、原Panda模型和DOC也保持。不能笼统声称“整台机器所有文件完全没变化”。

## 8 已执行的主要命令

以下均在本项目目录执行；首次安装命令已经完成，不需要重复安装已有内容。

```bash
./scripts/uv.sh python install 3.11.16 --no-bin  # 已记录不可下载
./scripts/uv.sh python install 3.11.15 --no-bin
./scripts/uv.sh venv --python 3.11.15 --managed-python /home/sustech/panda_sac_project/.venv
./scripts/uv.sh sync --python 3.11.15 --managed-python
./scripts/uv.sh lock --check --offline
./scripts/uv.sh pip check --python .venv/bin/python
./scripts/python.sh scripts/check_runtime.py runs/phase1_20261114/runtime.json
./scripts/python.sh scripts/inspect_model.py
./scripts/python.sh -m pytest -q -p no:cacheprovider tests
./scripts/python.sh scripts/validate_motion.py --backend glfw --output runs/phase1_20261114/glfw_motion
./scripts/python.sh scripts/validate_motion.py --backend egl --output runs/phase1_20261114/egl_motion
./scripts/python.sh scripts/check_video.py runs/phase1_20261114/glfw_motion/panda_motion.mp4
./scripts/python.sh scripts/check_video.py runs/phase1_20261114/egl_motion/panda_motion.mp4 --play
./scripts/python.sh scripts/view_model.py --seconds 3
```

自动检查：**13 passed in0.72s**。重复运动测试应选择新输出目录，避免覆盖本次证据。无sudo、系统软件安装、驱动/Toolkit调整、Conda更新、全局环境变量修改或正式训练。

## 9 工程结构与证据

```text
panda_sac_project/
  assets/franka_emika_panda/   官方80个文件，保持原样
  assets/PANDA_PROVENANCE.json
  src/panda_sim/              模型加载、执行器控制和物理审计
  configs/motion_check.yaml   基础检查输入，不是panda_v13
  scripts/                   隔离启动、结构/CUDA检查、运动、视频、桌面演示
  tests/test_foundation.py
  docs/guide_source.json
  docs/guide_extracted.txt
  runs/phase1_20261114/       安装日志、测试、轨迹、视频、失败及修复证据
  .python/                   项目私有CPython3.11.15
  .venv/                     独立依赖环境
  .cache/                    私有缓存
  .python-version
  pyproject.toml
  uv.lock
  README.md
  PHASE1_REPORT.md
```

- 环境与CUDA：[runtime.json](/home/sustech/panda_sac_project/runs/phase1_20261114/runtime.json)、[uv_sync.log](/home/sustech/panda_sac_project/runs/phase1_20261114/uv_sync.log)、[dependency_check.log](/home/sustech/panda_sac_project/runs/phase1_20261114/dependency_check.log)。
- 模型引用：[asset_reference_check.json](/home/sustech/panda_sac_project/runs/phase1_20261114/asset_reference_check.json)；官方来源：[official_source.json](/home/sustech/panda_sac_project/runs/phase1_20261114/official_source.json)。
- 自动检查：[pytest.log](/home/sustech/panda_sac_project/runs/phase1_20261114/pytest.log)。
- 物理与渲染：[GLFW结果](/home/sustech/panda_sac_project/runs/phase1_20261114/glfw_motion/result.json)、[EGL结果](/home/sustech/panda_sac_project/runs/phase1_20261114/egl_motion/result.json)、[逐关节指标及后端轨迹对比](/home/sustech/panda_sac_project/runs/phase1_20261114/trajectory_derived.json)。
- 视频：[视频执行命令](/home/sustech/panda_sac_project/runs/phase1_20261114/video_commands.json)、[EGL逐帧解码与播放](/home/sustech/panda_sac_project/runs/phase1_20261114/egl_motion/video_check.json)。
- 原有环境保护：[protected_before.json](/home/sustech/panda_sac_project/runs/phase1_20261114/protected_before.json)、[protected_final.json](/home/sustech/panda_sac_project/runs/phase1_20261114/protected_final.json)。

## 10 验收结论与后续边界

本阶段已建立可运行、可渲染、可由Python通过原始执行器连续驱动的官方Panda MuJoCo工程。独立环境、真实CUDA计算、官方模型、运动状态、GLFW/EGL、视频生成/播放均通过；已有环境/源文件的保护检查按第7节记录其覆盖范围和并发例外。不会把小幅运动检查当作完整机器人安全资格或避障训练成功。

下一阶段若按用户进一步授权，可先定义并测试真实TCP/坐标系及IK，再明确45维观测、3维动作和动态场景；原始资产应保留，自定义课件场景独立建立。奖励、SAC/PPO实现、预算和评测口径应在任务契约明确后进入。本轮没有实施这些内容，也不因参考指南中的v13历史成绩认定本机已复现训练结果。
