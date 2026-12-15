# BrainX Skill 对照实验

当前仓库的 BrainX Skill 可以完成钙依赖的脉冲频率适应实验。有 Skill 与无 Skill 的实现都显示，稳态输入下 AHP 通道减慢放电，消融后脉冲更多、间隔趋稳。有 Skill 实现呈现了持续时间更长、幅度更大的适应，在本次预设的定量判据下通过全部七项轨迹检查。无 Skill 实现通过五项，也支持同方向的机制解释。

## 实验设计

两个独立的 Codex CLI 会话接收网页上的同一条英文提示。

> Show why a neuron fires quickly at first but gradually slows during a steady input, then remove its adaptation current and reveal what changes.

两组的[共同要求](shared-instructions.md)固定了单等电位室模型、动态钙、钙激活钾电流、10 µA/cm² 的刺激和组内单参数消融，允许各组选取数值方法、模型参数和至少 500 ms 的刺激时长。有 Skill 组获得提交 `e0c6d814cbf3a7a92259e01731a586340d6356a8` 的 `manifest.json` 中列出的完整技能快照。无 Skill 组的工作目录没有注入技能，可读取本地包 API。两组都开启了 CLI 的 `skip_host_skill_discovery`，忽略用户配置并关闭插件，运行日志显示有 Skill 组读取了随快照提供的 BrainCell 适应示例，无 Skill 组查看了已安装库的源码和测试。两组都没有收到网页脚本或历史结果。工作区限制通过共同指令约定和执行日志检查。

生成环境为 Codex CLI 0.175.0、`gpt-6.2-sol`、medium 推理。两组共用 Windows 11、Intel Core i7-14700K、Python 3.13.17、CPU JAX 0.12.0.1、BrainCell 0.2.0、BrainState 0.6.0、BrainUnit 0.6.0、BrainTools 0.4.0、NumPy 2.5.4 和 Matplotlib 3.11.2。两组均使用确定性 CPU 运行，未采用随机初始化。同一次实验内，有 AHP 和消融的参数、初始状态及输入相同，仅改变 AHP 最大电导。评测采用本地复核。

## 科学结果

| 10 µA/cm² 的阶跃输入 | 有 BrainX Skill | 无 BrainX Skill |
|---|---:|---:|
| 刺激时长 | 500 ms | 700 ms |
| 刺激内脉冲数（完整 AHP → 消融） | 28 → 36 | 40 → 48 |
| 完整 AHP 的首个 → 末个脉冲间隔 | 14.797 → 19.251 ms | 15.051 → 17.768 ms |
| 完整 AHP 的前段 → 后段间隔中位数 | 15.295 → 19.223 ms | 16.957 → 17.763 ms |
| 完整 AHP 的中位数变化 | +25.7% | +4.8% |
| 消融后的前段 → 后段间隔中位数 | 14.178 → 14.185 ms | 14.636 → 14.636 ms |
| 共同比较窗（刺激起始后 500 ms）内完整 AHP 的中位数变化 | +25.7% | +5.9% |
| 预设轨迹检查 | 7/7 | 5/7 |

[独立校验脚本](verify.py)从原始电压重算线性插值的 0 mV 上穿时间，再取刺激期最早与最晚各四分之一的间隔中位数，每段至少三个间隔。七项检查覆盖刺激时长、安静基线、AHP 完整时后段至少增长 15%、消融后前后变化在 ±10% 内、消融使后段/前段比值至少降低 0.15、消融后脉冲增加及完整 AHP 时钙浓度上升。两个节律幅度阈值是本次比较的操作性判据。无 Skill 实现前几个间隔已明显拉长，因此首末单个间隔同样支持适应，四分位中位数显示其余刺激期间变化较小。

## 生成和运行

| 指标 | 有 BrainX Skill | 无 BrainX Skill |
|---|---:|---:|
| 生成端到端 | 398.22 s | 325.00 s |
| 完成的 shell 命令（非零退出） | 22（1） | 21（2） |
| 脚本耗时（3 次中位数） | 7.36 s | 6.43 s |
| 进程峰值工作集（3 次中位数） | 457.0 MiB | 427.8 MiB |
| 脚本成功退出 | 3/3 | 3/3 |
| 组内三次轨迹文件字节一致 | 是 | 是 |

生成耗时从 CLI 启动到任务退出，包括查询、编写、调参和本地检查。两组生成并行启动。脚本耗时是各自在 CPU 上串行启动三个独立 Python 进程的中位数，包含导入、JAX 编译、模拟、绘图和写盘。内存为每次运行的 Python 进程峰值工作集的中位数。两组各有一次生成，求解器、参数与模拟时长不同，所以表中数值只描述这两个产物。 [原始计量与校验数据](benchmark.json)

有 Skill 组使用 `braintools.input.Constant` 构造输入，把两种 AHP 电导批量放进一个 `for_loop`，用指数欧拉法、0.01 ms 步长，并检查输出形状、有限性、基线和初始状态。无 Skill 组也正确使用了 `SingleCompartment`、`mix_ions`、BrainUnit 及状态循环，采用双精度 RK4、0.025 ms 步长并分别模拟两种条件。它还直接绘制 AHP 电流，有助于观察钙浓度如何转化为外向电流。两组的生成过程均记录了减半步长后脉冲数保持一致。

## 复现

- 有 Skill 的[代码](with-skill/experiment.py)、[图](with-skill/experiment.png)、[轨迹](with-skill/traces.npz)和[实验说明](with-skill/README.md)。
- 无 Skill 的[代码](without-skill/experiment.py)、[图](without-skill/experiment.png)、[轨迹](without-skill/traces.npz)和[实验说明](without-skill/README.md)。
- 用相同依赖并安装 `psutil` 后，在本目录运行 `python verify.py`。脚本在临时目录串行复跑两组，输出 JSON。
- 网页原脚本另行复跑，精确复现了有 AHP 时 27 次放电和 11.96 → 20.52 ms 的首末间隔，以及消融后 46 次放电。上述 A/B 数据来自新生成脚本。 [网页案例](https://brainx.chaobrain.com/skills/cases/01-spike-frequency-adaptation.html)
