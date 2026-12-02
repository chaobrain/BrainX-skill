# OU 输入能力边界评估

本增补回应首轮复核M01。**高层API没有直接注入已冻结Wiener增量的文档化入口，但存在适合的原生组合。因此不再把 `scipy.signal.lfilter` 称为必要外部边界；它只属于冻结的历史实现。当前替代实现是 `workspace/native_inputs_v2.py`。**

## BrainTools API gap

- **操作与必需能力：** 对同一套已保存的0.25 ms Wiener增量按2/4相邻步求和，驱动六observer、两人口的OU输入；保持原指数漂移加Euler扩散的离散律、初态零、完整600 s时长、三档dt及实际输入身份。此操作包含随机输入积分，不能只称为序列化。
- **检查的BrainTools API：** `braintools.input.OUProcess` / `ou_process`、`WienerProcess` / `wiener_process`、输入变换接口，以及 `braintools.quad.sde_expeuler_step` / `sde_euler_step` / `ode_expeuler_step`；同时检查BrainMass OU与Simulator、BrainState exp_euler_step和随机流接口。
- **直接接口的具体缺口：** 这些现成随机过程/随机步进接口没有文档化的“消费这一份dW数组”参数。指定相同seed只复用离散随机流，不能保证粗步增量等于同一物理路径上相邻细增量之和。
- **不能据此主张整体原生能力缺失：** `Simulator.run(inputs=...)` 可以逐步传递已冻结增量；自定义OU Module可用原生确定性指数步，再加保留单位的扩散增量。这个组合满足任务，故外部IIR积分器不再采用。
- **当前最小外部边界：** NumPy文件读写、原始数组形状核对、已冻结物理增量的相邻求和、哈希和误差统计。积分由BrainState完成，执行/初始化/采样由BrainMass完成，物理单位由BrainUnit保留。没有SciPy积分、raw JAX变换、私有名称替换或新随机抽样。
- **单位、State、shape及数值证据：** 见本文件后两节、预注册 `protocol.json`、完整实际输入 `workspace/inputs/`、完整原生eta和时间轴 `workspace/native-validation-v2/`，以及 `capture-vault/` 中成功与失败的所有attempt。

## 已检查接口及采用决定

1. **BrainTools随机输入。** [OUProcess](https://brainx.chaobrain.com/braintools/apis/generated/braintools.input.OUProcess.html) 的公开参数是均值、尺度、相关时间、时长、过程数、时窗和seed；没有给定dW入口。当前官方说明使用精确OU扩散尺度，直接替换会改变已冻结的Euler扩散。它适合正常独立OU输入，不适合原样重放本研究的指定增量和旧离散律。

2. **BrainTools Wiener输入。** [WienerProcess](https://brainx.chaobrain.com/braintools/apis/generated/braintools.input.WienerProcess.html) 生成增量，公开参数中没有接收既有细增量的入口；当前文档还提示dt数值单位影响尺度。本次不重新抽样。原细增量已由文档化的BrainTools Normal初始化器按显式RNG生成并归档，重用这些已给定数组即可。

3. **BrainTools积分。** [sde_expeuler_step](https://brainx.chaobrain.com/braintools/apis/generated/braintools.quad.sde_expeuler_step.html) 产生内部Gaussian扩散，附加参数供漂移/扩散函数使用；[sde_euler_step](https://brainx.chaobrain.com/braintools/apis/generated/braintools.quad.sde_euler_step.html) 还采用不同漂移离散。现成SDE调用不提供所需的公开增量注入契约。官方[SDE教程的Strong convergence部分](https://brainx.chaobrain.com/braintools/quad/sde_integration.html) 为指定增量采用私有噪声名称替换，并明确限于其示例实验；本项目不采用该做法。这仅支持直接接口缺口，不能证明原生组合不可能。

4. **原生确定性积分组合。** [BrainState exp_euler_step](https://brainx.chaobrain.com/brainstate/apis/generated/brainstate.nn.exp_euler_step.html) 可只执行漂移，随后显式加 `sqrt(2/tau)*s*dW`，恰好保留旧OU离散律。[BrainTools ode_expeuler_step](https://brainx.chaobrain.com/braintools/apis/generated/braintools.quad.ode_expeuler_step.html) 也是相关构件；当前实现采用已经在固定镜像公开行为见证中核实的BrainState入口，不猜测当前网页上的所有BrainTools符号在历史镜像中都存在。

5. **BrainMass OU与运行器。** 原组件 `frozen/rivalry_w/docs/official-noise.txt` 归档的公开OU更新无dW参数，调用原生SDE步；原组件 `case08/ou-witness/` 已验证其离散律。[Simulator](https://brainx.chaobrain.com/brainmass/reference/generated/brainmass.Simulator.html) 的时间主轴输入能够把每步dW传给自定义Module，所以继续让它管理State初始化、变换循环、记录和时间轴。

6. **随机流和通用变换。** BrainState seed/key恢复能重放同一离散抽样，不把不同dt的抽样自动耦合成物理Wiener路径。Input.apply/通用变换只提供调用用户函数的位置；把同一lfilter塞入回调不会消除自定义积分。采用已冻结数组加原生积分组合即可，无需借助这些接口包装外部算法。

网页依据、API契约摘要、抓取时间及响应SHA存于 `sources/official-api-evidence.json`。这些是当前官方文档与原归档文本的能力评估，不是通过安装环境源码或元数据反查的建模知识。当前文档与历史环境分别标记；在固定镜像中实际执行的是下面的公开原生组合。

## 当前可替换的原生生成器

`CoupledOU` 使用 `HiddenState x`，每次dt运行初始化为零，`in_size=(2,)`、`batch_size=6`。它的 `update(dW)` 先调用 `brainstate.nn.exp_euler_step` 积分 `-x/tau`，再加带单位的扩散项。`brainmass.Simulator` 按时间切片供给实际dW并记录完整eta；没有Python时间步循环。

输入数组为 `(time, observer, population)`。磁盘数值dW的单位固定为 `sqrt(second)`，进入JAX数组后立即附该单位；tau为100 ms，扩散系数单位为 `1/sqrt(time)`，eta为无量纲。输入预处理只是冻结增量的相邻求和；初始State、完整输入、完整eta和时间轴全部保存。新实现没有改变旧Rivalry方程、阈值、时间窗或seed，也没有重新运行Rivalry。

## 全输入等价与资格

预注册最大eta绝对误差容差为 **1e-12**，在运行前同时冻结在 `protocol.json` 和工作区捕获快照中。对六observer、两人口、三档dt的全部600 s数据逐值比较：

- dt=1 ms：600,000步，最大差 **7.77e-16**。
- dt=0.5 ms：1,200,000步，最大差 **2.22e-16**。
- dt=0.25 ms：2,400,000步，最大差 **2.47e-15**。

三档全部有限、float64，误差均低于预定容差；不是只抽查前缀。保留同一物理dW，以s/ms配置dt的0.1 s单位见证最大eta差≤6.94e-18，时间轴差为0。完整检查、逐observer最大差及输入/输出SHA在 `workspace/native-validation-v2/checks.json` 与 `unit-checks.json`。

这些结果证明当前原生输入生成器在预定容差内复现已经复核的旧输入。原神经诊断的证据继续是首轮归档的实际轨迹；不把数值输入等价误写为新旧Rivalry逐位结果完全相同，也不声称重新完成了一套神经模拟。旧结果的有限种子/时间窗、73%不利观察及07形态不确定性均保留。

## 保留的工程失败与记录更正

原生边界首次attempt因外部memmap在BrainUnit中保留NumPy后端，遇到Simulator动态索引而失败；完整traceback和exit1已保存在本轮capture。原代码与该attempt保持不变；`native_inputs_v2.py` 仅在输入边界先转JAX数组，另用新输出目录和新attempt，不变更科学设置。

首轮旧vault失败已能确认发生于科学命令之前。首轮报告对PID1临时名冲突的细因表述过强：原始异常曾在工具输出中报告，但没有独立保留的原始traceback文件供复核；**PID1冲突应标作依据旧实现及当时上报推断的具体原因，不能等同于独立证实的细因**。这一增补修正解释强度，不修改旧receipt、旧报告或旧归档。
