# OU 输入边界原生替代

- 状态：实现与全输入等价验证完成；待第二轮独立复核。
- 首轮结果：独立复核 `REFUSE` / 科学 `SUPPORTED`；唯一major为M01（新外部OU积分缺能力边界评估）。首轮报告保存在 `sources/iteration-1-review.md`，未改写。
- 本轮修复：评估公开接口后采用真正可替换的原生输入生成器，完整说明见 [CAPABILITY_GAP.md](CAPABILITY_GAP.md)。旧 `scipy.signal.lfilter` 保留为历史实现，不再主张其必要性。

## 改动与验证

当前实现 `workspace/native_inputs_v2.py` 使用BrainMass Simulator驱动自定义CoupledOU Module；HiddenState每档归零；BrainState exp_euler_step负责指数漂移，显式带单位dW负责耦合扩散。它接受首轮已经冻结的同一细Wiener增量，粗档由相邻细增量求和，不产生新随机路径。

运行前冻结 `protocol.json`、源码SHA、三档完整实际dW及 **1e-12** 最大eta误差容差。在固定BrainX镜像CPU float64中，对全部六observer、两人口、600 s、1/0.5/0.25 ms分别生成600,000/1,200,000/2,400,000步原生eta，与历史eta逐值比较。最大差为 **7.77e-16 / 2.22e-16 / 2.47e-15**，三档均通过。完整输入、完整原生输出和时间轴均保留。

同一物理dW在秒/毫秒dt配置下的0.1 s单位见证三档通过，eta最大差≤6.94e-18、时间轴差为0。没有读取安装环境源码、签名或元数据。公开官方接口核查依据在 `sources/official-api-evidence.json`。

本轮只执行OU输入边界；**没有重新运行Rivalry**，没有调参或修改统计规则。旧神经轨迹依然是原诊断的实际证据；新生成器在预定输入容差内等价，不声称新神经轨迹逐位相同或扩大既有科学结论。

## 保留与限定

本轮保留一次输入后端工程失败：首次代码在Simulator tracing时遇到NumPy-backed memmap动态索引错误，exit1及完整traceback均归档。首版代码、输出目录和receipt未覆盖；第二版只在外部输入处转换为JAX数组，成功attempt另存。

本增补把首轮PID1临时文件碰撞的具体细因改为推断：已有证据确认快照阶段、科学命令执行之前失败，但没有独立保留的原始traceback可核实该细因。旧组件、327文件清单、原完整归档和公开包均冻结不变。

第二轮审查应联合原 `convergence/` 的科学证据与本增补；M01是否关闭由独立复核判定。
