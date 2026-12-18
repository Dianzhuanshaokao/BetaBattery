# 统一候选设置的RPT100条件尾段

当前39640条件RPT100的20批/74步、39681 M101及39864 M102–M200共99圈均已接受；39864的RPT200在batch18体积门拒绝，运行额度已用完，7D posterior尚未形成。当前活动阶段见文末“守恒孔隙率候选”；此前各开发章节保留为历史准备快照，其“尚未运行/未批准”等措辞仅适用于当时阶段。

本入口计划从已登记的RPT100参数锚点开始，执行现有20批/74步计划，不读取39393检查点续跑。每个被积分批次统一使用正极辅助电流消元候选、原安装版IDAKLU及金属锂体积账；原11D/7D/prior/隐态假设/OCP/36选项/网格/物理检查保持；当前已批准开发只更改5个jtot分量atol为1e−10，其余原坐标atol仍1e−12。此前未模拟的RPT准备前缀继续明确标注，不能称为完整144步实测协议重放。

权威规则是`configs/joule_mj1_7d_native_error_test.json`的`positive_current_candidate.rpt_tail`；入口复用`scripts/joule_mj1_7d_rpt_pilot.py --positive-current-tail`。目前只批准方法/代码与替身回归，执行门为false，未启动新的DFN或积分。完整尾段成功也不在本阶段执行M101、不切换生产solver。

独立数值批准后，每个Slurm job ID单独存储逐批记录、原生接受态、轨迹和来源；失败立即停止，不补抽/重试或覆盖历史。Git仅选择小型索引和报告，原生检查点、曲线及日志本机保留。准备与运行状态见[统一记录](../native_error_test_readiness.json)。

初始标量容差版本代码入口a4c70bf已交付；23项协议库、29项CLI与3项文档检查以及c10不做求解的预检通过（9输入/9源码/36选项、20批/74步）。该句为初始准备快照；后续39394已执行失败并用完运行额度，新阶段分量容差执行仍未批准。

39394首次统一尾段运行在batch11 REST2以IDA_ERR_FAIL停止，11批/42步已接受，未完成尾段、0M，运行额度已用完。见[39394紧凑报告](39394/README.md)。全部11原生接受态和原始summary/曲线本机保留，不从失败内部态继续。

## 统一分量容差开发（执行关闭）

用户`call_d190acd6cae34365a8f245dd85bdf491`批准本轮方法与代码开发。原39394的完整关闭规则已保存于同一权威JSON的`positive_current_candidate.previous_rpt_tails`，当前`rpt_tail`仍execution_approved=false/budget_consumed=false，等待独立新的运行额度，历史余额不可复用。

每步容差通过变量身份/scale核验，仅5个负极jtot使用1e−10 A/m²，其余N−5项保留原坐标1e−12，含CV Current variable [A]；其scale不自动改换，其他atol不标为同一SI单位。原固定batch11模式仍严格180维；显式尾段支持180及带单个CV电流代数变量的181替身布局，实际CV离散维数须由未来运行额度核验。

复用现有20批/74步循环与`--positive-current-tail`，从原draw942/7D众数/隐态锚点开始，不读取39627态续跑；每批检查覆盖全部步骤后才可计入接受，完整成功仅记录M资格，不执行M。原式OCP/public IDAKLU36选项/rtol/正极候选/V_Li账及物理检查保持。新权重可影响NLS/IC/LTE，不宣称精度等价；保留未模拟前缀、source_matched=false与非144步来源重放资格。

本轮仅代码/规则和替身检查，0实际DFN构造或评价、pickle读取、IC、积分、原生编译、训练。完整准备/验证与限制见[统一记录](../native_error_test_readiness.json)。

开发交付`7167e00`（CV映射）与`65577ca`（现有循环/CLI/同一规则）。348项检查通过：58项核心、60项RPT/CLI、227项固定单批回归、3项文档；语法/diff、9代码/9 JSON输入SHA、36项登记选项和真实20批/74步计划检查通过。未获批准入口在输出创建前拒绝。181仍只有源码/替身证据，0实际DFN/solver/IC/积分/pickle读取。旧单批175810 s工程折算不作为74步累计误差上界，未来实际结果仍依原检查判断。

## 39632：边界拒绝后用完运行额度

[唯一结果](39632/README.md)记录21条180维与首个0.1C CV的181维实际映射，22条逐步检查通过；5批/18步被接受，batch5求解完成但储液池volume0时Li为负1ULP，引发原两条严格检查。原拒绝不改、无失败态续接；保存标量与算术实现正在检查，新求解另需运行额度。

## 储液池转移算术修正后待独立重验

39632保存标量证实两条独立账在浮点运算顺序上不一致。已按同一均匀供体浓度法统一为`N_before*(V_added/V_before)`，无状态截零或新容差；原余额减法、挤出分支及全部物理检查保持。34项标量/边界与60项RPT/CLI检查通过，当前tail为新proposal：原39632完整关闭规则已归档到previous_rpt_tails，`execution=false/auth=null/budget=false`；10份源码包括直接修改的dryout.py绑定。新尝试仍从原参数锚点做20批/74步，不续接旧state，不复用余量。证据见[保存点算术检查](39632/reservoir_transfer_arithmetic_audit.json)。

## 39640：20批/74步全部接受

[唯一报告](39640/README.md)记录74条检查、370个有限导出数组和20份接受态SHA；原物理/Li/体积门通过，已得到0.1C容量和17个0.5C脉冲R候选。仅条件化tail完成，前缀未模拟/source_matched=false/非144步来源重放资格保持；R似然尚未合格，0M/训练/production切换。新跨作业M消费门须验证聚合资格，不能把末批状态直接当作完整RPT。

## M101跨作业接续开发（执行关闭）

方法开发`call_0d01e3ac9bbb4b5e92803c889e3f77f8`已获批准，独立子规则`positive_current_candidate.m101_continuation`不复用任何历史M运行额度。完整20/74资格核验后，将lastbatch19的state/结束boundary/handoff与聚合来源记录绑定，原single-batch 来源记录保留；映射仅由既有M runner做一次。新入口复用同一pilot的`--post-rpt-m101`与Slurm mode `post_rpt_m101`，最多一圈M101/6步/0RPT；同正极候选/public IDAKLU36/5jtot容差及原OCP/prior/物理检查，production默认保持。当前仅代码和替身回归，未读真实pickle、未构造实际模型或求解，M3CV实际映射未验收。

M101开发交付`c7b9a24`（完整尾段consumer）和`8799678`（薄入口/规则）。98项本轮检查通过：54项checkpoint、41项CLI及3项文档；真实39640 JSON资格、15项源码SHA、12项原物理依赖不变和36项recipe核验通过，关闭CLI在读状态/模型/输出前拒绝。最终审查保证full-tail 检查先于候选工厂、工厂处于corrected spatial averages作用域。0真实pickle/实际DFN/solver/IC/积分，M101的6步/3CV实际映射未验收，执行运行额度待独立批准。

## 39681：RPT100条件尾段→M101技术接续完成

[唯一报告](39681/README.md)记录0RPT回放、1M101/6步/6检查及原物理/边界门通过；30导出数组有限，接受态已往返/SHA核验。运行额度已用完，M102未执行/未获批准，未切换production或训练posterior。首个未来RPT200入场要求M200，下一有界阶段是M102–M200/99圈及38批144步RPT200，方法/代码开发已批准，实际数值运行额度尚未批准。

## 到RPT200的有界阶段（39864失败，运行额度已用完）

用户call_f058d95f7b724dff844ce0d434f0eefb已批准复用现有检查点、轨迹与pilot开发：从39681接受M101推进99圈M102–M200，再从原生M200状态执行38批/144步名义RPT200。唯一规则是`positive_current_candidate.to_rpt200`；每圈/批通过原事件、物理、库存、边界及容差映射门后保存，首次失败停止。原RPT100未模拟前缀与source_matched=false资格保留。

本轮仅来源元数据与替身回归，不读取真实pickle，不构造/评价实际DFN，不执行IC/积分/编译/训练。新执行运行额度须独立批准，0M201，不改变生产solver；上文开发记录为历史快照，39640和39681均已关闭。

开发交付：`3d61ec7`为M101来源消费门，`80ab077`为有界99M＋RPT200循环；同一CLI现提供`--to-rpt200`，Slurm模式为`to_rpt200`。154项检查通过（checkpoint66、trajectory29、CLI56、文档3）；6文件语法、Slurm语法、16源码SHA、12物理依赖不变、36项recipe及真实39681 JSON门通过。真实关闭CLI在创建输出前拒绝。c10仅读取检查确认26.4.3/0.6.0环境和来源文件，未读pickle内容；本轮0真实DFN/求值/IC/积分/编译/训练。

每个接受圈/批复用原writer保存状态位置、SHA、往返检查与物理缓存，轨迹单独压缩储存，JSON保留状态/数组索引，失败前缀可追溯。CC/CV按实际变量身份映射5个jtot，不假定固定数组下标。代码开发未获批准实际99M＋38批144步，后续运行额度待批准；首次失败停止，0M201。详细核验与保留清单见[统一准备记录](../native_error_test_readiness.json)。CLI实现前未知参数基线曾实际失败，库层每组件实现前RED顺序未完整留证，不追称已满足完整先RED流程。

用户call_ff76a61acdc94929a07953b286bd5f4e于2026-10-29批准一次独立c10/4CPU/24h/no-requeue执行：最多99M/594步，再接一次RPT200/38批144步；首失败即停，0M201/训练/production切换。当前批准门只覆盖本阶段，前述“未获批准”检查是开发快照，39640/39681与其他历史运行额度保持关闭。

## 39864：M102–M200接受，RPT200未完成

[本次报告](39864/README.md)记录99M/594事件接受，RPT200接受18批/70步后在batch18体积边界拒绝：两放电事件已完成，solid/pore残差−1.7543464261663085e−11 m³超原1e−11门。117个接受态SHA及3320有限数组核验通过。单次运行额度已用完，余量不可复用，0M201/训练/production切换；后续仅读取源码与标量溯源，根因未定，不能据此称完整RPT200或7D posterior完成。此前批准段落为本次执行时快照，当前execution_approved=false。

## 同批体积分解诊断（39872已关闭）

已准备`--rpt-volume-context`/Slurm模式`rpt_volume_context`，唯一子规则为`positive_current_candidate.rpt_volume_context`。从39864的batch17接受态只运行batch18的CC/CV两步，原模型方程/IC/prior/参数/网格/public IDAKLU36/分量容差与物理检查保持，仅增加32个同图端点标量，区分膜/金属的孔隙贡献与库存隐含体积、初始层和a_k/a_typ。原求解失败保留原错误与部分记录，不以缺诊断替换；本入口不允许后续M。

209项组件/替身检查通过（volume7、forward63、checkpoint70、CLI69），8文件语法、Slurm语法、17源码SHA、12未改变依赖、真实39864 JSON来源门和未获批准CLI拒绝通过。参数层级按pp/26.4.3的n.prim/p.prim核验。开发阶段0真实pickle/实际DFN/处理离散化/IC/积分/编译，实际图映射与分项体积尚未评价；method/execution均false，待单独批准方法及独立运行额度。32输出只登记variables，不据toy检查宣称实际数值等价或因果。准备与清单见[共享准备记录](../native_error_test_readiness.json)。

用户call_b41caa6a4dab40bc8f09d198ecd61387批准本方法及一次独立c10/4CPU/24h/no-requeue执行：仅source39864 batch17→batch18两步，保留原检查和模型/solver控制。当前rpt_volume_context执行门true，之前开发检查是关闭门快照；39864与其他历史运行额度继续关闭。

## 39872：直接计量差来源已分解，物理定义待选择

[本次报告](39872/README.md)记录两事件和32字段完成，原体积门仍拒绝；单次运行额度FAILED关闭，原39864判定不改。金属a_k/a_typ加权体积与库存V_LiΔn之差占本批残差约99.72%，平面SEI初始层参考变化解释其余主要部分；三项重建误差约3.35e−22 m³，独立核对通过。新观测同图三项与孔隙变化一致，但这不判定物理定义正确性或验证修正。下一科学选择为独立物质体积守恒的孔隙率候选，或改变外部几何映射账；新方法/模型变更和实际计算均未批准，当前execution=false。


## 守恒孔隙率候选（39885两图已完成，运行额度已用完）

用户`call_9c9368b8f3194d129b94b5ded7fd7051`已选择保留独立物质体积账与原检查，开发隔离孔隙率本构。候选使用固定初始层参考`a_typ*L_SEI0`和金属库存`V_Li*(c_plated+c_dead)`；裂纹项保留先乘后平均。实现为`src/degradation/joule_mj1_porosity.py`，wetted factory显式开关默认false，原模型保留。此项改变本构和反馈，不能据组件恒等式声称物理修复。

20项组件/替身factory、75项完整CLI替身和3项文档检查通过，7源码及39872报告SHA相符，真实未批准CLI在输出创建前拒绝。当前0实际DFN构造/评价、真实状态读取、IC/积分/编译/训练；旧端点纯算术预计起点孔隙体积偏移+1.35205e−11 m³，旧接受态不视为兼容。

同一权威JSON的`positive_current_candidate.material_porosity_candidate.graph_audit`现已完成39885并用完运行额度，execution=false、批准历史/消费记录保留。此前准备的`--material-porosity-graph-audit`及独立`slurm/joule_mj1_7d_porosity_audit.sbatch`仅拟各构造一次原式/候选未参数化符号图，比较符号状态/参数名/其他子模型与孔隙表达式；CPUcompute/c10/4CPU/1h/no-requeue。0参数处理、离散、方程评价、状态读取或求解，不代表180/181离散交接验收；本次独立批准已由39885消费，新的实际模型评价/求解仍须另批。完整验证及纠正代理误报的原命令证据见[唯一准备记录](../native_error_test_readiness.json)。


[39885唯一结果](39885/README.md)：两工厂各一次、COMPLETED/0:0，14个RHS/4个代数/18个IC符号键、82类型/名称参数键和其他子模型类匹配，孔隙表达式改变；0参数处理/离散化/方程评价/状态读取/IC/积分。运行额度已用完，76项CLI关闭回归通过；去掉了关闭状态必须抹除历史批准/消费记录的限制，仍在运行前拒绝关闭或已消费运行额度。原执行源码/配置SHA按74c406d固定，不随关闭修正刷新。不证明旧接受态兼容，下一缺口为同一RPT100参数锚点的初始库存/参考层数值检查。


## 同一RPT100锚点的初态静态对照（39887完成，运行额度已用完）

组件`d56bb9a`与`--material-porosity-initial-audit`已准备；同一权威JSON的`material_porosity_candidate.initial_state_audit`为独立关闭门。复用原draw942/7D众数/机理与储液参数锚点，不消费旧接受态，也不修改任何参数、隐藏状态、边界或门限。提取共享`_parameter_candidate`避免构造无用forward；既有原入口仍复用同一参数装配。

拟执行包含1次标准DFN参数键检查和2次wetted工厂（共3），1次公共IDAKLU主工厂构造（含既有root对象、0调用）、两套Simulation.build/参数处理/离散化和初态库存评价。仅报告原式/候选的六池固体Li、总液相Li、总孔体积及对原边界的差值；两门失败只保留描述，不修状态、不生成续接态。0IC/积分/pickle/训练，不是局部孔隙率、代数一致性或物理验收。

最新4项组件替身及80项CLI用例覆盖完成（其中两项历史SHA夹具校正后单独通过），Python/Slurm语法、真实关闭入口和c10的15源码/7输入/39885报告SHA核验通过。准备阶段0新实际DFN/solver构造或参数处理/数值评价。全部运行范围、计数和限制见[唯一准备记录](../native_error_test_readiness.json)，新的运行额度另批，不复用39885余量。


[39887唯一结果](39887/README.md)：COMPLETED/0:0、4秒，三个工厂与两套初态评价按批准范围完成。两模型六池固体Li、液相Li和总孔体积差均为0；相对原边界差为液Li +8.673617379884035e−19 mol、孔体积−9.239328564242732e−12 m³，在原检查内，未修参数或边界。0代数/IC/积分/旧态读取，运行额度已用完；不证明局部孔隙率、代数一致或物理通过。下一候选条件尾段必须从同一参数锚点重跑，不能混用旧演化态。


## 守恒孔隙率候选条件尾段（39945完成，运行额度已用完）

`22cca3b`将默认关闭的material开关贯穿初态probe和所有RPT批次；新`--material-porosity-tail`/Slurm mode `material_porosity_tail`复用既有20批/74步执行器。权威位置为同一JSON的`material_porosity_candidate.rpt_tail`，以canonical SHA引用已关闭39640规则，仅继承协议/参数/solver/容差/原V_Li账和原物理检查；不复制旧规则、不借旧批准/运行额度，也不读取旧接受态。39887的完成、运行额度已用完与静态库存报告为新执行前置输入，不能从其技术证据推断积分批准。

从同一原draw942/7D众数/机理与储液参数锚点开始，各批统一material候选、正极消元、公有IDAKLU36选项/0.33、rtol1e−7、5项jtot atol1e−10及其余原坐标1e−12（含CV），保留原1e−11 m³/2e−9 mol门。第一次失败停止；0M/私有激活/编译/训练，不调参、修状态/时间或重试。全部成功仅记录M101技术资格，不执行M；仍未模拟前缀、source_matched=false，不称144步实测来源重放。

95项库替身、87项完整CLI替身回归通过；Python/Slurm语法、真实关闭initial和未批准tail入口拒绝通过。c10仅读取核验21源码SHA、9继承JSON、39887两报告SHA与真实20批74步计划通过。上述为运行前的代码准备证据；用户随后独立批准并由39945完成尾段，本次运行额度已用完。完整准备证据见[唯一记录](../native_error_test_readiness.json)。

[39945唯一结果](39945/README.md)：c9/4CPU、COMPLETED/0:0，20批/74步与全部分量容差映射通过、0M。来源、原检查、交接链和保存数组均已检查，保留插值warning未定位说明。同模型接续已由40090完成M101、40113完成M102–M200及完整名义RPT200；各独立运行额度均已关闭。

## 同一material模型的M接续（40090完成，运行额度已用完）

39945的full-tail消费门与候选身份验证已接入既有M101/99M→RPT200路径，默认仍关闭；新输出持续登记`material_volume_porosity_candidate=true`，默认False不得消费material来源。执行时M101摘要与运行额度已用完后的canonical摘要分别绑定。297项相关替身回归及真实39945 JSON-only预检通过，不代表真实M映射或积分验收。

入口复用现有脚本：

```bash
PYTHONPATH=src:. python scripts/joule_mj1_7d_rpt_pilot.py --post-rpt-m101 --material-porosity --config configs/joule_mj1_7d_native_error_test.json --output-dir <独立输出目录>
```

对应Slurm第三参数为`material_post_rpt_m101`；后续`--to-rpt200 --material-porosity`/`material_to_rpt200`须先绑定新material M101接受态。开发阶段两入口已核验在未批准时拒绝；40090随后完成M101，40113随后完成99M＋RPT200，两项独立运行额度均已关闭。

22份新源码与39945四份侧车、batch19状态摘要已登记，旧tail/39681/39864规则与科学产物不改。完整开发/验证范围见[唯一准备记录](../native_error_test_readiness.json)。

M101独立批准由`44df61c`固定，唯一40090已COMPLETED/0:0、849秒，六步/六映射通过、0RPT/0M102，运行额度已用完。[40090唯一报告](40090/README.md)保留来源、原检查和warning限制。后续M102–M200/99圈后进入完整RPT200/38批144步，已绑定40090结束态/boundary/handoff及原生LAM，不从RPT100参数锚点重置；用户call_ee21206f9a1440ca8514bd09aee40f4d已批准一次独立c9/4CPU/24h/no-requeue运行额度，40113已在c9完成99圈/594步和完整RPT200的38批/144步，COMPLETED/0:0、749秒，独立运行额度关闭；0M201/训练，不复用旧的运行额度。[40113唯一结果](40113/README.md)。


<a id="同模型rpt200至rpt500接续40165运行中"></a>
<a id="同模型rpt200至rpt500接续代码就绪数值运行额度未批准"></a>

## 同模型RPT200至RPT500接续

2026-11-01，复用`run_cell_1_nominal_trajectory`与已登记M/RPT计划；新入口消费40113完整聚合RPT200和显式batch37侧车，源执行摘要与闭合摘要分开。先核验原99M/38批144步、Fresh参考与来源/物理/容差门，再加载一个原生末态；不提前remap、不重写旧单批记录。

唯一提案为同一权威JSON的`material_porosity_candidate.to_rpt500`：从M201执行到M500，并完成RPT300/400/500，共300M/1800步骤＋114批/432 RPT步骤，0M501。沿用同一material/正极候选、原prior/参数/OCP/网格、公有IDAKLU36与既有分量atol和物理检查。该输出只描述post-RPT200片段；后续需与39945/40090/40113证据显式组合，不能单独宣称100–500整轨迹完成，也不能将500圈当作EOL。

```bash
PYTHONPATH=src:. python scripts/joule_mj1_7d_rpt_pilot.py --to-rpt500 --material-porosity --config configs/joule_mj1_7d_native_error_test.json --output-dir <独立输出目录>
```

Slurm模式为`material_to_rpt500`，拟用CPUcompute/c9/4CPU/24h/no-requeue（最多96分配核小时）。用户call_2f95448521cb4016a0a91376983aea6b随后独立批准该范围，批准提交`a292f7f`；[40165](40165/README.md)已COMPLETED/0:0，c9/4CPU/2678秒，300M＋3RPT全部接受并关闭独立运行额度；执行门已恢复false，旧额度不复用。首次失败停止，不重试/补抽/调参/修状态时间，不复用旧的运行额度，0RPT100/200重跑/私有激活/原生编译/训练/production切换。

轨迹库54项替身回归已在前轮通过；本轮checkpoint100项、CLI107项通过，AST/Slurm语法与真实40113 JSON消费门、末态字节SHA通过，关闭CLI未创建输出。源23代码与5份JSON侧车固定，原生状态未反序列化，实际DFN/solver/IC/积分调用0。RPT尝试与完成步分账、重复进度不重复记账，接受轨迹复用原NPZ/状态原子保存。代码分批提交`76da7f3`、`50327be`、`c91ce4d`。准备与保留清单见[唯一准备记录](../native_error_test_readiness.json)。


四作业条件基准链39945→40090→40113→40165现已通过405条有序记录与来源SHA核验，对应400个M、5个RPT。raw预测/源比较覆盖400/5/119点，严格未来400/4/102共506点；RPT100缺失的17点与RPT500源R排除不填补。全部414个40165接受态、NPZ与2232条容差/时间轴检查通过，详细指标和限制只在[40165唯一报告](40165/README.md)展开。

固定条件7D首版目标已另获call_16f310a18bfd4400b0d5c2072b5068b8确认；[单候选校准接口](../../../../../../../../src/calibration/joule_mj1_7d_simulator.py)以显式φ从同一100圈物理坐标重新组装。原prior、状态/solver/物理检查保持；候选工厂开发不等于新求解或posterior训练批准。下一阶段多候选提案位于[新独立运行规则](../../../../../../../../configs/joule_mj1_7d_simulation.json)，与本目录的单基准续接历史分离，执行仍关闭。
