# 统一候选设置的RPT100条件尾段

当前39640条件RPT100的20批/74步与39681跨作业M101六步均已接受并关闭预算；只建立固定候选技术链，尚无M102+或7D posterior。

本入口计划从已登记的RPT100参数锚点开始，执行现有20批/74步计划，不读取39393检查点续跑。每个被积分批次统一使用正极辅助电流消元候选、原安装版IDAKLU及金属锂体积账；原11D/7D/prior/隐态假设/OCP/36选项/网格/物理门保持；当前已批准开发只更改5个jtot分量atol为1e−10，其余原坐标atol仍1e−12。此前未模拟的RPT准备前缀继续明确标注，不能称为完整144步实测协议重放。

权威合同是`configs/joule_mj1_7d_native_error_test.json`的`positive_current_candidate.rpt_tail`；入口复用`scripts/joule_mj1_7d_rpt_pilot.py --positive-current-tail`。目前只批准方法/代码与替身回归，执行门为false，未启动新的DFN或积分。完整尾段成功也不在本阶段执行M101、不切换生产solver。

独立数值批准后，每个Slurm job ID单独存储逐批记录、原生接受态、轨迹和来源；失败立即停止，不补抽/重试或覆盖历史。Git仅选择小型索引和报告，原生检查点、曲线及日志本机保留。准备与运行状态见[统一记录](../native_error_test_readiness.json)。

初始标量容差版本代码入口a4c70bf已交付；23项协议库、29项CLI与3项文档检查以及c10只读预检通过（9输入/9源码/36选项、20批/74步）。该句为初始准备快照；后续39394已执行失败并关闭预算，新阶段分量容差执行仍未批准。

39394首次统一尾段运行在batch11 REST2以IDA_ERR_FAIL停止，11批/42步已接受，未完成尾段、0M，预算关闭。见[39394紧凑报告](39394/README.md)。全部11原生接受态和原始summary/曲线本机保留，不从失败内部态继续。

## 统一分量容差开发（执行关闭）

用户`call_d190acd6cae34365a8f245dd85bdf491`批准本轮方法与代码开发。原39394的完整关闭合同已保存于同一权威JSON的`positive_current_candidate.previous_rpt_tails`，当前`rpt_tail`仍execution_approved=false/budget_consumed=false，等待独立新预算，历史余额不可复用。

每步容差通过变量身份/scale核验，仅5个负极jtot使用1e−10 A/m²，其余N−5项保留原坐标1e−12，含CV Current variable [A]；其scale不自动改换，其他atol不标为同一SI单位。原固定batch11模式仍严格180维；显式尾段支持180及带单个CV电流代数变量的181替身布局，实际CV离散维数须由未来预算核验。

复用现有20批/74步循环与`--positive-current-tail`，从原draw942/7D众数/隐态锚点开始，不读取39627态续跑；每批审计覆盖全部步骤后才可计入接受，完整成功仅记录M资格，不执行M。原式OCP/public IDAKLU36选项/rtol/正极候选/V_Li账及物理门保持。新权重可影响NLS/IC/LTE，不宣称精度等价；保留未模拟前缀、source_matched=false与非144步来源重放资格。

本轮仅代码/合同和替身检查，0实际DFN构造或评价、pickle读取、IC、积分、原生编译、训练。完整准备/验证与限制见[统一记录](../native_error_test_readiness.json)。

开发交付`7167e00`（CV映射）与`65577ca`（现有循环/CLI/同一合同）。348项检查通过：58项核心、60项RPT/CLI、227项固定单批回归、3项文档；语法/diff、9代码/9 JSON输入SHA、36项登记选项和真实20批/74步计划检查通过。未授权入口在输出创建前拒绝。181仍只有源码/替身证据，0实际DFN/solver/IC/积分/pickle读取。旧单批175810 s工程折算不作为74步累计误差上界，未来实际结果仍依原门判断。

## 39632：边界拒绝后关闭预算

[唯一结果](39632/README.md)记录21条180维与首个0.1C CV的181维实际映射，22条逐步审计通过；5批/18步被接受，batch5求解完成但储液池volume0时Li为负1ULP，引发原两条严格检查。原拒绝不改、无失败态续接；保存标量与算术实现正在审计，新求解另需预算。

## 储液池转移算术修正后待独立重验

39632保存标量证实两条独立账在浮点运算顺序上不一致。已按同一均匀供体浓度法统一为`N_before*(V_added/V_before)`，无状态截零或新容差；原余额减法、挤出分支及全部物理门保持。34项标量/边界与60项RPT/CLI检查通过，当前tail为新proposal：原39632完整关闭合同已归档到previous_rpt_tails，execution=false/auth=null/budget=false；10份源码包括直接修改的dryout.py绑定。新尝试仍从原参数锚点做20批/74步，不续接旧state，不复用余量。证据见[保存点算术审计](39632/reservoir_transfer_arithmetic_audit.json)。

## 39640：20批/74步全部接受

[唯一报告](39640/README.md)记录74条审计、370个有限导出数组和20份接受态SHA；原物理/Li/体积门通过，已得到0.1C容量和17个0.5C脉冲R候选。仅条件化tail完成，前缀未模拟/source_matched=false/非144步来源重放资格保持；R似然尚未合格，0M/训练/production切换。新跨作业M消费门须验证聚合资格，不能把末批状态直接当作完整RPT。

## M101跨作业接续开发（执行关闭）

方法开发`call_0d01e3ac9bbb4b5e92803c889e3f77f8`已获批准，独立子合同`positive_current_candidate.m101_continuation`不复用任何历史M预算。完整20/74资格核验后，将lastbatch19的state/结束boundary/handoff与聚合provenance绑定，原single-batch provenance保留；映射仅由既有M runner做一次。新入口复用同一pilot的`--post-rpt-m101`与Slurm mode `post_rpt_m101`，最多一圈M101/6步/0RPT；同正极候选/public IDAKLU36/5jtot容差及原OCP/prior/物理门，production默认保持。当前仅代码和替身回归，未读真实pickle、未构造实际模型或求解，M3CV实际映射未验收。

M101开发交付`c7b9a24`（完整尾段consumer）和`8799678`（薄入口/合同）。98项本轮检查通过：54项checkpoint、41项CLI及3项文档；真实39640 JSON资格、15项源码SHA、12项原物理依赖不变和36项recipe核验通过，关闭CLI在读状态/模型/输出前拒绝。最终审查保证full-tail gate先于候选工厂、工厂处于corrected spatial averages作用域。0真实pickle/实际DFN/solver/IC/积分，M101的6步/3CV实际映射未验收，执行预算待独立批准。

## 39681：RPT100条件尾段→M101技术接续完成

[唯一报告](39681/README.md)记录0RPT回放、1M101/6步/6审计及原物理/边界门通过；30导出数组有限，接受态已往返/SHA核验。预算关闭，M102未执行/未授权，未切换production或训练posterior。首个未来RPT200入场要求M200，下一有界阶段是M102–M200/99圈及38批144步RPT200，方法与预算尚未批准。
