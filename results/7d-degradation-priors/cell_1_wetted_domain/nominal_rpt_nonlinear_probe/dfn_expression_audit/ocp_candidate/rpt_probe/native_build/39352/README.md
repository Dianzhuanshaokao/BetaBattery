# 39352：NLS迭代计数联合诊断（运行额度已用完）

c10/CPUcompute/4CPU，FAILED/1:0，659秒，2636分配CPU秒；实际CPU/RSS不可得。832fbce保存执行批准及输入。一次SUN导出、两patch、配置和IDAS目标构建（含必要C依赖）完成，静态导出与唯一加载通过；原39302 C++/其余私有库复用，未安装至pp。

唯一RPT100 batch1第1步CC到达命名电压事件，第2步REST1报IDA_CONV_FAIL，后两步未尝试。1批/2步，0整场RPT/M/接受批次/重试/训练；当前本次运行额度已用完，未用步骤不可复用。

同call3021837记录raw902/native−4、iteration2/getter0，tn=3140.658969463359 s、h=2.704933757746389e−70 s、order1。predictor_y/predictor_yp/correction各185项有限，原有字段与39310一致；末返回上下文与39303逐字节相同。原生LTE观察仍为no_main_state_reject。

- [最终状态、范围及完整错误栈](terminal_audit.json)
- [有界原生记录](capture/idas_nonlinear_failure.json)
- [固定来源与实际加载资格](build_manifest.json)
- [子调用与原返回码](rpt_capture.json)
- [已有缓冲区比较](buffer_comparison.json)
- [固定源码分支检查](iteration_source_audit.json)

原始source/build/library、日志、summary及轨迹完整留本机；Git只选择小型检查和必要来源/原生记录，不重复提交summary/context中的相同数组。没有删除或移动历史产物；本次无新增scratch输出。未重建失败Newton态、评价残差或改模型/容差/生产solver，不证明完整RPT、物理通过或7D posterior。

固定源码与实际选项的联合证据把最终902定位为CTest收敛率拒绝（callback m=1，回调后计数2），排除40次迭代上限。未保存当次delta/ewt及norm/rate，尚未数值复算不等式，也未确定物理原因；后续仅提出针对该分支的仅读取观测方法，未批准、未实现或执行。
