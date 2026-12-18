# 39359：CTest收敛率观测完成，REST1仍失败

c622ec4批准下在c10/CPUcompute/4CPU执行一次联合诊断，FAILED/1:0、787秒（13分7秒），3148分配CPU秒；实际CPU/RSS未知。SUN导出、两patch、configure与IDAS目标各一次（含必需C依赖），静态导出/唯一加载通过；0 C++/SuiteSparse重建。0a2952c已关闭作业额度，未用步骤不可复用。

RPT100 batch1首CC到达命名事件，REST1失败；一批/两步，后两步未尝试，0整场RPT/M/接受批次/重试/训练。原式OCP、36选项/0.33、CTest阈值0.9、容差/网格/状态/prior与物理门保持。默认solver和pp环境未替换。

唯一同call3021837记录native/outer−4、raw902；回调m=1，回调后getter=2/flag0。当前norm=0.06104229203753809，首轮norm=0.0357851080714188，rate=1.705801528270134 > 0.9。两组185维delta/ewt全有限；用保存数组复算WRMS及rate与记录完全一致。尽管当前norm低于tol=0.33，原算法先检查收敛率，再检查ss*norm<=tol，不能据此允许继续。

正极jtot五分量占本次平方范数99.887078%，其中index159占94.715647%；正负极jtot合计99.999929%。这将后续排查指向正极电流代数块/权重，尚不证明浮点精度或物理机理根因。保存试探时刻距CC结束约251.996秒；不能把它称为精确失败Newton态。三组旧缓冲及返回上下文与39352一致。

- [最终状态、完整错误栈与作业额度](terminal_audit.json)
- [原生有界NLS/rate记录](capture/idas_nonlinear_failure.json)
- [保存数组的加权算术检查](weighted_correction_audit.json)
- [正极辅助电流的只能读取源码检查](positive_current_source_audit.json)
- [来源与构建/加载资格](build_manifest.json)
- [实际调用来源](capture/source_manifest.json)
- [子进程返回](rpt_capture.json)

完整source/build/library、stderr、summary及轨迹保留本机；Git仅选小型来源/检查与必要原生记录，重复context引用39303，不重复提交相同数组。没有删除或移动历史产物，无新增scratch依赖。新模型/残差评价及失败后求解为0；完整名义RPT、7D posterior、物理接受仍未完成。

后续源码检查发现：全局distributed film为两极创建jtot，但当前正极无SEI/析锂，正极膜项为零；在反应面积非零等条件下，正极辅助方程可化为jtot_p=j_main,p。局部消元候选须先核验实际处理后的依赖与物理状态映射，当前未开发/构建或评价，不允许切换模型或新执行。
