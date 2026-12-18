# 私有原生误差观察39408：C++返回时间停滞

39408在CPUcompute/c10/4CPU运行7秒后`FAILED/1:0`，本次运行额度已用完。隔离39302CPP/39359IDAS及ppC++/private依赖映射门实际通过，固定batch11前三步完成，REST2外层报IDA_ERR_FAIL，未接受续接，0整段RPT/M/重试/新编译/安装/训练。

**本次停止分支已确认，物理根因未确认。** [源码与调用检查](cpp_stop_audit.json)结合实际native flag0、outer flag−3和对应已编译C++唯一赋值分支确认：可选滑窗guard由0/0选项禁用，实际触发`t_prev == t_val`的无时间前进保护。保护停止有效，generic IDA_ERR_FAIL文字不表示该次IDASolve原生最终状态错误；native0也不等于REST2完成或物理通过。该结论只针对私有39408，不据此直接断定公版39400内部路径。

[局部trial检查](local_trial_audit.json)复算记录的EE/EWT/ck误差RMS为1.4407919206121504，与reader一致。负极辅助jtot索引152–156占平方加权贡献99.999998%，index153占99.860044%；这是同native调用内记录的一次局部拒绝，`terminal_error_test_failure=false`，不能称为最终native致命拒绝或物理因果。该trial h=4.3587e−13 s，小于当时t的1ULP=4.5475e−13 s。

Observer绑定确有captured_solve_call_id；原Python汇总器在验证它等于solve_call_id后没有保留输出，所以原JSON仅显示1189。源码检查确认其同call资格，新reader现将已验证ID显式保留；不改写本次原始context。

[原始上下文](idaklu_failure_context.json)、[summary](summary.json)、[manifest](source_manifest.json)、[最终状态记账](terminal_audit.json)保留全部错误/flag/来源。私有与public39400的末返回y/yp及末8时间样点逐元素相同，仅为此case描述，不声明binary/numerical全域等价。前3曲线/原生数组/日志保留，未创建任何接受state文件。实际CPU/RSS未知，分配CPU时间28秒。

下一步拟在当前180模型复用既有同实函数stable负极OCP表达式候选，保持所有误差控制/容差/时钟/物理检查，检验浮点抵消假设；不预称修复，任何新实际评价/积分仍须独立用户运行额度。
