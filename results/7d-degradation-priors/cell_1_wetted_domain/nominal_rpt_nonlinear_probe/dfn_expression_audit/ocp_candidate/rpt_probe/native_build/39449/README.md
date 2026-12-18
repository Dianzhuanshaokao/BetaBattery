# 39449：corrected-trial C-only构建完成（作业额度已关闭）

执行提交`065825d`；CPUcompute/c10/4CPU，COMPLETED/0:0，653秒、2612分配CPU秒（约0.726核小时），requeue/restarts均0。实际CPU与峰值RSS不可得，未用额度不复用。

固定SUNDIALS源导出1次，原LTE补丁/新观察补丁各1次，configure1次，`sundials_idas_shared`目标构建1次（含必要C依赖），56/56构建步骤完成。GNU9/MKL与固定来源保持；新库只发布到本目录private prefix，原pp、39302/39359库未替换。

[build manifest](build_manifest.json)绑定源码、工具、批准配置与库SHA；[静态公开导出检查](logs/static_public_export_audit.json)确认525项公开定义完全相同，试探态标记存在，两个readelf返回0。新库SHA为`ead7ea33e5b7e4674f0daf35eb18c4492296555f4f88d4c85e8bcd938c3cfe15`。配置日志的真实LAPACK测试通过；未使用SuiteSparse_ROOT提示与上游deprecated warning保留在本机原日志，未出现构建失败。

0 C++扩展/SuiteSparse重建、0导入/DFN/IDASolve/IC/积分/训练/安装到pp；没有试探态数据。静态导出集合相同不证明运行期ABI或数值等价，不允许继续RPT/M、模型方程检查或production solver。未来加载与固定39394接受batch10→11的采集需独立作业额度及真实加载门。

保留source/build/prefix/logs以复现和诊断；Git只选择本README、manifest、静态检查和最终状态小报告，不纳入二进制、源码树、原始日志。原源/工具缓存与历史作业额度证据保持，未作清理。执行门已关闭；当前状态见[统一准备记录](../../native_error_test_readiness.json)。
