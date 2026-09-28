# Calibration 规范（src/calibration/）

## 1. 当前职责与状态

主线是 Joule LG_MJ1 25°C 的 SBI_0.1C：新 SNPE/NSF 识别名义100–500圈 RPT 的11D当前有效参数。不是调用旧1C权重得到新鲜BOL，也不是已识别7D ageing。

已有实现：sbi_0p1c_intake、observation、preparation、dfn_pilot；完成405记录绑定、401观测编码及64候选原作者box诊断。联合物理prior已定义未实现；新训练器、模型权重、posterior与Joule7D标定尚未交付。根AGENTS §3/§4是参数权威，不在此复写范围表。

## 2. 11D与初始状态

- 固定lg_mj1_spec的OCP、几何、孔隙率和浓度等；eps_s仍待识别。坐标顺序与log10标记保持11D，D_e/sigma_e是函数倍率。
- 新物理prior为作者box在eps_s_n≤0.73、eps_s_p≤0.64及2.5≤Up(theta_p)-Un(theta_n)≤4.2V上的联合条件化分布，不裁剪draw，不把theta各自改成独立Uniform。
- 准平衡等效初始状态：均匀固相c_s,max×theta、电解液1200mol/m³、298.15K；电势代数求解，不用initial_soc/硬赋4.2V覆盖theta，不补充未证实的充电或静置历史。
- configs/sbi_0p1c.json和pilot.json保留原作者box/已完成37206预算，不能就地改哈希或再次自动提交。联合prior实现应按TDD独立增量；运行成功/初始带载电压是forward诊断，不默认为prior过滤。
- 0.35A CC到2.5V后CV到0.175A，constant SEI；Q–V100×2 float32展平200D，不构造时间、不裁剪、不按自身容量归一化。
- 不混入旧1C的100D输入，不重训/微调旧pickle，不借DVA覆盖eps_s/theta。

## 3. 新训练与7D边界

- 新SNPE/NSF训练路线已授权开发，但昂贵模拟/训练预算、误差模型、隔离切分和posterior采样量另行确认。失败模拟不回填低电压，训练loss不充当独立验证。
- 诊断可辨识性、独立模拟覆盖和真实Q–V predictive后再发布posterior；弱辨识维度保留不确定性，不静默冻结/改维度。
- 7D Li2025 log10三角informative prior与LAM/kcr参数律保持不变；Joule共享/分层结构待确认。缺LLI/LAM独立mask，不借VITO标签；Joule的2C/10s/SOC分组R adapter与reference尚待验证。
- 不将逐RPT有效11D变化自动视为已辨识7D动力学。公开名义协议不是连续真实ageing时序，未知空档/准备状态/RPT退化不猜测为零。

## 4. 路径、债务与后线

默认data/LG_MJ1，结果results/SBI_0.1C，临时scratch/SBI_0.1C；薄入口scripts/sbi_0p1c.py。源审计results/joule_mj1/discharge_source_audit。当前CLI依赖scratch作者脚本/解包目录，pilot还检查旧VITO模型；这是需收束的可移植性债务，不能先清scratch后宣称入口可用。

VITO的1C模型、raw-flow BOL、masked likelihood、exposure及DVA为显式legacy回归，保留原科学边界与输出，不作为Joule默认。旧模型theta_p prior约0.193不被新proposal下界0覆盖。

## 5. 验证与卫生

轻量验证：PYTHONPATH=src:. python -m pytest tests/test_sbi_0p1c_intake.py tests/test_sbi_0p1c_observation.py tests/test_sbi_0p1c_preparation.py tests/test_sbi_0p1c_dfn_pilot.py -q。

DFN耗时计算只经CPUcompute；结束预算不自动重跑。新增联合采样应测试顺序/分布/几何/OCV域/可复现性与解码，不能只测shape。命名、状态、及时清理继承根AGENTS，不积累重复CLI或一次性审查测试。
