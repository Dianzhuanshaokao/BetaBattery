# JOULE LG_MJ1 主线数据规范

本目录属于当前 25 °C 主线，继承根 `AGENTS.md` 和 `data/AGENTS.md`。数据来源为 Joule（DOI 10.1016/j.joule.2026.102343），不是 VITO/4TU；不同来源中编号相同的 cell 不得关联为同一电芯。

## 1. 只读来源与标准入口

- `raw/` 保留官方文件字节和名称。主数据来自 Mendeley 10.17632/p5vbbytz3x.1，放电分卷来自 Zenodo 10.5281/zenodo.17844207 的官方 v1.0.4。`manifests/` 登记文件大小、校验和及成员身份。不得覆盖、移动或人为修复原始文件。
- discharge当前405条（81颗×100/200/300/400/500圈），无fresh/F完整Q–V。四条缺起点/复位源只留异常报告；三条retention差异保留备注，不跨表补齐。
- SBI 主入口为 `scripts/sbi_0p1c.py` 和已审计 discharge 成员；标准化 Q–V `observations/` 来自完整 0.1C 放电源，另有`cell_1_ageing_observations.json`由源retention和原始DCIR/SOC表直接、经SHA核验导出，供7D容量/电阻候选使用。旧 `cleaned/` 是 retention/relaxation 脉冲分支，不能替代上述两类输入；只按 cell/协议/RPT 身份和检查点容量对照。观测目录纳入 Git；posterior、模拟与运行报告写入 `results/`，临时解包写入 `scratch/SBI_0.1C/`；禁止在 `cleaned/` 中添加观测缓存。
- 标准完整CC-CV Q–V为100×2 float32，容量均匀点，Q_Ah/3.5与(V-2.5)/1.7；无裁剪、实验噪声、自身容量归一化或伪时间。

## 2. 数据含义与禁止推造

- retention 提供逐圈总容量和 RPT 容量，不是容量—时间曲线；discharge Q–V 不包含实测电流、时间或 Step。局部 relaxation 时间不能拼成连续 ageing 历史。
- 原relaxation表部分第一时间列只有902个非空点，第二组电压延伸1502行；时间缺失必须报告，不能借第一组钟强标所有列。现有清洗器还赋规则电流、合成时钟与估计throughput，故仅legacy，不作为真实时序。
- Joule电阻为SOC分组2C/10s名义脉冲；放电前准备/静置与源取点须绑定，不直接采用VITO30s R或历史17个SOC的平均R冒充同一观测。cell 1 的源文件哈希、六个RPT路径、SOC辅助表和官方 v1.0.4 取点规则见 `manifests/joule_mj1_cell_1_dcir.json`；`src/degradation/joule_mj1_ageing_observation.py` 保留两种准备倍率各17点的 `(V_pre−V_pulse)/7 A`，并按官方 `SOC_Data` 恢复100–400圈实际SOC。六个原始CSV的第一时间列在取点行300/301均为`600/600 s`，第二组对应行900/901为`1798/1800 s`，行902后该列空白而第二组电压继续；这不足以把源压差赋为已核实的10秒末端电阻。官方DCIR导出只覆盖100–400圈；500圈缺SOC辅助表，仅保留探索性原始压差，不进入候选电阻观测。不从旧 `cleaned/traces.csv` 的合成时间推断脉冲10秒末端。
- 缺LLI/LAM不填零、不插值、不借邻近RPT或VITO标签；fresh容量不等于有fresh电压曲线。100圈有效状态不称新鲜BOL。
- 模型适配结果均属于 Joule-adapted。后续数据划分和新的 `cleaned` 结构须另行确认；本规范不授权改动旧 `raw/cleaned`。
- 论文Methods/S13与v1.0.4回源核实了名义完整RPT准备：脉冲序列后充至4.2V/CV到0.05C再0.1C完整放电。Rest1/Rest2是脉冲准备/松弛，不是已知完整放电前静置；额外等待、Q=0事件与CSV生成链未公开。源首行不赋OCV/加载标签，不从relaxation的time_step=2推造Q–V时钟；CRC05-10未有实际校准/量程证据，不能从文件小数位或模型残差标定sigma。

## 3. 命名、发布与清理

新工具使用joule_mj1或sbi_0p1c前缀，官方名称和既有稳定路径保留；处理版本写metadata/Git，不创建new/final多套入口。源manifest可提交，原始包/CSV/本机解包路径不入Git。输出拒绝覆盖或staging后原子发布。

SBI入口不再要求scratch作者源码或读取历史verification的绝对解包路径；register/prepare必须显式--extracted-root，真实分卷/成员验证仍执行。历史解包缓存仍是本机真实输入，永久布局未确定，未迁移/删除。计算/数据功能按TDD，清单必须验证源哈希、唯一cell/RPT、异常保留和标准编码。
