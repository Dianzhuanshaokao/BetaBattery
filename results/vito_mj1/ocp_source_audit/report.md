# OCP/半电池补充资料核验与 RPT Excel 追查

核验日期：2026-09-21。范围：资料接入、来源与数值对照；不改变 OCP、不放宽拟合域、不新增反演模型、不发布标签。

## 1. 已接入且校验通过的资料

| raw 文件 | 官方 file ID | 字节数 | 来源用途 |
|---|---:|---:|---|
| sturm_fast_charging.zip | 24075806 | 4,842,312 | 半电池 OCP、全电芯及模型图表数据 |
| sturm_model_suitability.zip | 24044975 | 616,990 | 模型精度和 MJ1 动态工况对照；不是 RPT 补录 |
| README_2.txt | 26778218 | 1,616 | 当前 VITO 生命周期条目的说明与作者联系信息 |

全部通过官方元数据的 exact size / MD5，计算 SHA-256；两个 ZIP 均通过 CRC 检查。原包不修改、不展开到 cleaned；来源、许可与原始文件名登记于 `data/VITO_MJ1/manifests/ocp_supplements.json`。完整核验值与包内清单见本目录 `audit.json`。

正确的数据 DOI 来自官方 API，而不是把 Figshare article ID 直接拼成 DOI：

- 快充数据：[10.4121/uuid:e8735cd2-e478-4db5-80bc-b5051961a0ab](https://doi.org/10.4121/uuid:e8735cd2-e478-4db5-80bc-b5051961a0ab)，Johannes Sturm，CC BY 4.0。
- 模型适用性数据：[10.4121/uuid:6590260b-244c-4a17-b134-f7a7cda5b8b5](https://doi.org/10.4121/uuid:6590260b-244c-4a17-b134-f7a7cda5b8b5)，CC BY-NC-ND 4.0；仅保留完整原包作核验参考。
- 生命周期说明：[10.4121/13739296.v1](https://doi.org/10.4121/13739296.v1)，Khiem Trad，CC BY-NC 4.0。

## 2. 坐标与方向证据

快充包 `Content_of_Dataset.txt` 明确标注：

- `Fig2/Fig2a_Data1.txt`：SiC lithiation（负极嵌锂）。
- `Fig2/Fig2b_Data1.txt`：NMC811 delithiation（正极脱锂）。

作者预印本图 2 将横轴定义为 estimated lithiation degree；这对半电池路径对应全电芯充电方向。论文还说明 SiC 存在迟滞，模型考虑两种方向，并使用分段三次插值。因此不能直接把当前 Fig2 数值当作无迟滞放电 OCP 或直接替换本地解析函数。

来源：[TUM 作者预印本](https://mediatum.ub.tum.de/doc/1464367/document.pdf)，印刷页 13、14、23。全文本次成功只读取得，9,099,058 bytes，SHA-256 `1f6260bd864af8a301f1479a06d9fdfda75299e1abe770cb42a5f48ed917d147`；未作为已核验 MD5 的原包混入下载清单。正式论文 DOI 为 `10.1016/j.jpowsour.2018.11.043`。

这确认的是源资料的坐标定义和方向；尚未确认本地解析函数采用完全相同的归一化/标定坐标，也未找到其具体系数的逐项来源证明。

## 3. 与本地函数的定量比较

保持源行及重复横坐标，不对源点重拟合、不移动/缩放坐标、不加电压偏置。暂按相同横坐标比较，只在当前 DVA 声明域内评价本地函数；以下 RMSE 是原始点加权误差，不是均匀化学计量轴积分误差。

| 电极 | 源点数 | 源横坐标范围 | 当前 DVA 域 | 参与比较点数 | RMSE / mV | 最大绝对差 / mV |
|---|---:|---|---|---:|---:|---:|
| SiC | 4369 | 0–0.865721 | 0.002–0.873 | 2385 | 10.646 | 23.171 |
| NMC811 | 3793 | 0.215685–1.0 | 0.193–0.955 | 2354 | 56.357 | 485.571 |

![源曲线与当前解析函数，未经坐标重拟合](comparison.png)

正极大偏差并非本次排序、跳点或平滑造成：源横坐标单调不减，没有 >0.1 V 的相邻电压跳变。在源坐标 0.954378，源点为 3.559789 V，而本地函数约为 3.074218 V。图中本地正极低电压拐点较源曲线更早出现。

这一差异说明“本地函数已忠实复现本来源、且坐标直接等价”的假设尚不成立；不能单凭误差断言函数错误，仍需核对坐标标定、方向及系数来源。

尤其要注意：当前 DVA 的正极下界 0.193 落在该 Fig2b 源曲线的横坐标覆盖范围之外。因坐标等价尚待证实，这不能直接证明 0.193 物理错误，但该数据也不能为这一边界提供直接支持。不得用扩大/平移拟合域来掩盖来源问题。

## 4. 对现有 DVA/SBI 的影响

- 当前 29 条已发布 DVA 标签仍原样保留；其正极触边、参考重复性和多解问题不能仅靠更复杂的 RC 修正解释。
- 暂停增加极化模型自由度，先建立本地函数与原始半电池数据的坐标/方向映射证据。
- 不把其他实验电芯的 OCP 数据伪装为 Cell78–91 的老化 RPT 测量。
- 如果以后需要替换 OCP，须另行确认，并独立审查其与既有 SBI 前向模型的一致性；本轮没有重训、加载或改写 SBI。

## 5. RPT Excel 追查结果

**存在性有文献依据，但未找到可公开下载且能对应当前十颗电芯的结果表。**

证据与查询边界：

1. [EVERLASTING D2.3 §2.1，印刷页 10](https://everlasting-project.eu/wp-content/uploads/2020/03/EVERLASTING_D2.3_final_20200228.pdf) 说明检查结果经分析存入 EVERLASTING 服务器上的独立 Excel 文件。该段不证明 Excel 内含 LLI/LAM，更不证明其属于已公开附件。
2. 生命周期条目的官方 API 只列 19 项（18 CSV 含一个 Cell91 重复项，另有 README），没有单独的 Excel 或 RPT 补录文件；官方版本列表仅有 v1。
3. 已追查项目集合的 27 个条目及顶层文件清单，包含其他温度、日历老化、模型图表及模块实验。未定位当前十颗电芯的 RPT Excel。并未逐一下载全部大型 ZIP，因此不声称彻底排除了所有包内附件。
4. README 引导查看项目集合，并提供历史公开联系地址 `khiem.trad@vito.be`，没有给出检查结果 Excel 的下载地址。邮箱当前有效性未确认。
5. 条目所列 `10.4121/14113139`：本次 Figshare article API 与 DataCite DOI API 均为 404，DOI 解析请求超时。不能将其解释成“确定不存在”，也不能擅自认作另一个已知数据集。
6. 公开网页定向检索未发现对应 Excel 的可验证入口。项目其他 xlsx 线索如车辆驾驶数据不等于电芯 RPT 结果，未混入。

下一步需要数据作者或仓库管理员确认结果表的公开位置/可提供性；索取内容应包括实际 ECU/SCU 时间和 ID、容量/内阻定义、原始 PEC 程序及中断记录，以及如确实开展过的 DVA 结果及半电池/OCP 来源。邮件草稿见 `rpt_excel_request.md`，未发送。

## 6. 验证与复现

```bash
PYTHONPATH=src:. python scripts/data_processing/audit_mj1_ocp_sources.py --plot
PYTHONPATH=src:. pytest tests/test_vito_*.py tests/test_mj1_dva.py tests/test_mj1_scu_rc.py tests/test_mj1_ocp_source_audit.py -q
```

新增数值核验严格 RED→GREEN（模块缺失时测试失败，后实现通过）；覆盖源点/重复坐标保留、非有限拒绝、不越出声明域、已知误差及无重叠不伪造零误差。完整相关回归 123 passed，canonical layout audit 为 ok=true，十颗电芯仍各八文件。

未修改十个原始 CSV、cleaned、OCP 系数、DVA 拟合域及 SBI；未提交 Git，未启动 Slurm。补充 raw 文件被 Git 忽略，不能连同数据一起提交。
