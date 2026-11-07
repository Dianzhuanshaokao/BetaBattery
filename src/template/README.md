# src/template

临时/探针模块的隔离区。active 代码（`src/` 其余目录、`scripts/`、`tests/` 顶层）禁止 import 本目录；只允许 `scripts/template/`、`tests/template/` 引用。

当前没有需要迁入的模块：7D 探针只依赖 `src/` 的正式组件；Stage B–F 骨架按根 §6.4 保留在 `src/degradation/`，不属于临时文件。新增一次性实现时放在这里，并在对应 `scripts/template/`、`tests/template/` 中登记入口。
