# `reuse_window`：沿用另一结构的窗口

默认关闭。旧名 `window_transfer` 仍可用，会打印弃用提示。

不重新搜索窗口，直接沿用另一个结构上已经选好的窗口：读入其相对费米能级的能量边界，按本结构的 Ef 平移后使用。

- 配置：`"methods": {"reuse_window": true}`，`transferred_window_path` 指向相对窗口 JSON。与 `auto_window` 同时打开时，沿用的窗口优先。
- 实现：`reference_transport.jl` 的 `relative_window` / `transfer_window`。
- **证据：有潜力，没有与修正基线直接对照**，节省时间和误差上的收益都未认证。
