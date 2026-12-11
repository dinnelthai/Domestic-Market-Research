# Solana & BSC 内盘量化挖掘与全目标战法底座 (`Domestic-Market-Research`)

[![Colab 00 - SOL A100 Overnight Runner](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dinnelthai/Domestic-Market-Research/blob/main/notebooks/00_All_In_One_Unattended_Pipeline.ipynb)
[![Colab 00-BSC - BSC All-Inner-Pool A100 Runner](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dinnelthai/Domestic-Market-Research/blob/main/notebooks/00_BSC_All_In_One_Unattended_Pipeline.ipynb)
[![Colab 01 - CPU High-RAM ETL & Baseline](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dinnelthai/Domestic-Market-Research/blob/main/notebooks/01_CPU_HighRAM_ETL_and_Baseline.ipynb)
[![Colab 02 - A100 GPU Master Tables](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dinnelthai/Domestic-Market-Research/blob/main/notebooks/02_A100_GPU_Master_Tables_Pipeline.ipynb)
[![Colab 03 - Dual-Mode Playbook Lab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dinnelthai/Domestic-Market-Research/blob/main/notebooks/03_Inner_Pool_Playbook_Lab.ipynb)

基于海量 **Solana（Pure Pump.fun）** 与 **BSC 全内盘（Four.meme / Flap / 其它发射台）** Bonding Curve 联合曲线逐笔交易明细 JSON 数据，结合 **Google AI Ultra（Colab High-RAM CPU + A100 GPU + Google Drive）** 构建的「**一次清洗计算、四端共同调用**」链上微观结构量化研发工程。

---

## 零弹窗隔夜挂机模式（推荐 · 纯官方 Drive API v3 · 0 弹窗 + 0 风控警告）

| 模式 | 入口 | 算力档位 | 授权弹窗 | 核心能力 | 一键打开 |
| :---: | :--- | :---: | :---: | :--- | :---: |
| **SOL 全自动隔夜版** | `notebooks/00_All_In_One_Unattended_Pipeline.ipynb` | `A100 / T4 / CPU High-RAM` | **0 次**（官方 Google Drive API v3） | 单会话一气呵成跑完 SOL Stage 01→02→03（多进程 ETL + A100 GPU），自动拉取云盘 `sol_meme_data/raw_inbox/` 或 `raw_trades.zip`，跑完回传最新结果并归档 `runs/<RUN_ID>/` 与晨间简报 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dinnelthai/Domestic-Market-Research/blob/main/notebooks/00_All_In_One_Unattended_Pipeline.ipynb) |
| **BSC 全内盘隔夜版** | `notebooks/00_BSC_All_In_One_Unattended_Pipeline.ipynb` | `A100 / High-RAM` | **0 次**（官方 Drive API v3，支持自动降级 `drive.mount`） | 覆盖 BSC 全部内盘发射台（Four.meme `*4444`/`*ffff`、Flap `*7777`/`*8888` 及通用 1B/TT5 发射台）；18 位精度、自动剔除 USDT/主流币、`trade_type=5` 毕业识别、`0.5s/块` 双延迟回测 + 分发射台报告，自动同步云盘 `bsc_meme_data/` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dinnelthai/Domestic-Market-Research/blob/main/notebooks/00_BSC_All_In_One_Unattended_Pipeline.ipynb) |

**一次性配置（纯官方 SDK，之后永久 0 弹窗、0 Colab 警告）**：
1. 在 Colab 左侧栏 **🔑 Secrets** 新增 **`GDRIVE_OAUTH_JSON`**（推荐，满血个人 2TB 空间，JSON 含 `client_id`、`client_secret`、`refresh_token`）或 **`GDRIVE_SA_JSON`**（Shared Drive 适用），开启 **Notebook access**。
2. 以后直接把新数据丢进云盘 `sol_meme_data/raw_inbox/`（SOL）或 `bsc_meme_data/raw_inbox/`（BSC，支持 `.zip` 或多币 `query_result_*.json`），点 `Run all` 即可去睡觉。

> **本地极速全自动命令（中小批量数据 0 弹窗秒跑）**：
> ```bash
> # Solana Pure Pump.fun
> python -m src.run_all --chain sol --raw-input /path/to/sol_batch_dir --data-root ./data/sol_meme_data
>
> # BSC 全内盘 (Four.meme / Flap / 全发射台)
> python -m src.run_all --chain bsc --raw-input /path/to/bsc_batch_dir --data-root ./data/bsc_meme_data
> ```

---

## 分阶段 Google Colab 三步流水线（交互式调试用）

| 阶段 | Colab 笔记本 | 推荐算力档位 | 核心职责与落盘产物 | 一键打开 |
| :---: | :--- | :---: | :--- | :---: |
| **Stage 01** | `notebooks/01_CPU_HighRAM_ETL_and_Baseline.ipynb` | `CPU + High-RAM` | 挂载云盘 → 拉取 `raw_trades.zip` 至本地 `/content/raw_json` 高速 NVMe 解压 → 多进程去重转 ZSTD Parquet 分片 → 零泄露早期特征提取与 LightGBM 基线验证 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dinnelthai/Domestic-Market-Research/blob/main/notebooks/01_CPU_HighRAM_ETL_and_Baseline.ipynb) |
| **Stage 02** | `notebooks/02_A100_GPU_Master_Tables_Pipeline.ipynb` | `A100 GPU + High-RAM` | 直接读取 Parquet 分片 → GPU/CPU 自适应 Louvain 同区块非标 Gas 庄家团伙挖掘 + PyTorch `ScriptFingerprintTransformer` 序列指纹 + 双延迟 EV 矩阵 + 底仓止盈与 Cook 配方反演 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dinnelthai/Domestic-Market-Research/blob/main/notebooks/02_A100_GPU_Master_Tables_Pipeline.ipynb) |
| **Stage 03** | `notebooks/03_Inner_Pool_Playbook_Lab.ipynb` | `A100 / CPU High-RAM` | 剔除 `0%–15%` 盲狙逆向选择区 → 三段式战法（`20%–45%` 换手承接 / `60%–78%` 临门冲刺 / `92%–96%` 毕业分流）双延迟网格回测 → 导出 `auto_bot_rules.json` 与 `manual_trader_checklist.md` 及全套可视化图表 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dinnelthai/Domestic-Market-Research/blob/main/notebooks/03_Inner_Pool_Playbook_Lab.ipynb) |

---

## 一鱼四吃架构与云端目录约定

### Google Drive 存储规范 (`/content/drive/MyDrive/sol_meme_data/`)
- `raw_trades.zip`：原始逐笔交易 JSON 压缩包输入
- `parquet_clean/`：去重、序列重排、防泄露清洗后的 ZSTD Parquet 分片
- `master_tables/`：五大核心资产母表：
  1. `master_1_wallet_cabal_tags.parquet`：无转账关联的同步非标 Gas 老鼠仓聚类（`SERIAL_RUGGER` / `STRONG_MM_CABAL` / `MIXED_SYBIL_CLUSTER`）
  2. `master_2_token_script_purity.parquet`：16 维 Transformer 操盘脚本向量 `script_emb_00..15` + `0–100` 真换手纯度分 `true_turnover_purity_score`
  3. `master_3_entry_ev_matrix.parquet`：`Auto-Bot (1–2 Slots / +3 笔成交)` 与 `Manual (5–8 Slots)` 双延迟真实滑点校准 EV 矩阵
  4. `master_4_exit_calibration.parquet` & `master_4_cook_ignition_recipes.parquet`：`<=25%` 底仓 `20%/35%/50%/70%` 出货逃顶校准与前 5 Slot 点火撬动乘数反演
  5. `master_5_burner_syndicate_registry.parquet`：一次性换壳烧录 Dev 与专职私有桥接钱包（`BUNDLER_BRIDGE` / `SPL_DUMPER_BRIDGE`）关联图谱及黑/白名单定性表
- `playbook_outputs/`：
  - `burner_syndicate_watchlist.json`（`v2.1`）：`O(1)` 毫秒级换壳集团桥接钱包实时查询字典（区分 `BLACKLIST_BURNER_RUG_EMPIRE` 秒封黑名单与 `CONDITIONAL_WHITELIST_MM_SYNDICATE` 高毕业做市集团真/假局特征）
  - `auto_bot_rules.json`（`v2.2`）：六道全局致死结构前置过滤（`L1` 流水线 Dev + `L1b` 样本外换壳桥接号实时识破 + `L2–L5`）+ 事件驱动特殊结构（`S1`、`S2 / S2-B`、收紧版 `S3`）机器参数包
  - `manual_trader_checklist.md`（`v2.2`）：《Pure Pump.fun 内盘特殊结构作战手册》
  - `discovered_patterns.json` & `discovery_report.md`：无先验假设自动探索引擎（样本外验证 `+EV` 子结构、高致死陷阱规则、KMeans 庄家操盘流派聚类、换壳烧录 Dev 隐身集团溯源）

### 实盘系统工程规范与联合种子库（对接 `logearn-pulse / Pump-Aegis`）
- **实盘架构与策略权威蓝本**：`docs/PUMPFUN_V2_1_LIVE_STRATEGY_SPEC.md`（`v2.2` 跨 60 天三批次累计 `47,107` 币实证校准版）
- **双批次合并换壳黑名单种子库**：`data/merged_seed_v2_2/burner_syndicate_watchlist.json`（`1,505` 个换壳集团与桥接钱包 `O(1)` 字典，含 `583` 个核心黑名单桥接号）

---

## 数据字典与防未来函数泄露最高红线

1. **严禁 `launch_time` 入模或参与特征过滤**：原始 JSON 中的 `launch_time` 实为**外盘毕业发射时间戳**（死盘缺失或为 0）。`src/etl_parquet.py` 在解析入口即强制剥离 `launch_time`，仅保留审计列 `grad_time_label`，且 `src/config.py::assert_no_leakage_columns` 对所有特征矩阵执行硬拦截。
2. **真实成交时序还原**：原始文件近似逆序排列，ETL 强制将 `trade_type == 8`（创世铸币 10 亿枚）锚定在 `tx_idx = 0`，其余流水严格按 `(block_id ASC, 文件逆序行号 seq_order ASC)` 还原链上真实成交序列，并以 `min(block_time)` 作为唯一创世时间 `start_time`。
3. **毕业金标准去噪识别**：精准区分 `trade_type == 3` 中的「曲线打满迁移 ~2 亿枚流动性至外盘 AMM 池」与「盘中普通 SPL 钱包转账/销毁噪音」，零未来信息泄露判定 `is_graduated`。
4. **靓号夹子与默认 Gas 剥离**：构建庄家共现图时自动剔除 `sssss`、`nnn`、`cash`、`BLACK`、`Brrrr`、`6666`、`8888`、`9999`、`haqq` 等夹子前缀及 `5000 / 9000 / 15000 / 20000 / 105000 / 1005000` 常规默认 Gas，专抓 `5450`、`5045` 等非标同源脚本指纹。

---

## 本地开发与自动化测试

```bash
pip install -r requirements.txt
pytest tests/test_pipeline_smoke.py -v
```
