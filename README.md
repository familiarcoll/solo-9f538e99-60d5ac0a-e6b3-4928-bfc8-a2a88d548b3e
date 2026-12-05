# 线扫灰度行缺陷推理服务

线扫产线换料后灰度行宽度可能变窄。本服务让值班员提交灰度行，由 NumPy
跑内置的两层一维卷积（核宽均为 3、左右系数非零、每层两侧补零保宽），
在固定字节上限的共享工作区上完成推理，并通过 Flask 页面展示各单状态、
实算宽度、工作区占用与分配次数。

## 关键语义

- **宽区复用与分数一致性**：短行被分到宽度 W ≥ n 的工作区段，按全宽 W
  计算；每层卷积前屏蔽该层缓冲的闲置区（清零），使原宽 n 列的计算邻域
  与"按原宽 n 单算"逐元素相同，返回的 n 列分数严格一致。
  屏蔽若缺失，第一层会在行尾带出非零中间值并污染第二层末列
  （`tests/test_model.py::test_without_idle_masking_result_diverges` 反证）。
- **字节记账**：底层只有一块 `WS_TOTAL_BYTES` 字节的 float64 缓冲，
  输入/中间/输出三段都从其中切。按需切分、first-fit；单子独占的字节
  （含闲置列）全额计入占用，释放后相邻区段合并。
- **暂停/继续**：提交只完成分配，单子停在 `READY`，即"拿到工作区后暂停"，
  期间持续独占该区；`POST /api/jobs/<id>/resume` 继续推理。
- **出分失败处理（NaN/Infinity/卷积抛错）**：
  - 灰度行输入本身全有限，但两层卷积在 float64 下溢出为 `NaN/Infinity`
    （或卷积自身抛错）时，非有限值不是合法分数，**不会被记为 DONE**；
  - 提交时先按原宽单算预演：确定无法出有限分数的单直接 `REJECTED`
    （HTTP 422），不进队列、不占工作区；暂时放不下而排队的单，也可在
    拿到区并继续推理后落 `FAILED`；
  - `FAILED` 是终态：`scores` 恒为 `null`、保留 `failure_reason`、不占
    工作区，可被 `/api/clear` 清理；对它再点「继续」幂等返回，不重算；
  - 卷积停止读写后立即归还失败单的区段并合并，已点「继续」的排队单按
    原提交顺序唤醒、接手并出分；状态查询与其他单据全程可读；
  - 能出有限分数的行（含极端但结果有限的输入）暂停/继续照常，原宽各列
    分数仍与"按原宽 n 单算"逐列一致；
  - 服务端 JSON 关闭裸 `NaN/Infinity` 输出（`allow_nan=False`），单据
    列表不会再因非有限 token 无法刷新。
- **放不下的两种处理**：
  - 需求超过工作区总上限（单独也放不下）→ 立即 `REJECTED`（HTTP 422）；
  - 总量够但当前被占满（暂时放不下）→ `QUEUED` 排队，其他单释放后自动安置，
    暂停期间放得下的其他单照常并行分配。

## 启动（Docker Compose）

```bash
docker compose up --build
# 浏览器打开 http://localhost:5000
```

工作区上限通过环境变量 `WS_TOTAL_BYTES` 调整（默认 1200 字节）。

## 本地开发 / 自测

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest
```

## HTTP API

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/` | 值班页面（各单状态、原宽/实算宽、占用、分配次数、失败原因） |
| POST | `/api/jobs` | 提交灰度行，body：`{"row": [..]}` 或 `{"row": "1, 2 3"}`；返回 201 且单子停在 READY/QUEUED；超限或预演确定无法出分返回 422（REJECTED，带原因、不占区） |
| POST | `/api/jobs/<id>/resume` | 继续单子；成功返回 n 列分数并释放区段；出分失败返回 200 且状态为 `failed`（无分数、带 `failure_reason`、区段已释放）；终态单幂等 |
| GET | `/api/status` | 工作区与全部单据快照（严格 JSON，不含裸 NaN/Infinity） |
| POST | `/api/clear` | 清理已结束（DONE/FAILED/REJECTED）记录 |

单据状态：`queued`（等区）→ `ready`（拿区暂停）→ `running`（推理中）→
`done`（出分完成）；终态另有 `rejected`（提交时退回）与 `failed`
（已拿区推理但无法出分）。后两者带 `failure_reason`、`scores` 为 `null`。

## 目录

```
app/model.py       两层卷积、宽区屏蔽、有限性校验与提交预演
app/workspace.py   字节工作区、first-fit 分配、状态机（含 FAILED 终态与失败收尾）
app/server.py      Flask API（严格 JSON，拒绝裸 NaN/Infinity）
app/templates/     值班页面（含失败徽章与原因展示）
tests/             模型、分配器、API 与端到端场景自测
```
