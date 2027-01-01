# IssueLens

给 Coding Agent 用的代码仓库检索：输入一条 GitHub issue，返回最可能要改的函数和文件。只用 CPU，不需要 GPU 和 API Key。

本项目基于开源项目 [semble](https://github.com/MinishLab/semble) 0.9.2（MIT）二次开发。切块检索、两个嵌入模型、增量索引、安装器和 MCP 服务框架来自上游，原文档见 [README_semble.md](README_semble.md)。

## 新增了什么

| 功能 | 命令 | MCP 工具 |
|---|---|---|
| 从 issue 定位函数和文件 | `semble locate issue.txt ./repo` | `locate_issue` |
| 查谁调用了某个函数 | `semble callers QuerySet.filter ./repo` | `find_callers` |

两个功能目前只支持 Python，并且需要本地代码目录。

## 效果

SWE-bench Lite 里 274 条真实 issue。一条 issue 的所有正确位置都进入前 k 名才算对（Acc@k，%）。BM25 和 semble 都取各种用法里最好的成绩。

| 方法 | 文件 Acc@1 | 文件 Acc@5 | 函数 Acc@5 | 函数 Acc@10 |
|---|---:|---:|---:|---:|
| BM25 | 48.5 | 71.9 | 38.7 | 49.6 |
| semble | 40.5 | 74.1 | 32.1 | 43.1 |
| **IssueLens** | **57.7** | **85.0** | **52.2** | **59.9** |

权重只在另外 6 个仓库上调整，测试集的配置事先冻结。评测方法、逐步消融和没有效果的尝试见 [benchmarks/swebench](benchmarks/swebench/README.md)。

调用关系的准确度用运行时记录的真实调用来检验。下面是没有参与规则调整的 pytest 源码，共 744 条调用：

| 方法 | 召回率 | 精确率 |
|---|---:|---:|
| semble `find_related`（前 5 条） | 27.6% | 3.9% |
| **`find_callers`** | **76.3%** | **≥ 87.1%** |

## 工作原理

```
issue ─ 解析 ─┬─ 标题 / 正文 / 代码 ── 稀疏检索 + 稠密检索 ─┐
              ├─ 提到的标识符 ──────── 符号表查找 ───────────┼─ 加权融合 ─ 函数排名、文件排名
              └─ 路径、行号、堆栈 ──── 符号表查找 ───────────┘
```

1. **按函数建索引**：用 Python AST 把每个函数、方法、类体和模块体变成一个检索单元，不再按 750 字符切块。（[symbols.py](src/semble/locate/symbols.py)）
2. **拆开查询**：整条 issue 做一个向量会冲淡关键词，所以标题、正文、代码分别检索。（[issue.py](src/semble/locate/issue.py)）
3. **按仓库调整词权重**：稀疏模型的词权重是通用的，不知道 `dicom` 在 pydicom 里到处都是，所以再乘上词在当前仓库的稀有度。（[locator.py](src/semble/locate/locator.py)）
4. **利用明确线索**：issue 点名的函数和类、文件路径、GitHub 代码链接、报错堆栈，直接查符号表。
5. **调用图**：跨文件解析导入、再导出、继承、`self`/`super()`，并从类型标注和构造调用推断变量类型。（[names.py](src/semble/locate/names.py)、[graph.py](src/semble/locate/graph.py)）

## 使用

```bash
pip install -e ".[mcp]"
semble locate issue.txt ./repo --format text   # issue.txt 第一行是标题
semble callers QuerySet.filter ./repo --format text
```

接入 Claude Code：

```bash
claude mcp add issuelens -- semble
```

## 开发

```bash
pytest tests/locate                        # 新增功能的测试
python -m benchmarks.swebench.prepare      # 下载评测数据和 18 个仓库，约 2 GB
python -m benchmarks.swebench.run test     # 约 9 分钟
python -m benchmarks.swebench.report data/results/test.jsonl --details
python -m benchmarks.call_graph            # 调用图准确度
```

## 许可

MIT，与上游一致，版权声明见 [LICENSE](LICENSE)。
