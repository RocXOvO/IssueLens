# IssueLens

给 Coding Agent 用的代码检索：输入一条 GitHub issue，返回最可能要改的文件和函数。只用 CPU，不需要 GPU 和 API Key。

本项目基于开源项目 [semble](https://github.com/MinishLab/semble) 0.9.2（MIT）二次开发。切块检索、两个嵌入模型、增量索引、安装器和 MCP 服务框架来自上游，原文档见 [README_semble.md](README_semble.md)。下面两个核心功能是新增的，目前只支持 Python。

在 SWE-bench Lite 的 274 条真实 issue 上，一条 issue 要改的位置全部进入前 k 名才算对（Acc@k，%）：

| 方法 | 文件 Acc@5 | 函数 Acc@10 |
|---|---:|---:|
| semble | 74.1 | 43.1 |
| BM25 | 71.9 | 49.6 |
| **IssueLens** | **85.0** | **59.9** |

semble 和 BM25 都取各种用法里最好的成绩。权重只在另外 6 个仓库上调整，测试集的配置事先冻结。

## 核心一：把 issue 拆开查

issue 不是一句搜索词，描述、代码和报错混在一起。整条拿去查，关键信息会被冲淡。

IssueLens 把标题、正文、代码分开检索，再按名次加权合并。只这一步，函数 Acc@10 就从 43.8 升到 52.9，是所有改动里最大的一次提升。

以 SWE-bench 的 django-11815 为例：迁移文件里写的是枚举的值，应该写枚举的名字，要改的是 `EnumSerializer.serialize`。整条 issue 一起查，它排在 50 名以外，因为正文大半在讲翻译；标题单独查，它排第 1。

## 核心二：改函数前，先查出谁在调用它

找到要改的函数以后，还要知道改动会影响谁。按相似度检索查不到调用关系，所以 IssueLens 用 Python AST 解析导入、继承和变量类型，建立跨文件的调用图。

用 pytest 运行时记录的 744 条真实调用检验，召回率 76.3%，精确率不低于 87.1%。没有执行到的调用不算错，所以精确率是下限。

## 使用

两个功能都需要本地代码目录。

```bash
pip install -e ".[mcp]"
semble locate issue.txt ./repo --format text          # 该改哪里，issue.txt 第一行是标题
semble callers QuerySet.filter ./repo --format text   # 谁在调用它
```

接入 Claude Code 后，Agent 可以直接调用 `locate_issue` 和 `find_callers` 两个 MCP 工具：

```bash
claude mcp add issuelens -- semble
```

## 实现与评测

新增代码在 [src/semble/locate](src/semble/locate)：[issue.py](src/semble/locate/issue.py) 解析 issue，[symbols.py](src/semble/locate/symbols.py) 按函数切分代码，[locator.py](src/semble/locate/locator.py) 检索和合并，[names.py](src/semble/locate/names.py) 和 [graph.py](src/semble/locate/graph.py) 建调用图。

检索时还用了词在仓库内的稀有度、issue 点名的标识符、文件路径和报错堆栈。每一步的贡献、没有效果的尝试、速度和局限都在[评测报告](benchmarks/swebench/README.md)里。

```bash
pytest tests/locate                        # 新增功能的测试
python -m benchmarks.swebench.prepare      # 下载评测数据和 18 个仓库，约 2 GB
python -m benchmarks.swebench.run test     # 约 9 分钟
python -m benchmarks.swebench.report data/results/test.jsonl --details
python -m benchmarks.call_graph            # 调用图准确度
```

## 许可

MIT，与上游一致，版权声明见 [LICENSE](LICENSE)。
