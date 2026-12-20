# AGENTS.md

本文件是本目录（项目根）下工作的 Agent 必须遵守的约定。请先完整阅读再动手。
**除非用户明确要求，否则不要修改本文件**（原因见第 4 节）。

---

## 1. 文件与目录存放约定

### 1.1 禁止使用 `/tmp`

`/tmp`（以及 `/var/tmp`、`/run`、系统临时目录）在机器/容器**重启后会被清空**，代码和产物会丢失。
**所有文件一律保存到当前项目目录的子目录中**，不要写到项目目录之外。

### 1.2 推荐的子目录

不存在时按需创建（`mkdir -p`）。按用途命名，不要把所有东西堆在根目录：

| 目录 | 用途 |
| --- | --- |
| `./tmp` | 临时中间文件（本质是项目内的“临时区”，重启不丢） |
| `./scripts` | 可执行脚本（shell / python / 工具脚本） |
| `./src` | 主要源代码 |
| `./tests` | 单元测试 / 集成测试 |
| `./assets` | 静态资源（字体、模板、小素材） |
| `./binaries` | 编译产物、第三方可执行文件、二进制发布包 |
| `./build` / `./dist` | 构建中间产物 / 最终分发产物 |
| `./data` / `./datasets` | 数据集、输入数据 |
| `./configs` | 配置文件（yaml/json/toml/ini） |
| `./docs` | 文档、说明、设计稿 |
| `./logs` | 运行日志 |
| `./imgs` | 图片 |
| `./videos` | 视频 |
| `./musics` | 音频 |
| `./models` / `./ckpts` / `./weights` | 模型文件、检查点、权重 |
| `./outputs` / `./results` | 程序输出、实验结果、评测报告 |
| `./reports` | 汇总报告（html/md/pdf） |
| `./notebooks` | Jupyter notebook |
| `./cache` | 可重建的缓存 |
| `./envs` | 虚拟环境（venv/conda） |
| `./vendor` / `./third_party` | 第三方依赖或 vendored 代码 |
| `./backups` / `./archive` | 备份、归档、历史版本 |
| `./state` | 运行时状态、数据库文件、持久化数据 |

命名原则：**目录名用复数英文小写**；若项目已有既定目录结构，优先沿用，不要另起炉灶。

### 1.3 硬性要求

- 生成的大文件（日志、图片、视频、模型、数据集）必须落到上面对应的子目录，不要放在项目根目录。
- 临时文件用 `./tmp` 而非 `/tmp`，命令示例：`TMPDIR=./tmp mktemp -p ./tmp`。
- 不要再把 `./tmp` 当成一次性目录而随意删除整个项目根；只清理 `./tmp` 内部内容。

---

## 2. Git 使用约定

### 2.1 初始化

- 开始改动前先检查是否存在 `.git`：
  - 不存在 → 运行 `git init`。
  - 存在 → 直接使用。
- 建议先设置基础信息（若未配置）：`git config user.name` / `git config user.email`。

### 2.2 `.gitignore`

- 若根目录没有 `.gitignore`，**必须创建**。
- 至少忽略大文件 / 生成物目录：

```gitignore
# 临时与生成物
/tmp/
/assets/
/logs/
/imgs/
/videos/
/musics/
/build/
/dist/
/cache/
/outputs/
/results/
/reports/
/envs/

# 大文件 / 模型
/models/
/weights/
/ckpts/
*.ckpt
*.pth
*.pt
*.safetensors
*.bin
*.onnx
*.h5
*.pb
*.gguf

# 归档与数据
/backups/
/archive/
/data/
/datasets/
*.tar
*.tar.gz
*.tgz
*.zip
*.7z

# 系统与编辑器
.DS_Store
Thumbs.db
*.swp
*~
.idea/
.vscode/
__pycache__/
.pytest_cache/
*.pyc
*.log
```

- **后续开发中一旦出现新的大文件类型（如 `*.ckpt`、`*.safetensors`、`*.parquet`、`*.bag`、`*.mp4` 等），必须同步把对应后缀 / 目录补进 `.gitignore`**，避免误提交大文件。
- 对确实需要保留的空目录，放一个 `.gitkeep` 占位。

### 2.3 提交

- 在**重要修改完成后**及时提交：

```bash
git add .
git commit -m "descriptions"
```

- commit message 要具体描述改动（做了什么、为什么），避免 `update`、`fix` 之类无信息量的信息。
- 不要提交密钥、token、密码、证书等敏感信息；必要时加入 `.gitignore` 并改用环境变量。
- 除非用户明确要求，不要执行 `git push`、`git reset --hard`、`git push --force`、改写历史等破坏性操作。

---

## 3. 禁止 / 慎用的危险命令（死循环、死锁、卡死）

Agent 运行命令时**没有交互式终端**，以下情况会导致命令永久挂起、把自身杀死或产生死循环。
**默认禁止直接运行**；确需执行时必须加 `timeout`、重定向输入、或放入 tmux 后台运行。若判断可能卡死，先停下来向用户确认。

**通用防护：**
```bash
timeout 30 <cmd>                       # 加超时
<cmd> < /dev/null                      # 断开 stdin，避免等待输入
tmux new -d -s <name> '<cmd>'          # 后台/常驻任务统一用 tmux（见 3.3）
export PAGER=cat GIT_PAGER=cat          # 关闭分页器
```

### 3.1 自匹配导致自杀 / 卡死

- ❌ `pkill -f "string"` / `pkill "string"` / `killall name`
  - `-f` 会匹配整条命令行；执行该命令的 shell 自身的命令行里往往就包含这个 `string`，于是 **pkill 把发起它的 shell（或自己的父进程）也杀掉**，命令表现为“卡死”或会话中断。
  - ❌ `kill 0`（杀掉整个进程组，含自己）、`kill -9 -1`（杀掉该用户所有进程）、`pkill -9 -f .`
  - ✅ 正确做法：先 `ps`/`pgrep` 看清 PID，再 `kill <具体PID>`；或用精确匹配 `pkill -x <name>`，并避免在命令串里直接写目标字符串（可借助 `[s]tring` 写法）。
- ❌ `ps aux | grep foo` —— 结果里永远包含 `grep foo` 自己，容易误判/误杀；改 `pgrep -fl foo`。

### 3.2 等待 stdin / 交互输入（永不返回）

- ❌ 裸 `cat`、`grep`（无文件参数）、脚本里的 `read`：无输入时永久阻塞。
- ❌ 交互式程序：`ssh`（密码提示）、`sudo`/`su`/`passwd`、`ftp`/`telnet`、`mysql`/`psql`/`redis-cli`、`python`/`node`/`irb`（无脚本进 REPL）、`vim`/`nano`/`less`/`more`/`man`。
- ❌ 会打开编辑器的命令：不带 `-m` 的 `git commit`、`git rebase -i`、`git merge`（冲突时）、`git config -e`。
- ❌ 会等待确认的包管理/工具：`npm init`（无 `-y`）、`apt-get`（无 `-y`）、`pip` 交互、`ssh-keygen`、`openssl` 交互、`docker login`。
- ❌ 带确认的删除/覆盖：`rm -i`、`mv -i`、`cp -i`、`git clean -i`。
- ✅ 正确做法：所有命令显式加非交互参数（`-y`、`--yes`、`--non-interactive`、`-m "msg"`、`-c`/`-e` 传代码），并加 `< /dev/null` 与 `timeout`。

### 3.3 后台 / 常驻 / 交互任务：统一用 tmux（禁止 nohup 与 `&`）

**禁止**用 `nohup <cmd> &`、`<cmd> &`、`disown` 等方式后台启动任务：
这种方式会**污染 stdout/stderr**、日志与提示混在一起，**后期查看进度、判断是否结束、定位报错都非常困难**，进程还可能随会话退出而丢失，无法可靠管理。
**所有后台任务的启动与结束一律通过 tmux**，交互式程序也放进 tmux 操作。

```bash
tmux ls                                    # 查看已有 session
tmux new -d -s <session> '<cmd>'           # 新开后台 session 运行任务
tmux new -s <session>                      # 新开并进入可交互 session
tmux send-keys -t <session> '<cmd>' Enter  # 向 session 发送命令并回车
tmux capture-pane -t <session> -p          # 抓取当前面板输出，查看进度
tmux capture-pane -t <session> -p -S -300  # 回看最近 300 行历史输出
tmux kill-session -t <session>             # 结束/杀死任务（进入后 Ctrl-C 亦可）
```

- ❌ 永不退出的 follow 命令：`tail -f` / `tail -F`、`journalctl -f`、`docker logs -f`、`docker attach`、`kubectl logs -f` / `kubectl port-forward`。改用 `tail -n 100`、`docker logs --tail 100`，或在 tmux 中运行并用 `capture-pane` 查看。
- ❌ 不加 `-d` 的 `docker run` / `docker compose up`；`docker exec -it`。
- ❌ `watch <cmd>`、`top`/`htop`、`vmstat 1`/`iostat 1`/`mpstat 1`（不带次数）。
- ❌ 常驻服务：`python -m http.server`、`flask run`、`npm run dev`、`next dev`、`nc -l`、`socat`、gunicorn/uvicorn 前台运行。
- ✅ 正确做法：常驻/长任务 `tmux new -d -s <session> '<cmd>'` 启动，进度用 `tmux capture-pane -t <session> -p` 查看，结束用 `tmux kill-session -t <session>`；短期命令用 `timeout` 限定。

**交互式程序（如 Miniconda 安装包、需要交互确认的安装/配置命令）**：也在 tmux 中运行，用 `tmux send-keys` 发送 `yes` / 回车 / 选项完成交互，再用 `tmux capture-pane` 确认结果，避免命令卡在等待输入。

**子 agent**：可新开一个 tmux session 在其中启动 `opencode`；用 `tmux send-keys` 发送子代理名字并回车切换，再用 `tmux send-keys` 发送 prompt 并说明该子代理应如何执行；用 `tmux capture-pane` 查看其输出。

### 3.4 忙等待 / 无界循环

- ❌ `while true; do ...; done`（无 `break`/`exit`/`sleep`）；`until`、`for ((;;))` 同理。
- ❌ `yes`；`yes | <cmd>`（cmd 不消费输入时瞬间刷屏/占满）。
- ❌ 脚本/函数递归调用自身而不设终止条件；Makefile 目标互相调用形成环。
- ❌ **Fork bomb**：`:(){ :|:& };:`。
- ❌ 对永不结束的流做管道：`while read ...` 读一个永不 EOF 的管道。
- ✅ 正确做法：循环必须有明确终止条件与 `sleep`；用 `timeout` 包裹所有可能长时间运行的命令。

### 3.5 等待锁 / 资源导致死锁

- ❌ 对一个已被其他进程持有的文件执行 `flock`；等待已被占用的锁文件 / 互斥量。
- ❌ `cat <named_fifo>` 读一个没有写端的命名管道（永久阻塞）。
- ❌ `dd if=/dev/zero of=... ` / `dd if=/dev/urandom of=...`：无限写入，可能瞬间写满磁盘。
- ❌ 无超时的网络命令连不上/无响应时会卡死：`curl`、`wget`、`git clone`、`pip install`、`scp`、`rsync`、DNS 解析、NFS 挂载。
- ✅ 正确做法：网络命令加 `--connect-timeout` / `--max-time` 或外包 `timeout`；后台/远程命令加超时。

### 3.6 递归 / 扫描爆炸

- ❌ `find /`、`find . ` 递归进 `/proc`、`/sys`、网络挂载盘；`find -L` 跟随符号链接遇到环 → 无限递归。
- ❌ `grep -r` / `du -sh` / `ls -R` 作用于 `/` 或超大目录树；巨大 `**/*` glob。
- ✅ 正确做法：限定目录与深度（`-maxdepth`、`-P` 不跟随链接），并加 `timeout`。

### 3.7 输出阻塞 / 分页器

- ❌ 在 tty 下 `git log`、`git diff`、`git show` 会自动调用分页器 `less` 并**等你按 `q`**，在非交互环境表现为卡死。
- ✅ 正确做法：`export PAGER=cat GIT_PAGER=cat`，或用 `git --no-pager ...`；输出重定向到文件而不是淹没终端。

### 3.8 破坏性 / 不可逆命令

- ❌ 未加引号且变量可能为空的 `rm -rf $VAR`（会变成 `rm -rf /`）；`rm -rf /*`；`rm -rf ~`。
- ❌ `cmd > file` 同时又从同一 `file` 读取；`sort file > file`（先截断再读，数据损坏）。
- ❌ `chmod -R 777 /`、`chown -R` 到系统目录、`dd of=/dev/...`。
- ✅ 正确做法：删除前 `echo`/`ls` 预览目标；变量加引号并加空值保护 `${VAR:?}`；确认路径无误。

> 兜底原则：**任何可能耗时或阻塞的命令，默认加 `timeout` + `< /dev/null`；后台 / 常驻 / 交互任务一律放进 tmux，用 `tmux capture-pane` 查看进度。** 拿不准就先问用户，不要盲目执行。

---

## 4. 文档与记忆维护

**不要轻易修改本文件 `AGENTS.md`。** opencode 会在 `AGENTS.md` 被修改后**自动重新导入其内容**，导致已缓存的 KV cache 失效（cache miss），从而显著变慢、浪费 token。

因此：

- `AGENTS.md`：只放**稳定不变**的通用约定（目录、git、危险命令、记忆规则）。**非必要不修改**。
- `MEMO.md`：保存**记忆类**信息——待办事项、用户要求、todo list、背景信息、当前进度、关键决策。
- `FYI.md`：保存**外部知识类**信息——参考链接、文档 URL、API 说明、资料出处、名词解释。
- `PITFALL.md`：保存**踩坑记录**——之前遇到的陷阱、错误、报错信息、失败的尝试与原因、以及修复方法。

新增或更新信息时，请写进上述对应的 `.md`，而不是往 `AGENTS.md` 里塞。
若确需修改 `AGENTS.md`，先与用户确认，尽量合并成一次改动，避免频繁触发重导入。

---

## 5. 方法命名与原版基线忠实度

用户明确要求：**写方法名时要详细写出每一部分的细节；说“对比原版”时，原版代码一行也不能改。**

- 每次启动长训练前，必须把方法拆成以下字段，并写进启动脚本、日志和报告：
  1. 模型代码文件及来源 commit（例如 `models_PointSea/PointSea_original.py`，commit `bd7c6e8`）；
  2. 参数量与关键宽度；
  3. 输入表示：depth / dense pointmap、通道数（3 / 4 / 7）、是否加 ones/mask/normals、渲染视角数、投影器类型；
  4. 额外模块：FPN、cross-attention、mask-gated conv、aux loss 等；
  5. 损失、BN/eval 协议、batch size、epoch、lr/schedule、seed、数据划分。
- 名称必须体现这些差异，禁止只用 `full`、`baseline`、`PointSea` 这类模糊名字。
- **“原版”或“对比原版”的严格含义**：
  - 使用原始 commit 的模型代码和原始输入管线，不改变通道数、视角数、投影器、BN 行为；不得把 `--method dense_pointmap` 替代 `--method pointsea`，不得用 depth+ones、normals、额外模块或 `set_bn_batch` 冒充原版。
  - 若为了同一训练预算必须改任何一行代码或一个 flag，必须逐项列出，并另起名字（例如 `pointsea_depth3_original_bn_running`），不得继续称为“原版”。
- 启动前核对命令中的 `--model`、`--method`、`--view_channels`、`--bn_mode`、checkpoint 代码版本和参数 count；对不上就不启动。
- 对比新方法与原版时，必须明确列出两者不同的部分；不得把不同输入/不同 BN 协议的结果表述为“原版被击败”。
- 2026-12 教训：full 64M baseline 曾用 `--method dense_pointmap` 启动却标成原版 PointSea；小模型 PointSea baseline 也用了 4 通道/自定义 BN，不是 pristine 原版。旧队列曾用我们的 trainer 套 pristine 模型文件，仍不叫原版；已停止。官方 clone 的复核见 5.1：官方仓库没有 PointSea ShapeNet55 训练脚本；用户随后在 2026-12-19 指示走 fork `bd7c6e8` 的 ShapeNet55 训练脚本并换模型，见 5.2。

### 5.1 2026-12 官方仓库复核（补充）

- 已重新 `git clone https://github.com/czvvd/SVDFormer_PointSea.git` 到
  `official_repos/czvvd_SVDFormer_PointSea`，默认分支 main，commit
  `25bd30c`（2025-10-16）。
- 该官方仓库包含 `models_PointSea/PointSea.py`（PointSea 模型），但
  `main_55.py` / `core/train_55.py` 导入并训练的是 `models.SVDFormer.Model`；
  官方 main 分支、所有 tag、历史中都没有 PointSea 的 ShapeNet55 训练脚本。
  `models_PointSea` 只有 `PointSea.py`、`model_utils.py`、`mv_utils_zs.py`。
- 本 fork 的初始 commit `bd7c6e8` 自带 `train_unified.py`，但只读取
  `config_completion3d`（Completion3D），不是 ShapeNet55；因此也不能冒充
  ShapeNet55 原版 PointSea 训练。
- 结论：官方仓库没有可原样运行的 PointSea ShapeNet55 训练脚本；不能直接
  克隆官方仓库完成“原版”训练。旧 `full64m_orig_queue` 曾用我们的 trainer，
  已停止；当前 `full64m_pair` 不停止。用户 2026-12-19 后续指示的旧代码路径见
  5.2（在 fork 的 `bd7c6e8` ShapeNet55 脚本上换模型，所有修改写入方法名）。

### 5.2 2026-12-19 用户指示后的旧代码基线（取代 5.1 的“无原版队列”）

- 用户指示：在 `bd7c6e8` 上使用其原有 ShapeNet55 训练脚本（本 fork 中是
  `main_55.py` / `core/train_55.py`，原为 SVDFormer），把模型换成
  `models_PointSea.PointSea.Model`；不要改任何 PointSea 网络结构代码；
  **所有改动必须体现在方法名中**，方法名可很长并用引号。
- 已从本 fork 干净 clone 到 `original_repos/fork_bd7c6e8_pointsea` 并 checkout
  `bd7c6e8`。`models_PointSea/PointSea.py` 与 `bd7c6e8` 的 hash 完全一致；模型
  参数 64,061,705（在 step1=4/step2=8/merge=256/local=512 下）。
- 为运行 PointSea 必须做、且已写入方法名的训练脚本适配：
  - 模型 import 从 SVDFormer 换成 PointSea；
  - 视图 renderer 从 SVDFormer 的 1 通道 `PCViews` 换成 PointSea 的 3 通道
    `PCViews_Real`，并去掉 `unsqueeze(1)`（PointSea 输入要求 3 通道；这不是网络
    结构改动）；
  - 网络配置 2/4/1024/1024 → 4/8/256/512；
  - 运行配置 batch16→8、epoch300→30、device→0、outputdir。
- 保持旧脚本的其它协议：AdamW/5e-4/1e-4/StepLR2/0.98/warmup300、DataParallel、
  train.txt 全量（无 held-out）、官方 test 作为每 epoch 验证（easy、8 crop、
  val batch2）、原版 BN、squared CD、seed1、无 dense/normals/aux/hybrid。
- 方法名和完整细节见 `reports/bd7c6e8_pointsea_originaltrainer.md`；队列
  `full64m_bd7c6e8_queue` 在当前 `full64m_pair` 结束后运行（当前不停止）。
- 明确撤回：此前 5.05M/10ep/30ep 的小模型 PointSea 结果不是 pristine 原版，不能
  再作为“之前打败过 PointSea”的依据。

### 5.3 2026-12-20 SVDFormer/PointSea 复核与重启

- 官方/`bd7c6e8`/当前 `models/SVDFormer.py` 的 sha256 完全相同；它不是
  PointSea（1 通道 depth、单 viewattn、44,299,705 参数）；PointSea 是 3 通道、
  双 viewattn、64,061,705 参数。SVDFormer 没有被改写成 PointSea。
- 但 `bd7c6e8` 的 `models_PointSea/PointSea.py` 与官方 25bd30c 的 PointSea 有
  两处差异（pytorch3d.knn_points 替代 Chamfer3D；image BN track false）。当前
  排队的 bd7c6e8 旧代码基线用的是 bd7c6e8 版本，不是官方 25bd30c 版本；已在
  方法名和报告中注明。若要用官方 25bd30c PointSea，需替换模型文件、改方法名，
  并解决官方 Chamfer3D 的 Ninja/JIT 依赖。
- 2026-12-20 19:33 异常重启：full dense control 已完成，不续训；hybrid 在
  epoch 8 中断，best epoch7 完好，已从 epoch7 恢复（修复了 batch-BN checkpoint
  加载顺序）；旧代码基线尚未开始，已在 hybrid 恢复结束后排队。

### 5.4 2026-12-20 用户纠正：必须用官方 25bd30c PointSea，不得用 bd7c6e8 的 pytorch3d 版

- 用户明确：bd7c6e8 的 `models_PointSea/PointSea.py` 是用 pytorch3d 改过的
  **假 PointSea**，不能用于复现原版。必须以官方
  `https://github.com/czvvd/SVDFormer_PointSea` commit
  `25bd30c5572442b33160e78023567866c6ed42fc` 的 PointSea 为准。
- 已建立干净官方 clone `original_repos/czvvd_25bd30_pointsea_oldtrainer`，
  `models_PointSea/PointSea.py` 未改（sha256 `e4a91350...`），使用官方
  Chamfer3D（Ninja 已安装；JIT 正常），无 pytorch3d；64,061,705 参数。
- 官方 SVDFormer 与 PointSea 是两个不同模型：
  - SVDFormer 论文（arXiv:2307.08492）明确输入
    `D ∈ R^{N_V × 1 × H × W}`（1 通道 depth），全局仅 intra-view fusion；
  - PointSea 论文（arXiv:2502.17053）明确说它是在 SVDFormer 上的改进：全局
    inter-view + intra-view fusion，局部加入 path selection；
  - 官方 `models/SVDFormer.py` 为 1 通道、单 viewattn、44,299,705 参数，和
    SVDFormer 论文一致；官方 `models_PointSea/PointSea.py` 为 3 通道、
    viewattn1/viewattn2、64,061,705 参数；官方 `core/train_55.py` 原本导入
    SVDFormer，不是 PointSea。因此官方 ShapeNet55 原训练脚本不是“隐藏的
    PointSea”。
- 旧的 bd7c6e8 队列已停止并删除队列脚本；新官方 PointSea watcher
  `full64m_official25bd30_queue` 排在 `full64m_hybrid_resume` 结束后。
- 官方 PointSea 是同一个 `main_55` trainer 上：模型 import 换为官方
  PointSea，view 从 SVDFormer 1ch PCViews 换为官方 PointSea 3ch PCViews_Real，
  去掉 unsqueeze；网络配置 2/4/1024/1024→4/8/256/512，batch8/30ep；其余协议
  按官方旧 trainer（AdamW/官方 test 作为每 epoch 验证等）。方法名见
  `reports/czvvd_25bd30c_pointsea_originaltrainer.md`。

### 5.5 2026-12-20 假 PointSea 代码清理

- 用户要求删除所有假 PointSea 相关代码，同时不得影响 hybrid 和官方 25bd30c
  真 PointSea。已删除 standalone 假模型 `PointSea.py`、`PointSea_small.py`、
  `PointSea_dilated.py`、`train_unified.py`、`eval_unified.py`、旧脚本、旧
  bd7c6e8 clone 等（清单见 `reports/fake_pointsea_removed.md`）。
- Hybrid 仍依赖 PointSea 派生的 FeatureExtractor/SDG/SDG_l/local_encoder/
  `_load_scaled_resnet`，这些必要组件已隔离到以下文件：
  `models_PointSea/HybridDepsFull.py`、`HybridDepsSmall.py`、`HybridDepsCommon.py`），
  不是假 PointSea 基线入口；hybrid 参数/checkpoint 加载未变。
- `train_shapenet55.py` 只允许 `--model hybrid` / `hybrid_full`。
- 官方 25bd30c PointSea clone/模型/Chamfer3D 与队列保持不动。
- 历史假 PointSea 结果/报告可能仍在磁盘，但无代码可运行；不得引用为原版。
