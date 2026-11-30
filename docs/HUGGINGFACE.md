# Hugging Face 发布与下载 / Artifact release

GitHub 保存代码、配置、结果表和四段代表视频；Hugging Face 保存权重与大量实验数据。当前尚未上传 Hugging Face，下面的方法不会假设已经有可用的下载链接。Hugging Face 用户名不一定与 GitHub 用户名相同。

## 上传什么

| 目的地 | 内容 | 优先级 |
|---|---|---|
| GitHub，已整理 | 补丁、新增模块、自定义任务与 `.ttm` 场景、配置、结果 CSV/JSON、四段视频、文档 | 现在发布 |
| HF **model** 仓库，例如 `HF用户名/MemCountAct` | 最终候选和适配基线的 `.pth`、各自 YAML 配置、事件观察器、技能选择器、事件束目录、语言特征缓存、校验值 | 优先；别人评估需要 |
| HF **dataset** 仓库，例如 `HF用户名/put-block-back-long`，`train/` | 96 条标准专家示范、RGB/深度/其他原格式文件、`low_dim_obs.pkl`、语言、物理事件 trace、训练 manifest | 训练需要 |
| 同一 dataset，`val/` | 独立的 12 条验证示范及其完整目录 | 单回合/开发验证需要 |
| 同一 dataset，`evaluation/` | 75 个重置 fixture、冻结协议、逐回合事件/决策记录、198 段最终录像、评分证据 | 复核论文表格需要 |
| 后续扩展 | 更早的纠错轨迹、基线初始化与历史训练协议 | 从官方权重重训整个历史流程时需要 |
| 不必上传 | 派生 dense cache、replay buffer、编译缓存、`__pycache__`、下载缓存、重复失败调试录像 | 可从原始数据再生成 |
| 单独处理 | CoppeliaSim、官方 SAM2/SAM2Act 等第三方权重 | 链接官方入口与许可；不冒充本项目资产 |

`train96` 在当前机器上有符号链接。不能只压缩链接本身。提供的打包器会跟随链接写入实际 episode 文件，以 12 条完整回合为一个 tar 分片；这些 PNG 已压缩，不再额外 gzip。权重包会把事件束的链接变成实际文件。

完整 Docker 镜像不是这里的必要发布内容；需要共享时可另用镜像仓库或镜像导出。不要把个人认证文件、Xauthority、密钥、token、整个主目录或整个 `/workspace` 上传。

当前实际文件大小预览：模型包约 **1.28 GB**，96 条训练示范约 **7.39 GB**，12 条验证示范约 **0.99 GB**，完整测试记录约 **3.53 GB**（十进制，tar 元数据会增加一些空间）。Github 的精选发布目录约 7.8 MB。这里统计的是筛选后的发布内容，不是整个研究目录。

## 1. 本机准备文件

下列命令在当前服务器宿主机执行。发布目录与原研究目录分开，不修改已有训练结果。

```bash
cd /home/ubuntu/bishe/github-release/MemCountAct
python3 scripts/prepare_hf_release.py \
  --workspace /home/ubuntu/bishe \
  --output /home/ubuntu/bishe/hf-release \
  --part model
```

不加 `--materialize` 只预览大小与文件数。检查后加上该参数生成 `hf-release/model/`。再分别执行 `--part train`、`--part val`、`--part evaluation`；每个部分都先预览，再生成。脚本拒绝覆盖已存在的输出目录。数据包需要额外磁盘空间，先用 `df -h` 检查。模型文件尽量通过硬链接暂存，不额外复制大权重；暂存文件应保持只读，避免编辑硬链接内容影响原件。

每部分都有 `SHA256SUMS`。其中训练是 96 条标准示范，不包含更早用于适配基线的所有纠错轨迹。发布时应保留这个说明。

## 2. 在独立环境登录

不要升级正在训练的 Python 环境来做上传。另建仅用于传输的环境：

```bash
python3 -m venv /home/ubuntu/bishe/hf-transfer-venv
source /home/ubuntu/bishe/hf-transfer-venv/bin/activate
python -m pip install -U huggingface_hub
hf auth login
```

去 Hugging Face 账户设置生成具有目标仓库写权限的 token，在**自己的终端交互输入**。不需要发到聊天或写进代码。Python 辅助脚本会使用本机已登录的凭据。

## 3. 上传

把 `你的HF用户名` 换成自己的 Hugging Face 用户名。模型和数据集是两种不同的仓库类型：

```bash
cd /home/ubuntu/bishe/github-release/MemCountAct
python scripts/upload_hf.py \
  --folder /home/ubuntu/bishe/hf-release/model \
  --repo-id 你的HF用户名/MemCountAct \
  --repo-type model

python scripts/upload_hf.py \
  --folder /home/ubuntu/bishe/hf-release/train \
  --repo-id 你的HF用户名/put-block-back-long \
  --repo-type dataset --path-in-repo train

python scripts/upload_hf.py \
  --folder /home/ubuntu/bishe/hf-release/val \
  --repo-id 你的HF用户名/put-block-back-long \
  --repo-type dataset --path-in-repo val

python scripts/upload_hf.py \
  --folder /home/ubuntu/bishe/hf-release/evaluation \
  --repo-id 你的HF用户名/put-block-back-long \
  --repo-type dataset --path-in-repo evaluation
```

这些命令会实际创建/上传公开仓库；需要私有时添加 `--private`（这不会自动改变已存在仓库的可见性）。只有已经暂存并检查过的目录可以上传。数据集根目录的 Dataset Card 另外上传一次：

```bash
hf upload 你的HF用户名/put-block-back-long \
  docs/HF_DATASET_CARD.md README.md --repo-type dataset
```

大文件上传中断时按当前 Hugging Face Hub 文档重新运行同一上传命令。不要删除远端文件来“重试”。当前官方使用 `upload_folder()` / `hf upload`，详见 [Hub 上传指南](https://huggingface.co/docs/huggingface_hub/guides/upload)。

## 4. 其他人如何恢复

在独立传输环境下载（实际地址以发布后的仓库为准）：

```bash
hf download 你的HF用户名/MemCountAct --local-dir ./downloaded-model
hf download 你的HF用户名/put-block-back-long \
  --repo-type dataset --local-dir ./downloaded-data
```

先在每个包含 `SHA256SUMS` 的目录执行 `sha256sum -c SHA256SUMS`。将模型仓库的 `candidate/` 内容放入 `/workspace/sam2act/sam2act/runs/long_event_skills_20261128_v2_gt/`，`baseline/` 放入对应的 `long_paired_actions_20261127_gt/`。保留完整 `event_bundle/` 结构。

`language_cache.npz` 放入 `/workspace/docker/sam2act/long-event-skills-20261128/`，用于新模块训练时取代大 replay 中的三条语言特征。

在宿主机的 `workdir/sam2act/sam2act/data_memory/` 下解压训练和验证 tar 分片；分片已包含 `train96/` 或 `val/` 顶层目录。将 `manifest96.json` 放入 `workdir/docker/sam2act/long-data96-k123-20261124/`，其路径按容器 `/workspace` 布局记录。

`evaluation.tar` 解压到 `workdir/docker/sam2act/long-event-expansion-20261130/`。其中的 fixtures 仅用于恢复测试初始状态，**不是训练专家示范**。模型和 RLBench demo 使用 PyTorch/Python pickle 格式，加载时应使用自己核验过的发布文件。

最后按 REPRODUCTION.md 先执行一个 K=3 回合。上传完成后再把实际 Hugging Face 链接补到 GitHub README；不要提前填不存在的下载地址。
