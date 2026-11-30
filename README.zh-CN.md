# MemCountAct 中文说明

[English README](README.md) · [安装说明](docs/INSTALL.md) · [复现说明](docs/REPRODUCTION.md) · [Hugging Face 上传说明](docs/HUGGINGFACE.md)

**MemCountAct = Memory + Counting + Action：让机器人记住原位置、累计真实完成的操作次数，再选择下一步动作。**

这是基于 SAM2Act+ 的本科毕设研究项目，当前聚焦自定义任务 `put_block_back_long`：将方块搬到中央，按语言要求完成 1、2 或 3 次“按下—释放”，再将方块放回原区域。多按会失败，一直按住不会重复计数。

## 看效果

[![K=3 执行预览](assets/figures/k3-preview.gif)](assets/videos/countact-k3.mp4)

[三次按压成功视频](assets/videos/countact-k3.mp4) · [同一初始状态的适配基线失败视频](assets/videos/baseline-k3.mp4) · [中途暂停](assets/videos/countact-k3-pause.mp4) · [降低速度](assets/videos/countact-k3-slow.mp4)

动图是片段预览，点击可看完整回合。视频中的真实次数仅用于评分与展示，不会作为模型输入。视频展示两个视角；实际输入使用原有四路 RGB-D 相机。[计数对照图](assets/figures/example-k3-counts.png)。

## 与原模型有什么不同

保留 SAM2Act+ 的空间记忆来帮助回忆方块原位置，新增视觉事件识别和技能分支：

1. CNN–GRU 观察四路 RGB-D，预测按钮当前是否按下。
2. 防抖逻辑确认一次完整“释放→按下→释放”，整数计数器加一。
3. 小型网络结合预测次数、指令目标次数、剩余次数等，选择搬运、再按一次或归位。
4. 专门的粗、细位置解码器产生搬运、按下、接近/释放和归位动作。

**哪些是学习的：**视觉按钮状态、上层技能选择、机器人动作位置。**哪些是人为设计的：**整数累加、按钮技能内部的接近—按下—释放顺序、夹爪打开约束及防抖。不能把它介绍成“模型完全自行学会了算术”，也不能说完全没有控制规则。

空间记忆读取容量为 24 个决策时刻，不是视频的 24 帧。训练保留原有真实目标热图写入，评估使用原预测写入；事件计数状态独立保存，没有将预测计数写进 SAM2 记忆。

## 最新结果

使用训练后新生成的 75 个成对初始状态，每个 K 各 25 个，固定模型后进行对比：

| 目标次数 | 项目适配基线 | MemCountAct |
|---|---:|---:|
| K=1 | 25/25 | 25/25 |
| K=2 | 11/25 | 25/25 |
| K=3 | 6/25 | 25/25 |
| 合计 | 42/75（56%） | 75/75（100%） |

另在其中 12 个初始状态上检查暂停与减速，两种条件下基线均为 6/12，新方法均为 12/12。总计 198 个机器人回合；暂停和减速复用初始状态，不能当作新增的 24 个独立场景。

**结论边界：**基线是此前在本任务上适配、补训过的模型，并非直接使用官方原始权重。当前证据仅覆盖这一个任务、四个原区域与采样按钮位置；尚未验证 K>3、真实机械臂、新场景或强遮挡，也未通过消融区分每个新增模块的独立贡献。75/75 不代表之后必然不会失败。

## 如何使用

本仓库只发布关键代码、配置、结果和四段视频。原仓库通过固定版本下载，再应用补丁和新增文件，避免把整个本地工作目录上传。

```bash
git clone https://github.com/xuan-shen-a/MemCountAct.git
cd MemCountAct
python3 scripts/bootstrap_upstream.py --workspace ./workdir
```

随后按 [安装说明](docs/INSTALL.md) 配置 Python 3.10、CUDA 11.8、PyTorch 2.5.1+cu118 和 CoppeliaSim 4.1，挂载生成的 `workdir` 到容器 `/workspace`。这里保留 `sam2act` 包名和目录名，是为了兼容上游代码，并不影响项目展示名。

权重、96 条标准训练示范、12 条验证示范、75 个测试重置文件和完整录像应放到 Hugging Face。**目前尚未上传**，目录准备、上传命令和恢复方法见 [详细说明](docs/HUGGINGFACE.md)。不能仅下载本 GitHub 仓库就直接完成评估。

新模块训练使用 96 条标准示范；起始适配基线还包含此前的任务训练和纠错监督。复现新模块训练与从官方权重重新走完所有历史补训，是两个不同范围，详见 [复现说明](docs/REPRODUCTION.md)。

## 致谢

本工作基于 SAM2Act+、RVT/RVT-2、SAM 2、RLBench、PyRep、PerAct、YARR 和 Point Renderer。原作者贡献、代码署名和相关许可应保留，详见 [第三方声明](THIRD_PARTY_NOTICES.md)。本项目不是上述团队的官方发布。
