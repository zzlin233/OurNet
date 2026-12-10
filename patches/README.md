# DIFT 的 H200 / SDPA 适配

此目录保存复现所用外部依赖的补丁。`dift-sdpa.patch` 从已有服务器代码生成，保留其使用 PyTorch SDPA 的实现。

## 上游版本

- 仓库：<https://github.com/Tsingularity/dift>
- 基准提交：`9421eb2034396c5b66f1aff37f03e540c264e52f`
- 修改文件：`src/models/dift_sd.py`
- 补丁：`dift-sdpa.patch`

补丁导入 `AttnProcessor2_0`，移除初始化中的 attention slicing 和 xformers 启用调用，显式为 U-Net 设置 SDPA 处理器。它不改变模型权重、特征层、噪声时间步或噪声集成次数。PyTorch SDPA 的具体执行后端仍由运行环境决定。

## 在新克隆中还原

在 OurNet 仓库根目录执行以下命令；已有 DIFT 工作目录应先检查其修改，不要直接覆盖：

```bash
git clone --config core.autocrlf=false https://github.com/Tsingularity/dift.git dift
git -C dift checkout 9421eb2034396c5b66f1aff37f03e540c264e52f
git -C dift apply --check ../patches/dift-sdpa.patch
git -C dift apply ../patches/dift-sdpa.patch
```

如果已有目录已经应用补丁，可检查其状态，而不重复应用：

```bash
git -C dift apply --reverse --check ../patches/dift-sdpa.patch
```

运行入口仍为 `dift/extract_dift.py`；它导入 `src.models.dift_sd.SDFeaturizer`，不使用根目录的 `sd_featurizer_spair.py`。

## 版本管理范围

OurNet 主仓库跟踪补丁及上游版本记录，`dift/` 作为外部工作目录忽略。数据、模型权重、特征缓存和运行输出保留在各机器上，不提交 Git。以后更换 DIFT 上游提交或修改该依赖时，应同步更新本目录的版本与补丁。
