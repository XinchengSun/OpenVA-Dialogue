# OpenVA 120 秒聆听复现

这套入口对应 2026-12-06 的双权重推理链路。单张参考图先超分，连续回放对方的音频，由 OpenVA 实时引擎生成聆听动作，再用 HD LIA 渲染。已归档的原跑次输出为 **120 秒、3,000 帧、512×512、25 fps**，带对方的输入音轨。

## 两份微调权重

| 权重 | 作用 | 获取方式 |
| --- | --- | --- |
| Listener 原 1500 步 `step_001500.pt` | rank 8、12,288 参数，只改对方音频投影 `audio_other_proj`，只在 `USER_SPEAKING` 启用 | [GitHub 原 checkpoint 与适配说明](../step1500/README.md) |
| HD LIA 121600 步 `lia121600.pt` | 用 `enhanced` checkpoint 的 `generator` 覆盖 LIA `face_generator`，严格加载 227 项。参考图编码、姿态编码和 flow estimator 沿用 DyStream 原 LIA | 由项目维护者通过已授权的项目存储提供原文件。文件 894,046,759 字节，完整 SHA-256 见 [原跑次清单](reference-20261206.json) |

HD LIA 文件基于原 LIA 权重。该仓库的[模型发布说明](../../../docs/weights.md)记录了原 DyStream 权重的再分发限制，公开仓库提供加载代码和校验值。公开演示视频仅供观看。同事在已有模型权限的环境内可把 `--lia-checkpoint` 指向项目存储中的文件。原始人像与对话音频从有权限的本地输入传入。

## 环境及底座

原跑次为 Linux、Python 3.12.3、单张 RTX 4090，PyTorch `2.7.0a0+ecf3bae40a.nv25.2`，torchvision `0.22.0a0`。关键依赖版本见 [requirements-reference.txt](requirements-reference.txt)。在已准备的 CUDA PyTorch 环境里安装这些 Python 依赖，需要系统有 `ffmpeg`（含 `libx264` 和 AAC），并为 MediaPipe / OpenCV 提供系统库（Ubuntu 包 `libgl1` 和 `libglib2.0-0` 或发行版对应的包）。原跑次使用 FFmpeg 7.0.2-static。使用其他 CUDA 或编码器版本时，通过输出回执核对差异。

```bash
python -m pip install -r research/listener/replay120/requirements-reference.txt
```

用仓库的上游资源安装脚本准备三项底座。命令按已验证的直连或获授权的下载线路运行。安装脚本的目标目录也就是推理时的 `--runtime`。

```bash
python scripts/setup_weights.py --root /path/to/OpenVA-Dialogue \
  --model dystream-motion --model dystream-lia-renderer \
  --model wav2vec2-base-960h download
```

|`--runtime` 下的路径|来源|
|---|---|
|`checkpoints/last.ckpt`|[DyStream 固定修订](https://huggingface.co/robinwitch/DyStream/tree/9ad5b1d3b0ef7aece4b9855d972c1f819f04dfbb)，运行时折叠 EMA|
|`tools/pretrained_model/epoch=0-step=312000.ckpt`|同一 DyStream 修订的原版 LIA|
|`tools/hf_models/wav2vec2-base-960h/`|[Wav2Vec2 固定修订](https://huggingface.co/facebook/wav2vec2-base-960h/tree/22aad52d435eb6dbaf354bdad9b0da84ce7d6156)，模型和处理器配置|
|`tools/visualization_0416/utils/face_landmarker.task`|随仓库提供的 MediaPipe 模型|

在 `--torch-home`（默认沿用 `TORCH_HOME` 或用户缓存）下放置 `hub/checkpoints/vgg16-397923af.pth`，从 [TorchVision 官方 VGG16 权重](https://download.pytorch.org/models/vgg16-397923af.pth) 获取。原 LIA 加载时会初始化 LPIPS 并读取该文件。

另准备官方 [Real-ESRGAN x2plus](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth) 文件。上表及两份微调权重都做 SHA-256 校验。推理设置 Hugging Face 离线模式，直接复用已准备的权重。此流程无需加载 TTS、VAD 或浏览器服务。

## 一键运行

从 GitHub checkout 根目录运行，路径可以指向任意有权限的本地文件。GPU 通过 `CUDA_VISIBLE_DEVICES` 选择。输出目录应是新目录。

```bash
CUDA_VISIBLE_DEVICES=0 python research/listener/replay120/replay.py \
  --runtime /path/to/OpenVA-Dialogue \
  --torch-home /path/to/cache/torch \
  --portrait /path/to/portrait.png \
  --audio /path/to/dialogue.wav \
  --sr-checkpoint /path/to/RealESRGAN_x2plus.pth \
  --lia-checkpoint /path/to/lia121600.pt \
  --out /path/to/results/listener120
```

默认取前 120 秒。音频不足时直接报错，可传 `--seconds 4` 做短测。非 16 kHz 单声道 PCM16 音频先用 FFmpeg 转换。加 `--check` 可在启动 CUDA 前验证模型文件、配套文件和输入指纹。切换人像或音频即可用同一套推理设置生成新结果。

**重放同一条视频**需要原始人像、原始 126 秒 WAV 或已截取的 120 秒 WAV，以及当班部署的 OpenVA 运行时。把 `--runtime` 指到该快照并加 `--reference`。该模式检查当班的关键源码和输入文件摘要，并在输出回执中逐项报告与原跑次的比对。GitHub 的基础引擎也提供同一类离线流式回放入口，内部部署与公开引擎是不同源码快照。若要逐文件验证原跑次，使用清单中匹配的内部快照。对照位级输出时，CUDA 内核、编码器版本和运行配置也会影响结果。

## 帧、音频与开场

1. **参考图。** 原输入为 1062×1040。RGB 双倍超分至 2124×2080，使用 192 像素分块、32 像素边界、FP16 推理。调用 OpenVA `app.process_image` 得到 512×512 人脸裁剪、遮罩、512 维动作 anchor 及 LIA appearance 特征。
2. **流式回放。** 在同一个进程的 `motion_worker` 队列送入 200 ms 一包的音频，16 kHz 单声道，每包 3,200 个样本。自己通道全程静音，对方通道承载连续音频。前置 50 帧等价静音为 `IDLE_NO_USER`，随后为 `USER_SPEAKING`，最后加 10 帧等价静音用于收尾。原引擎的条件窗口为 96 帧，历史上下文为 94 帧（内部音频前缀 3.760 秒）。整段继承上一帧的自回归状态。设置 1 步去噪、3 帧特征延迟、独立噪声种子 44，关闭动作控制器与额外的点头、眨眼控制。
3. **渲染与封装。** 从生成动作数组截取 `[50:3050]`，以 5 帧为一批传入原 FP32 逐帧渲染路径。加载原 LIA 底座和 121600 步 generator。输出 H.264 / YUV420p + 单声道 AAC，成片音轨从原音频第 0 秒开始。编码后完成全文件解码、帧数、分辨率和帧率检查，通过后才写出结果目录。这个入口用文件回放实时引擎，音频与动作规则保持流式，耗时由 GPU 决定。
4. **开场对照。** 默认 `--start original` 保留原版。第一帧使用索引 50 的预测动作，原成片出现了闭眼和轻微抬头。可加 `--start anchor`，以参考图动作潜变量开场，使用 `w(t) = 3t² − 2t³` 将参考姿态平滑过渡到同一条预测动作，21 帧覆盖 0 至 0.8 秒。过渡只用于渲染，音轨、时长和自回归预测照常，0.8 秒时已完全接回原动作。第一帧仍经过 LIA 渲染。同一输入前 4 秒的 GPU 对照中，两版均通过全解码。按 8 位 RGB 像素均绝对差，原版首帧与参考裁剪相差 15.399，锚点版相差 2.565。

## 结果与核验

| 文件 | 内容 |
| --- | --- |
| `listener.mp4` | 通过全解码与帧数验收的成片 |
| `portrait-x2.png`、`reference-crop.png`、`reference-mask.png` | 超分图、参考裁剪、遮罩，方便逐项定位首帧差异 |
| `listener-input.wav`、`anchor.npy`、`appearance.npy`、`motion.npy` | 实际输入和中间结果 |
| `receipt.json` | 输入、权重与输出 SHA-256、源码指纹、模式统计、种子、帧切片、GPU 峰值及与原版的校验结果 |

在原启智运行时，用 GitHub 上的入口从原图和 120 秒 WAV 全流程复跑。超分图、参考裁剪、输入音频、逐帧噪声、3,056 帧动作和 3,000 帧 MP4 均匹配原跑次。MP4 通过音视频完整解码，并用 `cmp` 验证逐字节一致。

[原跑次指纹](reference-20261206.json) · [GitHub 版本实际复跑的验收记录](validation-20261206.json)
