# 微迹 MicroTrace

**小动作，也有大证据。**

微迹是一个运行在松果 CAM（MaixCAM2）上的 AI 测谎演示项目。它结合板端人脸关键点测量与 MiniCPM-V 4.7 视觉分析，把眨眼、视线、眉嘴变化，以及挠头、摸鼻子、身体后仰等微动作，转换为可解释的分数和四档指针结果。

> 本项目用于 AI 硬件与视觉分析演示。分数来自可配置的演示规则，不代表对真实谎言的事实判定。

![微迹界面](docs/images/dashboard.jpg)

## 核心功能

- **100 项微动作库**：MiniCPM-V 返回实际观察到的动作，界面按置信度展示最多三项，并保留可见依据。
- **板端实时测量**：YOLOv8n 人脸检测与 478 点人脸关键点，测量睁眼、张嘴、视线、眉嘴和头部运动。
- **完整画面分析**：除面部表情外，也观察手部、躯干和腿部动作。
- **四档仪表**：确认诚实、疑似诚实、疑似说谎、确认说谎，支持连续指针动画。
- **可解释判定**：显示动作名称、独立置信度、实时测量值和最终指数。
- **异步视觉分析**：保留当前有效结果，避免网络请求期间清空动作和评分。
- **兼容模型输出**：处理缺失置信度、百分比、数组/字符串混用、尾随逗号和嵌套辅助字段。

## 系统组成

```text
摄像头
  ├─ YOLOv8n + 478 点人脸关键点
  │    └─ 眨眼、眉嘴、视线、头部和个人参考数据
  │
  └─ 连续关键帧 → MiniCPM-V-4.7-1B
       ├─ 微动作、可见依据、独立置信度
       └─ 综合视觉评分（可能为空）

本地异常分 + 微动作证据分 + V4.7 综合视觉评分
                    ↓
          四档指数与连续指针仪表
```

当前版本只使用视觉输入，不启用麦克风、语音识别或说话人分离。

## 判定规则

### 有效动作

动作需要属于 `lie_detector/actions.py` 中的 100 项动作库，且置信度不低于 **50%**。自相矛盾的观察描述会被过滤。

```text
动作证据分 = 100 × 有效动作平均置信度 × 有效动作数 ÷ 3
```

### 综合视觉评分存在时

```text
最终指数 = 0.60 × V4.7综合视觉评分
         + 0.25 × 动作证据分
         + 0.15 × 本地面部异常分
```

### 综合视觉评分缺失时

```text
最终指数 = 动作证据分 + 0.15 × 本地面部异常分
```

### 两个动作的优先规则

只要识别出 **两个及以上有效动作**，且每个动作的置信度都达到 **50%**，最终指数至少为 **75 分**，进入“确认说谎”区间。

| 指数 | 显示结果 |
| --- | --- |
| 0–24 | 确认诚实 |
| 25–49 | 疑似诚实 |
| 50–74 | 疑似说谎 |
| 75–100 | 确认说谎 |

人脸质量或采样帧率不足时显示“无法判定”。这些阈值是演示规则，可通过 `main.py` 和 `lie_detector/scoring.py` 调整。

## 硬件与运行环境

- 松果 CAM（MaixCAM2）及兼容的 MaixPy 环境。
- 摄像头和 640×480 显示界面。
- `/root/models/yolov8n_face.mud`
- `/root/models/face_landmarks.mud`
- `/maixapp/share/font/SourceHanSansCN-Regular.otf`
- 可访问 `api.modelbest.cn` 的网络，以及 MAP API Key。

模型文件与字体属于板端运行资源，不包含在本仓库中。相关硬件文档可参考 [pineacam-docs](https://github.com/TheNight-Watch/pineacam-docs)。

## 部署

### 1. 获取源码

```bash
git clone https://github.com/emwstudio/microtrace.git
```

### 2. 配置模型 API Key

不要把真实 Key 提交到 Git。可选择以下任一方式：

**环境变量：**

```bash
export MODELBEST_API_KEY="YOUR_MODELBEST_API_KEY"
```

**板端私有配置文件：**

```json
{
  "api_key": "YOUR_MODELBEST_API_KEY"
}
```

保存为 `/root/.config/lie_detector/config.json`，并将权限设为 `600`。

### 3. 复制到开发板

将项目内容复制到 `/maixapp/apps/lie_detector/`，保持 `main.py` 与 `lie_detector/` 的相对目录结构。

```bash
scp -O -r main.py lie_detector app.yaml icon.png root@<BOARD_IP>:/maixapp/apps/lie_detector/
```

如系统提供密码登录，请使用自己的板端账号和网络地址。

### 4. 启动

刷新应用列表：

```bash
ssh root@<BOARD_IP> "python3 /maixapp/apps/gen_app_info.py"
```

在板端首页打开“微迹测谎仪”，也可以直接运行：

```bash
ssh root@<BOARD_IP> "cd /maixapp/apps/lie_detector && python3 main.py"
```

启动 launcher 的板子，直接通过 SSH 运行前请先停止 launcher，避免显示资源争用。

## 代码结构

```text
main.py                     应用入口、请求调度、评分与状态同步
app.yaml                    板端应用信息
lie_detector/
  actions.py                100 项微动作库
  vision.py                 摄像头、人脸检测与关键点采集
  features.py               眼部、眉嘴、视线和头部特征
  baseline.py               即时个人参考与观察窗口
  scoring.py                有效动作筛选、评分和四档映射
  minicpm_v.py              V4.7 请求、异步队列与响应解析
  review_buffer.py          有界关键帧缓存
  ui.py                     四象限界面和连续指针动画
  config.py                 模型、摄像头与字体路径
  audio.py                  历史共享数据类型，当前不启用音频采集
docs/images/dashboard.jpg   界面预览
LICENSE                     MIT 许可证
```

## 实测参考

在当前的板端和网络环境中，曾测得：

- 视觉主循环约 **30 FPS**，界面刷新约 **15 FPS**。
- V4.7 每次三张关键帧的请求平均约 **1.85 秒**，实测范围约 **1.77–1.99 秒**。

延迟会随网络、画面内容、模型负载和板端性能变化。

## 使用建议与限制

- 让被测者的正脸、上半身和双手清晰进入画面。
- 当前以单个人脸为主要分析对象，多人场景不做身份追踪。
- V4.7 依赖网络，实际输出会受光照、遮挡、分辨率和动作清晰度影响。
- 分数和规则用于演示，尚未经过带真值标签的受试者研究验证，不应用于司法、招聘、医疗或其他高风险决策。

## 许可证

本项目采用 [MIT License](LICENSE)。欢迎复制、修改和二次开发，并保留原始许可声明。
