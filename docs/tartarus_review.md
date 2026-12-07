# TartarusSolver 对本项目的启发

审阅日期：2026-12-07。项目：[glcoder/TartarusSolver](https://github.com/glcoder/TartarusSolver)，MIT 许可。已阅读布局、识别、日志、扫描调度、规则状态、规则测试、训练脚本与 UI 监测源码。它服务于 S16 塔塔罗斯监狱，本项目是 S8 画中雪原；玩法规则、图标网络、奖励目标不能直接互换。本次借鉴设计思路，未复制其代码、引入其模型或执行其上报程序。

## 优先借鉴

| 设计与源码 | 对本项目的意义 | 实施建议 |
|---|---|---|
| [ScreenLayout.cs](https://github.com/glcoder/TartarusSolver/blob/main/src/Tartarus.Vision/ScreenLayout.cs)：1600×900 参考画布，按窗口边缘/中心设置锚点，以 `min(W,H×16/9)/1600` 缩放 | 用户提出的“界面比例固定”适合做初始定位，但不同区域可能使用不同锚点，不能简单拿窗口宽高分别拉伸 | 本项目继续用实测网格核验，按棋盘锚点定位卡片与背包；收集不同长宽比样本后再拟合自己的布局参数 |
| [LayoutScanner.cs](https://github.com/glcoder/TartarusSolver/blob/main/src/Tartarus.Vision/LayoutScanner.cs)：缩放后尝试旧尺度、日志尺度和候选尺度，并用当前画面验证 | 游戏可能暂时保留旧画布比例；窗口尺寸改变不代表内容已经按新尺寸绘制 | 记录窗口几何版本，旧帧失效；让内容检测修正比例。不能直接套它的常数或假定 S8 日志也提供相同尺度字段 |
| [GameLog.cs](https://github.com/glcoder/TartarusSolver/blob/main/src/Tartarus.Vision/GameLog.cs)：日志提供阶段、确认及结束；视觉补棋盘内容 | 日志能证明发生过确认，但不能从一个 click 事件凭空得知所选效果 ID | 本次在 Into 时立即建会话开始卡片采集；用选中证据、确认日志和阶段变化共同确认 |
| [ControlWindow.xaml.cs](https://github.com/glcoder/TartarusSolver/blob/main/src/Tartarus.App/ControlWindow.xaml.cs)：尺寸不符时隐藏旧识别；日志唤醒，变化后短时快扫，离开棋盘降频 | 不应为了等整张棋盘稳定而错过短暂卡片或最后一格 | 本次优先检测已有棋盘旁的卡片边框，窗口变化清定位缓存；终局保留连续性可信的满盘候选 |
| [cellnet.py](https://github.com/glcoder/TartarusSolver/blob/main/tools/train/cellnet.py)：图像样本、分头分类、按帧划分训练/验证、列出错误 | 达到“99% 后只存 ID”需要独立测量；同一画面的近似裁图混入训练/验证会虚高 | 下一步建立按局、窗口尺寸划分的固定验证集，分别测候选卡识别、选中框、确认归属、最终 ID；达标的是整条记录链路 |
| [GameState.cs](https://github.com/glcoder/TartarusSolver/blob/main/src/Tartarus.Rules/GameState.cs) 与 [规则测试](https://github.com/glcoder/TartarusSolver/tree/main/tests/Tartarus.Rules.Tests)：随机源属于状态，按种子验证行为 | 规则差异要能稳定重现，否则每次随机变化很难判断是否修好 | 本次创造模式保存随机数状态、操作前后完整状态和逐格差异，支持撤销、复现与实机备注 |

## 可以后做

- [ScanService.cs](https://github.com/glcoder/TartarusSolver/blob/main/src/Tartarus.App/ScanService.cs) 将识别放到专用线程；[UiWatchdog.cs](https://github.com/glcoder/TartarusSolver/blob/main/src/Tartarus.App/UiWatchdog.cs) 监测 UI 卡顿。我们的下一优先级应是本地记录采集间隔、各阶段耗时和丢帧原因，必要时把重识别移至进程，降低 Python 线程争用。参考其异常证据整理思路，但不需要自动上传截图或日志。
- [HintService.cs](https://github.com/glcoder/TartarusSolver/blob/main/src/Tartarus.App/HintService.cs) 使用后台 Monte Carlo 求解。等本项目真实高分记录和规则核验可靠后，再考虑多分支随机推演；现在先完成记录闭环。

## 与用户目标的关系

未来学习高分局应学习“在什么局面下，哪类效果和落点更有价值”，而非照抄固定动作。评估可围绕：能否完成目标及升级多少对象、能否增加 7 级宝箱/高价值颜料、占用了哪些关键空格及后续空间。创造模式先帮助验证这些指标依赖的规则；独立样本评测再解决识别可靠性；最后才适合做策略推荐。

“仅保存 ID”应由独立标注样本统计决定，不以修复了几个失败案例当成 99%。本次维持现有证据留存及容量限制，未关闭核对图片。
