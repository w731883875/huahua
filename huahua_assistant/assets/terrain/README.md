# S8 棋盘地块素材

来源与现有 `paint_frames` 一致：本地已解出的 S8 官方 `Gameplay/Atlas/Atlas_Atlas`（4096×4096 RGBA）。以下坐标直接读取对应 `PaperSprite` 的 `BakedSourceUV` / `BakedSourceDimension`，不是截图抠图。

| 文件 | 官方 Sprite 名（省略 `UI_S8Gameplay_Img_` 和 `_Sprite`） | x, y, w, h |
|---|---|---|
| blank_base.png | Paper_Snowfield | 3015, 1422, 184, 184 |
| blank_brush.png | Paper_Snowfield_Brush | 579, 2326, 146, 131 |
| void.png | Paper_Blackhole | 1636, 1856, 184, 184 |
| blocked_ice.png | Paper_Snowfield_Icepillar02 | 1427, 3874, 188, 188 |
| faded.png | Paper_Snowfield_Ruined | 3387, 1422, 184, 184 |
| initial_pending.png | Paper_Quest | 2804, 111, 84, 84 |
| initial_completed.png | Paper_Quest02 | 1, 3999, 84, 84 |

空白格由纸面与居中画笔合成；画笔宽度约为格宽 60%，参照 `jietu/扩散后选择前.png`。虚空使用漩涡，阻挡使用完整冰块素材。随格子尺寸等比缩放，格子上不额外叠“空白/虚空/阻挡”文字，具体状态在棋盘下方显示。

初始颜料左上角使用游戏原版感叹号，目标未完成为黄色（Paper_Quest），完成后为白色（Paper_Quest02）。
