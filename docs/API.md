# API 参考

`generate(&[(&str, f32)])` 是最简入口，接收词语与权重，返回 `WordCloud`。需要更多控制时用 `WordCloudBuilder`；`WordInput::new(text, weight)` 构造单个词，权重小于 0 会被夹为 0。

| `WordCloudBuilder` 方法 | 作用 |
| --- | --- |
| `size(width, height)` | 画布尺寸，各不小于 100，默认 800×600 |
| `background(color)` | 背景色，默认随配色方案 |
| `color_scheme(ColorScheme)` | 套用预设配色与背景 |
| `colors(iter)` | 自定义颜色列表 |
| `font(Vec<u8>)` | 传入字体字节替换内置字体 |
| `mask(Vec<u8>)` | 传入 SVG / PNG / JPEG 蒙版字节 |
| `mask_preset(MaskShape)` | 使用内置形状蒙版 |
| `padding(u32)` | 词间距，默认 5 |
| `font_size_range(min, max)` | 字号范围，min 不小于 4，默认 10–100 |
| `angles(Vec<f32>)` | 可选旋转角度，默认 `[0.0]` |
| `seed(u64)` | 固定随机种子以复现布局 |
| `vertical_writing(bool)` | 竖排正写：±90° 的方块字词，字保持正、自上而下成列；默认关 |
| `trim(bool)` | 裁到内容边界，默认关 |
| `trim_margin(u32)` | 裁切后的留白像素，默认 0 |
| `build(&[WordInput])` | 生成 `WordCloud` |

- `ColorScheme`：`Default`、`Contrasting1`、`Blue`、`Green`、`Cold1`、`Black`、`White`
- `MaskShape`：`Circle`、`Cloud`、`Heart`、`Skull`、`Star`、`Triangle`
- `WordCloud`：字段 `width`、`height`、`background`、`words`（`Vec<PlacedWord>`）、`viewport`（`Bounds`）；方法 `to_svg() -> String`、`to_png(scale: f32) -> Result<Vec<u8>, Error>`、`content_bounds() -> Option<Bounds>`

布局基于像素掩码与阿基米德螺线，词按权重从大到小排列。

## 竖排规则

`vertical_writing` 只作用于角度为 ±90° 且整词都是汉字、假名、谚文或全角字母数字的词。含拉丁字母、数字、标点的词，以及含片假名长音符「ー」的词，仍按 `angles` 旋转。竖排词的每个字由库自己定位，与横排用同一套碰撞与间距规则，SVG 里不依赖 `writing-mode`。
