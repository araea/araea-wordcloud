# araea-wordcloud

Rust 词云库：把带权重的词语排布为 SVG 或 PNG 词云图片

[![GitHub](https://img.shields.io/badge/GitHub-araea%2Faraea--wordcloud-181717?logo=github&logoColor=white)](https://github.com/araea/araea-wordcloud)
[![crates.io](https://img.shields.io/crates/v/araea-wordcloud?logo=rust&logoColor=white&color=CC342D)](https://crates.io/crates/araea-wordcloud)
[![docs.rs](https://img.shields.io/docsrs/araea-wordcloud?logo=docs.rs&logoColor=white)](https://docs.rs/araea-wordcloud)

## 安装

```toml
[dependencies]
araea-wordcloud = "0.1.14"
```

## 快速使用

```rust
use araea_wordcloud::generate;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let words = [("Rust", 100.0), ("Code", 60.0), ("Safe", 30.0)];
    let cloud = generate(&words)?;
    std::fs::write("output.svg", cloud.to_svg())?;
    std::fs::write("output.png", cloud.to_png(2.0)?)?;
    Ok(())
}
```

`generate(&[(&str, f32)])` 接收词语与权重，返回 `WordCloud`。需要尺寸、配色、字体、蒙版、字号、角度、竖排或固定随机种子时用 `WordCloudBuilder`，完整方法与类型见 [API 参考](docs/API.md)。

## 限制 / 风险

空词与权重不大于 0 的词会被忽略；没有有效词时 `build` / `generate` 返回 `Error::Input`。放不进画布的词跳过，不报错。

内置字体为 HarmonyOS Sans SC Bold，覆盖中文与拉丁字符，其他文字用 `font` 替换。蒙版中接近白色（RGB 之和不小于 750）或 alpha 小于 128 的区域不可放置。未设 `seed` 时布局随机。

## 链接

- [API 参考](docs/API.md)
- [crates.io](https://crates.io/crates/araea-wordcloud)
- [docs.rs 文档](https://docs.rs/araea-wordcloud)
- [MIT](LICENSE-MIT) / [Apache-2.0](LICENSE-APACHE)
