/*!
 * Araea WordCloud Library
 *
 * 一个纯 Rust 实现的词云可视化库。
 */

use fontdue::{Font, FontSettings};
use image::GenericImageView;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::sync::Arc;
use thiserror::Error;
use tiny_skia::{Pixmap, Transform};

// =============================================================================
// Error Types
// =============================================================================

#[derive(Debug, Error)]
pub enum Error {
    #[error("Font error: {0}")]
    Font(String),
    #[error("Image error: {0}")]
    Image(String),
    #[error("SVG error: {0}")]
    Svg(String),
    #[error("Render error: {0}")]
    Render(String),
    #[error("Invalid input: {0}")]
    Input(String),
}

// =============================================================================
// Public Data Types
// =============================================================================

/// 单词输入项
#[derive(Debug, Clone)]
pub struct WordInput {
    pub text: String,
    pub weight: f32,
}

impl WordInput {
    pub fn new(text: impl Into<String>, weight: f32) -> Self {
        Self {
            text: text.into(),
            weight: weight.max(0.0),
        }
    }
}

/// 画布上的像素矩形：左上角 `(x, y)` 与宽高。
///
/// 词是绕着画布中心摆的，词少时四周会空出一大圈背景。`Bounds` 描述一个词（或整朵
/// 云）实际占到的范围，`WordCloudBuilder::trim` 据此决定成图大小。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bounds {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl Bounds {
    /// 右边界（不含）。
    pub fn right(&self) -> u32 {
        self.x + self.width
    }

    /// 下边界（不含）。
    pub fn bottom(&self) -> u32 {
        self.y + self.height
    }

    /// 由左上角与宽高构造，并夹回画布之内。
    fn clipped(x: i32, y: i32, width: u32, height: u32, canvas_w: u32, canvas_h: u32) -> Self {
        let x0 = x.clamp(0, canvas_w as i32) as u32;
        let y0 = y.clamp(0, canvas_h as i32) as u32;
        let x1 = (x + width as i32).clamp(0, canvas_w as i32) as u32;
        let y1 = (y + height as i32).clamp(0, canvas_h as i32) as u32;
        Self {
            x: x0,
            y: y0,
            width: x1.saturating_sub(x0),
            height: y1.saturating_sub(y0),
        }
    }

    /// 两个矩形的最小外接矩形。
    fn union(self, other: Self) -> Self {
        let x = self.x.min(other.x);
        let y = self.y.min(other.y);
        let right = self.right().max(other.right());
        let bottom = self.bottom().max(other.bottom());
        Self {
            x,
            y,
            width: right - x,
            height: bottom - y,
        }
    }

    /// 四边各留 `margin`，再夹回 `canvas_w × canvas_h` 之内。
    fn expand_within(self, margin: u32, canvas_w: u32, canvas_h: u32) -> Self {
        let x = self.x.saturating_sub(margin);
        let y = self.y.saturating_sub(margin);
        let right = self.right().saturating_add(margin).min(canvas_w);
        let bottom = self.bottom().saturating_add(margin).min(canvas_h);
        Self {
            x,
            y,
            width: right.saturating_sub(x),
            height: bottom.saturating_sub(y),
        }
    }
}

/// 已布局的单词
#[derive(Debug, Clone)]
pub struct PlacedWord {
    pub text: String,
    pub font_size: f32,
    pub x: f32,
    pub y: f32,
    pub rotation: f32,
    pub color: String,
    /// 是否为竖排正写：字保持正的，自上而下一字一格。此时 `rotation` 为 0，
    /// `to_svg` 按每个字的格子逐字落点。
    pub is_vertical: bool,
    /// 该词在画布上占到的范围（含碰撞用的 padding）
    pub bounds: Bounds,
}

/// 预设配色方案
#[derive(Debug, Clone, Copy, Default)]
pub enum ColorScheme {
    #[default]
    Default,
    Contrasting1,
    Blue,
    Green,
    Cold1,
    Black,
    White,
}

impl ColorScheme {
    pub fn colors(&self) -> Vec<&'static str> {
        match self {
            ColorScheme::Default => vec!["#0b100c", "#bb0119", "#c7804b", "#bca692", "#1c4e17"],
            ColorScheme::Contrasting1 => {
                vec!["#e76f3d", "#feab6b", "#f3e9e7", "#9bcfe0", "#00a7c7"]
            }
            ColorScheme::Blue => vec!["#264653", "#2a9d8f", "#e9c46a", "#f4a261", "#e76f51"],
            ColorScheme::Green => vec!["#386641", "#6a994e", "#a7c957", "#f2e8cf", "#bc4749"],
            ColorScheme::Cold1 => vec!["#252b31", "#5e6668", "#c1c8c7", "#f6fafb", "#d49c6b"],
            ColorScheme::Black => vec!["#000000"],
            ColorScheme::White => vec!["#ffffff"],
        }
    }

    pub fn background_color(&self) -> &'static str {
        match self {
            ColorScheme::Default => "#ffffff",
            ColorScheme::Contrasting1 => "#000000",
            ColorScheme::Blue => "#ffffff",
            ColorScheme::Green => "#ffffff",
            ColorScheme::Cold1 => "#000000",
            ColorScheme::Black => "#ffffff",
            ColorScheme::White => "#000000",
        }
    }
}

// =============================================================================
// Preset Masks
// =============================================================================

/// 内置蒙版形状
#[derive(Debug, Clone, Copy, Default)]
pub enum MaskShape {
    #[default]
    Circle,
    Cloud,
    Heart,
    Skull,
    Star,
    Triangle,
}

impl MaskShape {
    /// 获取蒙版的 SVG 字节数据
    pub fn bytes(&self) -> &'static [u8] {
        match self {
            MaskShape::Circle => include_bytes!("../assets/circle.svg"),
            MaskShape::Cloud => include_bytes!("../assets/cloud.svg"),
            MaskShape::Heart => include_bytes!("../assets/heart.svg"),
            MaskShape::Skull => include_bytes!("../assets/skull.svg"),
            MaskShape::Star => include_bytes!("../assets/star.svg"),
            MaskShape::Triangle => include_bytes!("../assets/triangle.svg"),
        }
    }
}

// =============================================================================
// Font Info
// =============================================================================

struct FontInfo {
    data: Vec<u8>,
    family_name: String,
}

fn extract_font_family_name(font_data: &[u8]) -> Option<String> {
    let mut db = usvg::fontdb::Database::new();
    db.load_font_source(usvg::fontdb::Source::Binary(Arc::new(font_data.to_vec())));
    for face in db.faces() {
        if let Some((name, _)) = face.families.first() {
            return Some(name.clone());
        }
    }
    None
}

// =============================================================================
// Builder
// =============================================================================

pub struct WordCloudBuilder {
    width: u32,
    height: u32,
    background: String,
    colors: Vec<String>,
    font_data: Option<Vec<u8>>,
    mask_data: Option<Vec<u8>>,
    padding: u32,
    min_font_size: f32,
    max_font_size: f32,
    angles: Vec<f32>,
    seed: Option<u64>,
    vertical_writing: bool,
    trim: bool,
    trim_margin: u32,
}

impl Default for WordCloudBuilder {
    fn default() -> Self {
        let scheme = ColorScheme::Default;
        Self {
            width: 800,
            height: 600,
            background: scheme.background_color().into(),
            colors: scheme.colors().into_iter().map(String::from).collect(),
            font_data: None,
            mask_data: None,
            padding: 5,
            min_font_size: 10.0,
            max_font_size: 100.0,
            angles: vec![0.0],
            seed: None,
            vertical_writing: false,
            trim: false,
            trim_margin: 0,
        }
    }
}

impl WordCloudBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn size(mut self, width: u32, height: u32) -> Self {
        self.width = width.max(100);
        self.height = height.max(100);
        self
    }

    pub fn background(mut self, color: impl Into<String>) -> Self {
        self.background = color.into();
        self
    }

    pub fn color_scheme(mut self, scheme: ColorScheme) -> Self {
        self.colors = scheme.colors().into_iter().map(String::from).collect();
        self.background = scheme.background_color().into();
        self
    }

    pub fn colors(mut self, colors: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.colors = colors.into_iter().map(|c| c.into()).collect();
        if self.colors.is_empty() {
            self.colors = ColorScheme::Default
                .colors()
                .into_iter()
                .map(String::from)
                .collect();
        }
        self
    }

    pub fn font(mut self, font_data: Vec<u8>) -> Self {
        self.font_data = Some(font_data);
        self
    }

    pub fn mask(mut self, image_data: Vec<u8>) -> Self {
        self.mask_data = Some(image_data);
        self
    }

    pub fn mask_preset(mut self, shape: MaskShape) -> Self {
        self.mask_data = Some(shape.bytes().to_vec());
        self
    }

    pub fn padding(mut self, padding: u32) -> Self {
        self.padding = padding;
        self
    }

    pub fn font_size_range(mut self, min: f32, max: f32) -> Self {
        self.min_font_size = min.max(4.0);
        self.max_font_size = max.max(self.min_font_size);
        self
    }

    pub fn angles(mut self, angles: Vec<f32>) -> Self {
        self.angles = if angles.is_empty() { vec![0.0] } else { angles };
        self
    }

    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    /// 是否开启竖排正写：字保持正的，自上而下排成一列。
    ///
    /// 只作用于角度为 ±90° 的词，并且这个词必须全由汉字、假名、谚文、全角字母数字
    /// 这类「方块字」组成；含拉丁字母、数字、标点的词（以及含片假名长音符「ー」的词）
    /// 没有「正着竖排」这回事，仍按 `angles` 里给的角度旋转，不会一个字母一行地堆起来。
    ///
    /// 竖排词的每个字由库自己定位，碰撞图用的也是真实字形，间距规则与横排一致，
    /// 不依赖渲染器对 `writing-mode` 的实现。
    pub fn vertical_writing(mut self, enable: bool) -> Self {
        self.vertical_writing = enable;
        self
    }

    /// 成图是否裁到内容边界（默认 `false`：保持整张画布）。
    ///
    /// 词少的时候，词只占画布中间一小块，四周会留下大片背景。开启后，输出的
    /// SVG/PNG 会把四周没有内容的部分裁掉，只保留内容外由 `trim_margin` 指定的
    /// 一圈。此时画布尺寸只决定词排得开不开，不再决定成图大小。
    pub fn trim(mut self, enable: bool) -> Self {
        self.trim = enable;
        self
    }

    /// 裁到内容边界后，四周额外留下的像素（默认 `0`）。
    ///
    /// 词的像素掩码本身已按 `padding` 向外扩过，`trim_margin` 是在那之上再加的一圈。
    pub fn trim_margin(mut self, margin: u32) -> Self {
        self.trim_margin = margin;
        self
    }

    pub fn build(self, words: &[WordInput]) -> Result<WordCloud, Error> {
        if words.is_empty() {
            return Err(Error::Input("Word list cannot be empty".into()));
        }

        // 验证并过滤单词
        let valid_words: Vec<_> = words
            .iter()
            .filter(|w| !w.text.trim().is_empty() && w.weight > 0.0)
            .cloned()
            .collect();

        if valid_words.is_empty() {
            return Err(Error::Input("No valid words provided".into()));
        }

        // 加载字体
        let font_info = self.load_font()?;
        let font = Font::from_bytes(font_info.data.as_slice(), FontSettings::default())
            .map_err(|e| Error::Font(e.to_string()))?;

        // 初始化碰撞图
        let mut collision_map = CollisionMap::new(self.width, self.height);

        // 应用蒙版
        if let Some(mask_bytes) = &self.mask_data {
            self.apply_mask(&mut collision_map, mask_bytes)?;
        }

        // 初始化随机数
        let mut rng = match self.seed {
            Some(s) => ChaCha8Rng::seed_from_u64(s),
            None => ChaCha8Rng::try_from_rng(&mut rand::rngs::SysRng)
                .expect("failed to initialize RNG from system entropy"),
        };

        // 排序单词（权重从大到小）
        let mut sorted_words = valid_words;
        sorted_words.sort_by(|a, b| b.weight.partial_cmp(&a.weight).unwrap());

        // 计算权重归一化因子
        let max_weight = sorted_words.first().map(|w| w.weight).unwrap_or(1.0);
        let min_weight = sorted_words.last().map(|w| w.weight).unwrap_or(1.0);
        let weight_range = max_weight - min_weight;

        let mut placed_words = Vec::with_capacity(sorted_words.len());

        for word in &sorted_words {
            let normalized = if weight_range > 0.0 {
                (word.weight - min_weight) / weight_range
            } else {
                1.0
            };

            // 线性插值计算字体大小
            let font_size =
                self.min_font_size + normalized * (self.max_font_size - self.min_font_size);

            let angle = self.angles[rng.random_range(0..self.angles.len())];

            // 尝试放置
            if let Some(placement) = self.try_place_word(
                &word.text,
                font_size,
                angle,
                &font,
                &mut collision_map,
                self.padding,
                &mut rng,
            ) {
                let color = self.colors[rng.random_range(0..self.colors.len())].clone();
                placed_words.push(PlacedWord {
                    text: word.text.clone(),
                    font_size,
                    x: placement.center.0,
                    y: placement.center.1,
                    rotation: placement.angle,
                    color,
                    is_vertical: placement.is_vertical,
                    bounds: placement.bounds,
                });
            }
        }

        let viewport = self.output_viewport(&placed_words);

        Ok(WordCloud {
            width: self.width,
            height: self.height,
            background: self.background,
            words: placed_words,
            viewport,
            font_data: font_info.data,
            font_family: font_info.family_name,
        })
    }

    /// 成图的实际输出区域。
    ///
    /// 未开启 `trim`、或一个词也没排下时，就是整张画布；否则是所有词包围盒的并集，
    /// 四边再加 `trim_margin`，并夹回画布内——成图只会在画布里挪，不会超出设定尺寸。
    fn output_viewport(&self, words: &[PlacedWord]) -> Bounds {
        let full = Bounds {
            x: 0,
            y: 0,
            width: self.width,
            height: self.height,
        };
        if !self.trim {
            return full;
        }
        match words.iter().map(|w| w.bounds).reduce(Bounds::union) {
            Some(bounds) => bounds.expand_within(self.trim_margin, self.width, self.height),
            None => full,
        }
    }

    fn load_font(&self) -> Result<FontInfo, Error> {
        let data = match &self.font_data {
            Some(d) => d.clone(),
            None => include_bytes!("../assets/HarmonyOS_Sans_SC_Bold.ttf").to_vec(),
        };

        let family_name =
            extract_font_family_name(&data).unwrap_or_else(|| "HarmonyOS Sans SC".to_string());

        Font::from_bytes(data.as_slice(), FontSettings::default())
            .map_err(|e| Error::Font(e.to_string()))?;

        Ok(FontInfo { data, family_name })
    }

    /// 应用蒙版：支持 SVG 和光栅图片
    fn apply_mask(&self, collision_map: &mut CollisionMap, mask_bytes: &[u8]) -> Result<(), Error> {
        let mut apply_pixels =
            |width: u32, height: u32, get_pixel: &dyn Fn(u32, u32) -> Option<(u8, u8, u8, u8)>| {
                for y in 0..height {
                    for x in 0..width {
                        if let Some((r, g, b, a)) = get_pixel(x, y) {
                            let sum = r as u16 + g as u16 + b as u16;
                            // Alpha < 128 is effectively transparent -> blocked
                            // RGB sum >= 750 (near white) -> blocked
                            let is_blocked = a < 128 || sum >= 750;

                            if is_blocked {
                                collision_map.set(x as i32, y as i32);
                            }
                        }
                    }
                }
            };

        // 尝试 1: 解析 SVG
        let opt = usvg::Options::default();
        if let Ok(tree) = usvg::Tree::from_data(mask_bytes, &opt) {
            let size = tree.size().to_int_size();
            let scale_x = self.width as f32 / size.width() as f32;
            let scale_y = self.height as f32 / size.height() as f32;

            let mut pixmap = Pixmap::new(self.width, self.height)
                .ok_or(Error::Render("Failed to create mask buffer".into()))?;

            // 填充白色背景（防止 SVG 透明部分被误判）
            pixmap.fill(tiny_skia::Color::WHITE);

            let transform = Transform::from_scale(scale_x, scale_y);
            resvg::render(&tree, transform, &mut pixmap.as_mut());

            apply_pixels(self.width, self.height, &|x, y| {
                pixmap
                    .pixel(x, y)
                    .map(|p| (p.red(), p.green(), p.blue(), p.alpha()))
            });
            return Ok(());
        }

        // 尝试 2: 解析光栅图片 (PNG, JPG)
        if let Ok(img) = image::load_from_memory(mask_bytes) {
            let resized = img.resize_exact(
                self.width,
                self.height,
                image::imageops::FilterType::Nearest,
            );

            apply_pixels(self.width, self.height, &|x, y| {
                if x < resized.width() && y < resized.height() {
                    let p = resized.get_pixel(x, y);
                    Some((p[0], p[1], p[2], p[3]))
                } else {
                    None
                }
            });
            return Ok(());
        }

        Err(Error::Image(
            "The mask format could not be determined".into(),
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn try_place_word(
        &self,
        text: &str,
        font_size: f32,
        angle: f32,
        font: &Font,
        map: &mut CollisionMap,
        padding: u32,
        rng: &mut ChaCha8Rng,
    ) -> Option<Placement> {
        // 判断是否触发竖排正写逻辑：开启了选项，角度接近 90 或 -90 度，且整个词都是方块字
        let is_vertical =
            self.vertical_writing && (angle.abs() - 90.0).abs() < 1.0 && is_upright_text(text);

        let sprite = rasterize_text(text, font_size, angle, font, padding, is_vertical);

        if sprite.bbox_width == 0 || sprite.bbox_height == 0 {
            return None;
        }

        let start_x = map.width as i32 / 2;
        let start_y = map.height as i32 / 2;

        let dt = if rng.random_bool(0.5) { 1 } else { -1 };

        // 螺旋迭代
        let spiral = ArchimedeanSpiral::new(map.width as i32, map.height as i32, dt);
        let max_iter = (map.width * map.height) as usize / 2;

        for (dx, dy) in spiral.take(max_iter) {
            // 计算左上角坐标
            let current_x = start_x + dx - (sprite.bbox_width as i32 / 2);
            let current_y = start_y + dy - (sprite.bbox_height as i32 / 2);

            // 检查碰撞
            if !map.check_collision(&sprite, current_x, current_y) {
                // 写入 Grid
                map.write_sprite(&sprite, current_x, current_y);

                // 返回中心点坐标 (用于 SVG text-anchor="middle" 的渲染)
                // 如果是竖排，angle 改为 0，因为字体不再旋转，而是排版旋转
                let final_angle = if is_vertical { 0.0 } else { angle };

                return Some(Placement {
                    center: (
                        current_x as f32 + sprite.text_center_x,
                        current_y as f32 + sprite.text_center_y,
                    ),
                    angle: final_angle,
                    is_vertical,
                    bounds: Bounds::clipped(
                        current_x,
                        current_y,
                        sprite.bbox_width,
                        sprite.bbox_height,
                        map.width,
                        map.height,
                    ),
                });
            }
        }

        None
    }
}

// =============================================================================
// Collision Detection (Optimized)
// =============================================================================

struct CollisionMap {
    width: u32,
    height: u32,
    stride: usize, // 每行有多少个 u32
    data: Vec<u32>,
}

impl CollisionMap {
    fn new(width: u32, height: u32) -> Self {
        let stride = ((width + 31) >> 5) as usize;
        Self {
            width,
            height,
            stride,
            data: vec![0; stride * height as usize],
        }
    }

    /// 设置某个点为占用 (用于 Mask 初始化)
    fn set(&mut self, x: i32, y: i32) {
        if x >= 0 && y >= 0 && x < self.width as i32 && y < self.height as i32 {
            let row_idx = y as usize * self.stride;
            let col_idx = (x as usize) >> 5;
            let bit_idx = 31 - (x & 31);
            self.data[row_idx + col_idx] |= 1 << bit_idx;
        }
    }

    /// 高效碰撞检测
    fn check_collision(&self, sprite: &TextSprite, start_x: i32, start_y: i32) -> bool {
        let sprite_w32 = sprite.width_u32;
        let sprite_h = sprite.bbox_height;
        let shift = (start_x & 31).unsigned_abs();
        let r_shift = 32 - shift;

        // 边界预检查
        if start_x + (sprite.bbox_width as i32) < 0
            || start_x >= self.width as i32
            || start_y + (sprite.bbox_height as i32) < 0
            || start_y >= self.height as i32
        {
            return true;
        }

        for sy in 0..sprite_h {
            let gy = start_y + sy as i32;

            if gy < 0 || gy >= self.height as i32 {
                return true;
            }

            let grid_row_idx = gy as usize * self.stride;
            let grid_col_start = (start_x >> 5) as isize;
            let mut carry = 0u32;

            for sx in 0..=sprite_w32 {
                let s_val = if sx < sprite_w32 {
                    sprite.data[sy as usize * sprite_w32 + sx]
                } else {
                    0
                };

                // 构造 Mask: 结合移位
                let mask = if shift == 0 {
                    s_val
                } else {
                    (carry << r_shift) | (s_val >> shift)
                };

                let gx = grid_col_start + sx as isize;

                if mask != 0 {
                    if gx < 0 || gx >= self.stride as isize {
                        return true;
                    }
                    if (self.data[grid_row_idx + gx as usize] & mask) != 0 {
                        return true;
                    }
                }

                carry = s_val;
            }
        }
        false
    }

    /// 将 Sprite 写入 Grid (位运算优化)
    fn write_sprite(&mut self, sprite: &TextSprite, start_x: i32, start_y: i32) {
        let sprite_w32 = sprite.width_u32;
        let sprite_h = sprite.bbox_height;
        let shift = (start_x & 31).unsigned_abs();
        let r_shift = 32 - shift;

        for sy in 0..sprite_h {
            let gy = start_y + sy as i32;
            if gy < 0 || gy >= self.height as i32 {
                continue;
            }

            let grid_row_idx = gy as usize * self.stride;
            let grid_col_start = (start_x >> 5) as isize;
            let mut carry = 0u32;

            for sx in 0..=sprite_w32 {
                let s_val = if sx < sprite_w32 {
                    sprite.data[sy as usize * sprite_w32 + sx]
                } else {
                    0
                };

                let mask = if shift == 0 {
                    s_val
                } else {
                    (carry << r_shift) | (s_val >> shift)
                };

                let gx = grid_col_start + sx as isize;
                if mask != 0 && gx >= 0 && gx < self.stride as isize {
                    self.data[grid_row_idx + gx as usize] |= mask;
                }

                carry = s_val;
            }
        }
    }
}

struct TextSprite {
    data: Vec<u32>,   // 扁平化的位图数据
    width_u32: usize, // 每行有多少个 u32
    bbox_width: u32,
    bbox_height: u32,
    text_center_x: f32, // TopLeft 到 Text Center 的偏移
    text_center_y: f32,
}

/// 一次成功的放置：中心点、旋转、是否竖排，以及在画布上占到的范围。
struct Placement {
    center: (f32, f32),
    angle: f32,
    is_vertical: bool,
    bounds: Bounds,
}

/// 竖排词里相邻两字的中心距，按字号的倍数算。
///
/// 方块字的字面框是正方形，取 1 倍就是横排时的字距。碰撞图（[`rasterize_text`]）与
/// 输出（[`WordCloud::to_svg`]）都按它给每个字定位，两边必须是同一个值。
const VERTICAL_PITCH: f32 = 1.0;

fn vertical_pitch(font_size: f32) -> f32 {
    font_size * VERTICAL_PITCH
}

/// 方块字：字面是个正方形，正着竖排、横排都认得——汉字、假名、谚文与全角字母数字。
///
/// 片假名长音符「ー」不算：它竖排时要转 90°，这里不做字形替换，所以含它的词按普通
/// 旋转处理。
fn is_upright_char(c: char) -> bool {
    matches!(
        c,
        '\u{3005}'..='\u{3007}'      // 々 〆 〇
        | '\u{3041}'..='\u{3096}'    // 平假名
        | '\u{30A1}'..='\u{30FA}'    // 片假名（不含 ー）
        | '\u{3400}'..='\u{4DBF}'    // 汉字扩展 A
        | '\u{4E00}'..='\u{9FFF}'    // 汉字基本区
        | '\u{AC00}'..='\u{D7A3}'    // 谚文音节
        | '\u{F900}'..='\u{FAFF}'    // 兼容汉字
        | '\u{FF10}'..='\u{FF19}'    // 全角数字
        | '\u{FF21}'..='\u{FF3A}'    // 全角大写字母
        | '\u{FF41}'..='\u{FF5A}'    // 全角小写字母
        | '\u{20000}'..='\u{2FA1F}'  // 汉字扩展 B 及以后
    )
}

/// 整个词都是方块字，才有「正着竖排」可言。
fn is_upright_text(text: &str) -> bool {
    !text.is_empty() && text.chars().all(is_upright_char)
}

fn rasterize_text(
    text: &str,
    size: f32,
    angle_deg: f32,
    font: &Font,
    padding: u32,
    vertical_layout: bool,
) -> TextSprite {
    // 1. 获取字体度量
    let metrics = font
        .horizontal_line_metrics(size)
        .unwrap_or(fontdue::LineMetrics {
            ascent: size * 0.8,
            descent: size * -0.2,
            line_gap: 0.0,
            new_line_size: size,
        });

    let mut glyphs = Vec::new();
    let mut total_width = 0.0f32;

    for ch in text.chars() {
        let (glyph_metrics, bitmap) = font.rasterize(ch, size);
        glyphs.push((total_width, glyph_metrics, bitmap));
        total_width += glyph_metrics.advance_width;
    }

    // 2. 变换参数与布局计算
    let padding_f = padding as f32;
    let line_height = metrics.new_line_size.ceil();
    let pitch = vertical_pitch(size);
    let glyph_count = glyphs.len() as f32;

    let (unrotated_w, unrotated_h) = if vertical_layout {
        // 竖排：一列，列宽取最宽的字，列高是字数 × 字距。四周多留半个字：碰撞用的是
        // 字形膨胀 padding 之后的像素，字形偶尔会探出字面框，盒子不能把它们裁掉。
        let column = glyphs
            .iter()
            .map(|(_, gm, _)| gm.advance_width)
            .fold(size, f32::max);
        let margin = padding_f + (size * 0.5).ceil();
        (
            column.ceil() + margin * 2.0,
            glyph_count * pitch + margin * 2.0,
        )
    } else {
        // 横排（默认）
        (
            total_width.ceil() + padding_f * 2.0,
            line_height + padding_f * 2.0,
        )
    };

    // 旋转中心 (Geometric Center)。SVG 里词的锚点就在这里。
    let cx = unrotated_w / 2.0;
    let cy = unrotated_h / 2.0;

    let (sin, cos) = if vertical_layout {
        // 竖排正写：字不旋转，是排版方向变了
        (0.0, 1.0)
    } else {
        // 正常旋转
        let rad = angle_deg.to_radians();
        rad.sin_cos()
    };

    // 变换函数
    let transform = |x: f32, y: f32| -> (f32, f32) {
        let dx = x - cx;
        let dy = y - cy;
        (dx * cos - dy * sin + cx, dx * sin + dy * cos + cy)
    };

    // 3. 计算旋转后的边界
    let corners = [
        transform(0.0, 0.0),
        transform(unrotated_w, 0.0),
        transform(0.0, unrotated_h),
        transform(unrotated_w, unrotated_h),
    ];

    let min_x = corners.iter().map(|p| p.0).fold(f32::INFINITY, f32::min);
    let max_x = corners
        .iter()
        .map(|p| p.0)
        .fold(f32::NEG_INFINITY, f32::max);
    let min_y = corners.iter().map(|p| p.1).fold(f32::INFINITY, f32::min);
    let max_y = corners
        .iter()
        .map(|p| p.1)
        .fold(f32::NEG_INFINITY, f32::max);

    let buf_width = (max_x - min_x).ceil() as i32;
    let buf_height = (max_y - min_y).ceil() as i32;

    // 4. 像素收集与 Tight Bounding Box 计算
    let mut pixels = Vec::new();

    let mut tight_min_x = i32::MAX;
    let mut tight_max_x = i32::MIN;
    let mut tight_min_y = i32::MAX;
    let mut tight_max_y = i32::MIN;

    // 基线到盒子中心的距离。SVG 用 `dominant-baseline: central`，横排、竖排共用。
    let baseline_below_center = metrics.ascent - line_height / 2.0;

    for (i, (offset_x, glyph_metrics, bitmap)) in glyphs.iter().enumerate() {
        // 字形墨迹左上角在旋转前坐标系里的位置，与 `to_svg` 里的落点一一对应：
        // 横排整词从左到右按 advance 累加；竖排每个字各占一格，在格里水平居中
        // （`text-anchor: middle` 按这个字自己的 advance 居中），格心沿 y 轴等距排开。
        let (char_left, baseline) = if vertical_layout {
            let cell_center_y = cy + (i as f32 + 0.5 - glyph_count / 2.0) * pitch;
            (
                cx - glyph_metrics.advance_width / 2.0 + glyph_metrics.xmin as f32,
                cell_center_y + baseline_below_center,
            )
        } else {
            (
                padding_f + offset_x + glyph_metrics.xmin as f32,
                cy + baseline_below_center,
            )
        };
        let char_top = baseline - glyph_metrics.height as f32 - glyph_metrics.ymin as f32;

        for y in 0..glyph_metrics.height {
            for x in 0..glyph_metrics.width {
                if bitmap[y * glyph_metrics.width + x] > 10 {
                    let ox = char_left + x as f32;
                    let oy = char_top + y as f32;
                    let (rx, ry) = transform(ox, oy);

                    let fx = (rx - min_x).round() as i32;
                    let fy = (ry - min_y).round() as i32;

                    let pad = padding as i32;
                    for py in -pad..=pad {
                        for px in -pad..=pad {
                            let px_x = fx + px;
                            let px_y = fy + py;
                            if px_x >= 0 && px_y >= 0 && px_x < buf_width && px_y < buf_height {
                                pixels.push((px_x, px_y));
                                tight_min_x = tight_min_x.min(px_x);
                                tight_max_x = tight_max_x.max(px_x);
                                tight_min_y = tight_min_y.min(px_y);
                                tight_max_y = tight_max_y.max(px_y);
                            }
                        }
                    }
                }
            }
        }
    }

    if pixels.is_empty() {
        return TextSprite {
            data: vec![],
            width_u32: 0,
            bbox_width: 0,
            bbox_height: 0,
            text_center_x: 0.0,
            text_center_y: 0.0,
        };
    }

    // 5. 生成位图数据 (压缩到 Tight Box)
    let tight_w = (tight_max_x - tight_min_x + 1) as u32;
    let tight_h = (tight_max_y - tight_min_y + 1) as u32;
    let width_u32 = ((tight_w + 31) >> 5) as usize;
    let mut data = vec![0u32; width_u32 * tight_h as usize];

    for (px, py) in pixels {
        let rel_x = (px - tight_min_x) as usize;
        let rel_y = (py - tight_min_y) as usize;

        let row_idx = rel_y * width_u32;
        let col_idx = rel_x >> 5;
        let bit_idx = 31 - (rel_x & 31);
        data[row_idx + col_idx] |= 1 << bit_idx;
    }

    // 6. 计算中心偏移
    // cx, cy 是旋转中心相对于旋转前 TopLeft 的坐标
    // 在 buffer 坐标系中，旋转中心位置是:
    let center_x_in_buffer = cx - min_x;
    let center_y_in_buffer = cy - min_y;

    // 相对于 Tight Box 左上角的偏移
    let text_center_x = center_x_in_buffer - tight_min_x as f32;
    let text_center_y = center_y_in_buffer - tight_min_y as f32;

    TextSprite {
        data,
        width_u32,
        bbox_width: tight_w,
        bbox_height: tight_h,
        text_center_x,
        text_center_y,
    }
}

// =============================================================================
// Helper: Archimedean Spiral
// =============================================================================

struct ArchimedeanSpiral {
    t: i32,
    dt: i32,
    dx: f64,
    dy: f64,
    ratio: f64,
    e: f64,
}

impl ArchimedeanSpiral {
    fn new(width: i32, height: i32, dt: i32) -> Self {
        let e = 4.0; // Aspect Ratio correction
        let ratio = e * width as f64 / height as f64;
        Self {
            t: 0,
            dt,
            dx: 0.0,
            dy: 0.0,
            ratio,
            e,
        }
    }
}

impl Iterator for ArchimedeanSpiral {
    type Item = (i32, i32);

    fn next(&mut self) -> Option<Self::Item> {
        self.t += self.dt;
        let sign = if self.t < 0 { -1.0 } else { 1.0 };
        let idx = ((1.0 + 4.0 * sign * self.t as f64).sqrt() - sign) as i32 & 3;
        match idx {
            0 => self.dx += self.ratio,
            1 => self.dy += self.e,
            2 => self.dx -= self.ratio,
            _ => self.dy -= self.e,
        }
        Some((self.dx as i32, self.dy as i32))
    }
}

// =============================================================================
// Output Generation
// =============================================================================

pub struct WordCloud {
    pub width: u32,
    pub height: u32,
    pub background: String,
    pub words: Vec<PlacedWord>,
    /// 成图的实际输出区域。开启 `trim` 后是内容边界加余量，否则是整张画布。
    pub viewport: Bounds,
    font_data: Vec<u8>,
    font_family: String,
}

impl WordCloud {
    /// 所有已放置词覆盖到的最小矩形；一个词也没排下时返回 `None`。
    ///
    /// 这是「内容边界」，不含 `trim_margin`；成图实际输出的区域看 `viewport`。
    pub fn content_bounds(&self) -> Option<Bounds> {
        self.words.iter().map(|w| w.bounds).reduce(Bounds::union)
    }

    pub fn to_svg(&self) -> String {
        self.svg_document(&self.words, true)
    }

    /// 把 `words` 画成一份 SVG 文档。`background` 为假时不画底色，只留透明背景。
    fn svg_document(&self, words: &[PlacedWord], background: bool) -> String {
        let mut svg = String::with_capacity(8192);
        let view = self.viewport;

        svg.push_str(&format!(
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="{}" height="{}" viewBox="{} {} {} {}">"#,
            view.width, view.height, view.x, view.y, view.width, view.height
        ));

        if background {
            svg.push_str(&format!(
                r#"<rect x="{}" y="{}" width="{}" height="{}" fill="{}"/>"#,
                view.x, view.y, view.width, view.height, self.background
            ));
        }

        // SVG Styling: 使用 central 基线对齐，对于垂直/旋转混合排版通常比 middle 更稳健
        svg.push_str(&format!(
            r#"<style>text{{font-family:'{}',Arial,sans-serif;text-anchor:middle;dominant-baseline:central}}</style>"#,
            escape_xml(&self.font_family)
        ));

        for word in words {
            if word.is_vertical {
                // 竖排正写：每个字一个 tspan，各带绝对坐标，在自己的格子里居中。
                // 不用 `writing-mode: vertical-rl`——渲染器对它的字距、对 `text-orientation`
                // 的支持各不相同（resvg 就不认 upright），布局那边没法知道它真正排在哪。
                // 逐字落点，布局与输出才是同一份坐标，碰撞图里留出的位置就是字真正的位置。
                let pitch = vertical_pitch(word.font_size);
                let count = word.text.chars().count() as f32;
                svg.push_str(&format!(
                    r#"<text fill="{}" font-size="{:.1}">"#,
                    word.color, word.font_size
                ));
                for (i, ch) in word.text.chars().enumerate() {
                    svg.push_str(&format!(
                        r#"<tspan x="{:.1}" y="{:.1}">{}</tspan>"#,
                        word.x,
                        word.y + (i as f32 + 0.5 - count / 2.0) * pitch,
                        escape_xml(ch.encode_utf8(&mut [0; 4]))
                    ));
                }
                svg.push_str("</text>");
            } else {
                svg.push_str(&format!(
                    r#"<text transform="translate({:.1},{:.1}) rotate({:.1})" fill="{}" font-size="{:.1}">{}</text>"#,
                    word.x,
                    word.y,
                    word.rotation,
                    word.color,
                    word.font_size,
                    escape_xml(&word.text)
                ));
            }
        }

        svg.push_str("</svg>");
        svg
    }

    pub fn to_png(&self, scale: f32) -> Result<Vec<u8>, Error> {
        self.render(&self.to_svg(), scale, true)?
            .encode_png()
            .map_err(|e| Error::Render(e.to_string()))
    }

    /// 把一份 SVG 文档按 `scale` 倍栅格化；`fill_background` 为假时保持透明底。
    fn render(
        &self,
        svg_content: &str,
        scale: f32,
        fill_background: bool,
    ) -> Result<Pixmap, Error> {
        let mut fontdb = usvg::fontdb::Database::new();

        fontdb.load_font_source(usvg::fontdb::Source::Binary(Arc::new(
            self.font_data.clone(),
        )));

        let options = usvg::Options {
            font_family: self.font_family.clone(),
            fontdb: Arc::new(fontdb),
            ..Default::default()
        };

        let tree =
            usvg::Tree::from_str(svg_content, &options).map_err(|e| Error::Svg(e.to_string()))?;
        let size = tree.size().to_int_size();
        let out_width = (size.width() as f32 * scale).max(1.0) as u32;
        let out_height = (size.height() as f32 * scale).max(1.0) as u32;

        let mut pixmap = Pixmap::new(out_width, out_height)
            .ok_or_else(|| Error::Render("Failed to create pixel buffer".into()))?;

        if fill_background && let Some(color) = parse_hex_color(&self.background) {
            pixmap.fill(color);
        }

        let transform = Transform::from_scale(scale, scale);
        resvg::render(&tree, transform, &mut pixmap.as_mut());

        Ok(pixmap)
    }
}

fn parse_hex_color(hex: &str) -> Option<tiny_skia::Color> {
    let hex = hex.trim_start_matches('#');
    if hex.len() == 6 {
        let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
        let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
        let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
        Some(tiny_skia::Color::from_rgba8(r, g, b, 255))
    } else {
        None
    }
}

fn escape_xml(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

pub fn generate(words: &[(&str, f32)]) -> Result<WordCloud, Error> {
    let inputs: Vec<WordInput> = words
        .iter()
        .map(|(text, weight)| WordInput::new(*text, *weight))
        .collect();

    WordCloudBuilder::new().build(&inputs)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn few_words() -> Vec<WordInput> {
        vec![
            WordInput::new("Rust", 100.0),
            WordInput::new("Code", 60.0),
            WordInput::new("Fast", 40.0),
            WordInput::new("Safe", 30.0),
        ]
    }

    fn build_trimmed(margin: u32) -> WordCloud {
        WordCloudBuilder::new()
            .size(800, 600)
            .seed(1)
            .trim(true)
            .trim_margin(margin)
            .build(&few_words())
            .unwrap()
    }

    #[test]
    fn default_output_keeps_the_full_canvas() {
        let cloud = WordCloudBuilder::new()
            .size(800, 600)
            .seed(1)
            .build(&few_words())
            .unwrap();
        assert_eq!(
            cloud.viewport,
            Bounds {
                x: 0,
                y: 0,
                width: 800,
                height: 600,
            }
        );
        assert!(cloud.to_svg().contains(r#"viewBox="0 0 800 600""#));
    }

    #[test]
    fn trim_fits_the_output_to_the_content() {
        let cloud = build_trimmed(0);
        let content = cloud.content_bounds().expect("the words were placed");

        // 词少的时候内容只占画布中间一小块，成图应该明显小于画布。
        assert!(cloud.viewport.width < cloud.width);
        assert!(cloud.viewport.height < cloud.height);
        // 内容必须完整落在成图区域里。
        assert!(cloud.viewport.x <= content.x && cloud.viewport.y <= content.y);
        assert!(cloud.viewport.right() >= content.right());
        assert!(cloud.viewport.bottom() >= content.bottom());

        let svg = cloud.to_svg();
        assert!(svg.contains(&format!(
            r#"viewBox="{} {} {} {}""#,
            cloud.viewport.x, cloud.viewport.y, cloud.viewport.width, cloud.viewport.height
        )));
    }

    #[test]
    fn trim_margin_adds_room_but_never_leaves_the_canvas() {
        let tight = build_trimmed(0);
        let padded = build_trimmed(24);

        assert!(padded.viewport.width >= tight.viewport.width);
        assert!(padded.viewport.height >= tight.viewport.height);

        // 余量给得再大也不该让成图超出画布。
        let huge = build_trimmed(10_000);
        assert_eq!(
            huge.viewport,
            Bounds {
                x: 0,
                y: 0,
                width: 800,
                height: 600,
            }
        );
    }

    /// 中英夹杂的一批词，权重拉开，竖排、横排、侧放都会遇到。
    fn mixed_words() -> Vec<WordInput> {
        let words = [
            "小米粥",
            "游戏",
            "Cronus",
            "最初",
            "assassin",
            "大佬",
            "妄想",
            "KARA",
            "乌龙",
            "声音",
            "风信子",
            "Anna",
            "语音版",
            "老师",
            "奶油",
            "求教",
            "可爱",
            "安娜",
            "LV",
            "神奇",
            "魔法师",
            "笨蛋",
            "团子",
            "嗓子",
            "Rust编程",
            "说话",
            "晚上",
            "喜欢",
            "九段",
            "新人",
            "还有",
            "好听",
            "姐姐",
            "传奇",
            "摸摸",
            "你好",
            "国庆",
            "厉害",
            "游戏机",
            "水晶",
            "蝴蝶",
            "睡觉",
            "开始",
            "dich",
            "hhh",
            "早上好",
        ];
        words
            .iter()
            .enumerate()
            .map(|(i, w)| WordInput::new(*w, 100.0 - i as f32 * 2.0))
            .collect()
    }

    fn mixed_cloud(vertical: bool, angles: Vec<f32>) -> WordCloud {
        WordCloudBuilder::new()
            .size(800, 600)
            .seed(7)
            .angles(angles)
            .vertical_writing(vertical)
            .build(&mixed_words())
            .unwrap()
    }

    /// 把一个词单独渲染在透明底上，返回它「墨迹」（透明度过半）的像素下标。
    fn ink_of(cloud: &WordCloud, word: &PlacedWord) -> Vec<usize> {
        let svg = cloud.svg_document(std::slice::from_ref(word), false);
        let pixmap = cloud.render(&svg, 1.0, false).unwrap();
        pixmap
            .pixels()
            .iter()
            .enumerate()
            .filter(|(_, px)| px.alpha() >= 128)
            .map(|(i, _)| i)
            .collect()
    }

    /// 被两个以上的词同时涂上的像素数。
    fn overlapping_pixels(cloud: &WordCloud, words: &[PlacedWord]) -> usize {
        let mut covered = vec![0u8; (cloud.viewport.width * cloud.viewport.height) as usize];
        for word in words {
            for i in ink_of(cloud, word) {
                covered[i] = covered[i].saturating_add(1);
            }
        }
        covered.iter().filter(|&&n| n > 1).count()
    }

    #[test]
    fn upright_text_is_only_whole_words_of_square_characters() {
        for upright in [
            "内存",
            "安",
            "ひらがな",
            "ゲム",
            "한글",
            "々",
            "𠀀",
            "ＡＢ１",
        ] {
            assert!(is_upright_text(upright), "{upright} 应当可以正着竖排");
        }
        for rotated in [
            "",
            "Rust",
            "内存a",
            "Rust编程",
            "ゲーム",
            "内 存",
            "内存。",
            "a1",
        ] {
            assert!(!is_upright_text(rotated), "{rotated:?} 不该正着竖排");
        }
    }

    #[test]
    fn vertical_writing_only_stands_square_character_words_upright() {
        // 内置字体只覆盖中文与拉丁字符，假名、谚文没有字形、排不出来，它们的判定
        // 留给 `upright_text_is_only_whole_words_of_square_characters`。
        let words = ["内存安全", "高性能", "Rust", "Rust编程", "v2.0"];
        let inputs: Vec<_> = words.iter().map(|w| WordInput::new(*w, 50.0)).collect();
        let cloud = WordCloudBuilder::new()
            .seed(3)
            .font_size_range(20.0, 40.0)
            .angles(vec![-90.0])
            .vertical_writing(true)
            .build(&inputs)
            .unwrap();
        assert_eq!(cloud.words.len(), words.len(), "每个词都该排得下");
        let find = |text: &str| cloud.words.iter().find(|w| w.text == text).unwrap();

        for upright in ["内存安全", "高性能"] {
            let word = find(upright);
            assert!(word.is_vertical, "{upright}");
            assert_eq!(word.rotation, 0.0, "{upright}");
        }
        // 其余的词没有「正着竖排」，照 angles 旋转。
        for rotated in ["Rust", "Rust编程", "v2.0"] {
            let word = find(rotated);
            assert!(!word.is_vertical, "{rotated}");
            assert_eq!(word.rotation, -90.0, "{rotated}");
        }
    }

    #[test]
    fn vertical_words_are_drawn_glyph_by_glyph_at_the_pitch_the_layout_used() {
        let cloud = WordCloudBuilder::new()
            .seed(3)
            .angles(vec![90.0])
            .vertical_writing(true)
            .build(&[WordInput::new("内存安全", 50.0)])
            .unwrap();
        let word = &cloud.words[0];
        assert!(word.is_vertical);

        let svg = cloud.to_svg();
        // 不靠渲染器自己的竖排：没有 writing-mode，一个字一个 tspan。
        assert!(!svg.contains("writing-mode"));
        assert_eq!(svg.matches("<tspan").count(), 4);

        let ys: Vec<f32> = svg
            .split("<tspan")
            .skip(1)
            .map(|t| {
                let y = t.split("y=\"").nth(1).unwrap();
                y.split('"').next().unwrap().parse().unwrap()
            })
            .collect();
        let pitch = vertical_pitch(word.font_size);
        for pair in ys.windows(2) {
            assert!((pair[1] - pair[0] - pitch).abs() < 0.2, "{ys:?}");
        }
        // 四个字关于词的锚点上下对称。
        assert!((ys[0] + ys[3] - 2.0 * word.y).abs() < 0.2, "{ys:?}");
    }

    #[test]
    fn placed_words_never_overlap() {
        // 角度里 ±90° 的词，开竖排时方块字正着竖排、其余侧放；不开竖排时全部侧放。
        for vertical in [true, false] {
            let cloud = mixed_cloud(vertical, vec![0.0, -90.0, 90.0]);
            assert!(cloud.words.len() > 30, "词太少，测不出什么");
            if vertical {
                assert!(cloud.words.iter().any(|w| w.is_vertical));
            }
            assert_eq!(
                overlapping_pixels(&cloud, &cloud.words),
                0,
                "vertical_writing = {vertical}"
            );
        }
    }

    #[test]
    fn the_overlap_check_can_actually_see_an_overlap() {
        // 防止上面那条测试空转：同一个词画两遍必然重叠。
        let cloud = mixed_cloud(true, vec![0.0, -90.0]);
        let word = cloud.words[0].clone();
        assert!(overlapping_pixels(&cloud, &[word.clone(), word]) > 0);
    }

    #[test]
    fn ink_stays_inside_the_bounds_the_layout_reserved() {
        // 布局预留的范围（含 padding）必须把渲染出来的字全部装下，否则碰撞图就在撒谎。
        let cloud = mixed_cloud(true, vec![0.0, -90.0, 90.0]);
        let width = cloud.viewport.width as usize;
        for word in &cloud.words {
            let b = word.bounds;
            for i in ink_of(&cloud, word) {
                let (x, y) = ((i % width) as u32, (i / width) as u32);
                assert!(
                    x >= b.x && x < b.right() && y >= b.y && y < b.bottom(),
                    "{} 的墨迹 ({x},{y}) 落在预留范围 {b:?} 之外",
                    word.text
                );
            }
        }
    }

    #[test]
    fn trimmed_png_matches_the_viewport() {
        let cloud = build_trimmed(8);
        let png = cloud.to_png(1.0).unwrap();
        let img = image::load_from_memory(&png).unwrap();
        assert_eq!(img.width(), cloud.viewport.width);
        assert_eq!(img.height(), cloud.viewport.height);
    }
}
