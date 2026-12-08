//! Developer tool for tuning: encode raw 8-bit samples lossily.
//! Usage: lossy INPUT.raw OUTPUT.jxl WIDTH HEIGHT CHANNELS QUALITY

use rc_core::image::{ColorType, Image};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [input, output, width, height, channels, quality] = &args[..] else {
        return Err("usage: lossy INPUT.raw OUTPUT.jxl WIDTH HEIGHT CHANNELS QUALITY".into());
    };
    let color = match channels.as_str() {
        "1" => ColorType::Gray,
        "2" => ColorType::GrayAlpha,
        "3" => ColorType::Rgb,
        _ => ColorType::Rgba,
    };
    let image = Image::new(width.parse()?, height.parse()?, color, 8, std::fs::read(input)?)?;
    std::fs::write(output, rc_jxl::encode_lossy(&image, quality.parse()?)?)?;
    Ok(())
}
