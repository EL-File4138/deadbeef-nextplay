#[cfg(feature = "ffmpeg")]
pub use adapter::decode_path;
#[cfg(feature = "ffmpeg")]
pub(crate) use adapter::decode_tagged;
use std::fmt;

/// Canonical analysis format. All codec-specific decoding ends at this boundary.
pub const ANALYSIS_SAMPLE_RATE: u32 = 48_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnalysisChannelLayout {
    Mono,
    Stereo,
    FivePointOne,
    SevenPointOne,
    Unsupported,
}

#[cfg(all(test, feature = "ffmpeg"))]
mod tests {
    use super::adapter::{append_frame, initialize};
    use super::*;
    use ffmpeg_next as ffmpeg;

    #[test]
    fn packed_stereo_preserves_every_sample_and_channel() {
        initialize().unwrap();
        let mut frame = ffmpeg::frame::Audio::new(
            ffmpeg::format::Sample::F32(ffmpeg::format::sample::Type::Packed),
            3,
            ffmpeg::ChannelLayout::STEREO,
        );
        let values = [0.1_f32, -0.2, 0.3, -0.4, 0.5, -0.6];
        for (bytes, value) in frame.data_mut(0).chunks_exact_mut(4).zip(values) {
            bytes.copy_from_slice(&value.to_ne_bytes());
        }
        let mut channels = Vec::new();
        append_frame(&frame, &mut channels);
        assert_eq!(channels, vec![vec![0.1, 0.3, 0.5], vec![-0.2, -0.4, -0.6]]);
    }

    #[test]
    fn decoding_preserves_duration_across_rates_and_channel_counts() {
        for rate in [22_050_u32, 44_100, 48_000, 96_000] {
            for channels in [1_u16, 2, 6, 8] {
                let samples = rate / 10;
                let length = samples * u32::from(channels) * 2;
                let mut wav = Vec::new();
                wav.extend(b"RIFF");
                wav.extend((36 + length).to_le_bytes());
                wav.extend(b"WAVEfmt ");
                wav.extend(16_u32.to_le_bytes());
                wav.extend(1_u16.to_le_bytes());
                wav.extend(channels.to_le_bytes());
                wav.extend(rate.to_le_bytes());
                wav.extend((rate * u32::from(channels) * 2).to_le_bytes());
                wav.extend((channels * 2).to_le_bytes());
                wav.extend(16_u16.to_le_bytes());
                wav.extend(b"data");
                wav.extend(length.to_le_bytes());
                for _ in 0..samples {
                    for channel in 0..channels {
                        wav.extend(if channel == 0 { 8192_i16 } else { -16384_i16 }.to_le_bytes());
                    }
                }
                let path = std::env::temp_dir().join(format!(
                    "nextplay-decoder-{}-{rate}-{channels}.wav",
                    std::process::id()
                ));
                std::fs::write(&path, wav).unwrap();
                let result = decode_path(&path);
                std::fs::remove_file(&path).unwrap();
                let audio = result.unwrap();
                assert!(
                    (audio.samples.len() as i64 - 4800).abs() <= 2,
                    "rate={rate} channels={channels}: {} samples",
                    audio.samples.len()
                );
                assert_eq!(audio.channel_samples.len(), usize::from(channels));
                if channels > 2 {
                    assert_eq!(audio.channel_layout, AnalysisChannelLayout::Unsupported);
                }
                for (channel, pcm) in audio.channel_samples.iter().enumerate() {
                    assert_eq!(pcm.len(), audio.samples.len());
                    let mean = pcm.iter().sum::<f32>() / pcm.len() as f32;
                    let expected = if channel == 0 { 0.25 } else { -0.5 };
                    assert!((mean - expected).abs() < 0.001, "channel {channel}: {mean}");
                }
            }
        }
    }
}

#[derive(Debug)]
pub struct AudioError(String);

impl fmt::Display for AudioError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for AudioError {}

#[derive(Debug, Clone)]
pub struct AudioBuffer {
    pub sample_rate: u32,
    pub source_channels: u16,
    /// Packed mono f32 samples, resampled into the canonical analysis format.
    pub samples: Vec<f32>,
    /// Per-channel f32 PCM in the canonical analysis format. Channel order remains
    /// decoder order so channel-aware measurements can run before mono downmixing.
    pub channel_samples: Vec<Vec<f32>>,
    /// The known decoder channel order, restricted to layouts with an explicit
    /// BS.1770 weighting policy.
    pub channel_layout: AnalysisChannelLayout,
}

impl AudioBuffer {
    pub fn duration_seconds(&self) -> f64 {
        self.samples.len() as f64 / self.sample_rate as f64
    }
}

#[cfg(feature = "ffmpeg")]
mod adapter {
    use super::*;
    use ffmpeg_next as ffmpeg;
    use std::{path::Path, sync::OnceLock};
    pub(super) fn initialize() -> Result<(), AudioError> {
        static INITIALIZED: OnceLock<Result<(), String>> = OnceLock::new();
        INITIALIZED
            .get_or_init(|| ffmpeg::init().map_err(|error| error.to_string()))
            .as_ref()
            .map(|_| ())
            .map_err(|error| AudioError(error.clone()))
    }

    pub(super) fn append_frame(frame: &ffmpeg::frame::Audio, channel_samples: &mut Vec<Vec<f32>>) {
        let channels = usize::from(frame.channels());
        if channels == 0 {
            return;
        }
        if channel_samples.len() != channels {
            channel_samples.resize_with(channels, Vec::new);
        }
        // plane::<f32>() has samples() elements, not samples()*channels() for packed PCM.
        let bytes = &frame.data(0)[..frame.samples() * channels * size_of::<f32>()];
        for interleaved in bytes.chunks_exact(channels * size_of::<f32>()) {
            for (channel, sample) in channel_samples.iter_mut().zip(interleaved.chunks_exact(4)) {
                channel.push(f32::from_ne_bytes(
                    sample.try_into().expect("four-byte sample"),
                ));
            }
        }
    }

    fn classify_layout(layout: ffmpeg::ChannelLayout) -> AnalysisChannelLayout {
        let bits = layout.bits();
        if bits == ffmpeg::ChannelLayout::MONO.bits() {
            AnalysisChannelLayout::Mono
        } else if bits == ffmpeg::ChannelLayout::STEREO.bits() {
            AnalysisChannelLayout::Stereo
        } else if bits == ffmpeg::ChannelLayout::_5POINT1.bits()
            || bits == ffmpeg::ChannelLayout::_5POINT1_BACK.bits()
        {
            AnalysisChannelLayout::FivePointOne
        } else if bits == ffmpeg::ChannelLayout::_7POINT1.bits()
            || bits == ffmpeg::ChannelLayout::_7POINT1_WIDE.bits()
            || bits == ffmpeg::ChannelLayout::_7POINT1_WIDE_BACK.bits()
        {
            AnalysisChannelLayout::SevenPointOne
        } else {
            AnalysisChannelLayout::Unsupported
        }
    }

    fn resampler_for(
        decoded: &ffmpeg::frame::Audio,
    ) -> Result<ffmpeg::software::resampling::Context, AudioError> {
        decoded
            .resampler(
                ffmpeg::format::Sample::F32(ffmpeg::format::sample::Type::Packed),
                decoded.channel_layout(),
                ANALYSIS_SAMPLE_RATE,
            )
            .map_err(|error| AudioError(error.to_string()))
    }

    fn output_frame(
        context: &ffmpeg::software::resampling::Context,
        input_samples: usize,
    ) -> ffmpeg::frame::Audio {
        let delayed = context.delay().map_or(0, |delay| delay.input.max(0) as u64);
        let capacity = ((input_samples as u64 + delayed) * u64::from(context.output().rate))
            .div_ceil(u64::from(context.input().rate)) as usize;
        ffmpeg::frame::Audio::new(
            context.output().format,
            capacity,
            context.output().channel_layout,
        )
    }

    fn drain_decoder(
        decoder: &mut ffmpeg::decoder::Audio,
        resampler: &mut Option<ffmpeg::software::resampling::Context>,
        decoded: &mut ffmpeg::frame::Audio,
        converted: &mut ffmpeg::frame::Audio,
        channel_samples: &mut Vec<Vec<f32>>,
        channel_layout: &mut AnalysisChannelLayout,
    ) -> Result<(), AudioError> {
        while decoder.receive_frame(decoded).is_ok() {
            // A synthetic resampling layout does not establish source channel order.
            *channel_layout = classify_layout(decoded.channel_layout());
            if decoded.channel_layout().bits() == 0 {
                decoded.set_channel_layout(ffmpeg::ChannelLayout::default(i32::from(
                    decoded.channels(),
                )));
            }
            if resampler.is_none() {
                *resampler = Some(resampler_for(decoded)?);
            }
            *converted = output_frame(
                resampler.as_ref().expect("resampler initialized"),
                decoded.samples(),
            );
            resampler
                .as_mut()
                .expect("resampler initialized")
                .run(decoded, converted)
                .map_err(|error| AudioError(format!("resampling frame: {error}")))?;
            append_frame(converted, channel_samples);
        }
        Ok(())
    }

    /// Decodes any audio format supported by the dynamically linked FFmpeg installation.
    /// Decoded frames are resampled and downmixed directly into memory; no temporary files exist.
    pub fn decode_path(path: &Path) -> Result<AudioBuffer, AudioError> {
        decode_tagged(path).map(|(audio, _, _)| audio)
    }

    fn normalized(value: &str) -> String {
        value
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .to_lowercase()
    }

    fn trailing_id3(bytes: &[u8]) -> bool {
        bytes.windows(10).enumerate().rev().any(|(i, header)| {
            i > 0
                && &header[..3] == b"ID3"
                && matches!(header[3], 3 | 4)
                && header[6..].iter().all(|&b| b < 128)
                && header[6..]
                    .iter()
                    .fold(0usize, |size, &v| size * 128 + v as usize)
                    == bytes.len() - i - 10
        })
    }

    #[test]
    fn verifies_trailing_tag_boundary() {
        assert!(trailing_id3(b"audioID3\x03\0\0\0\0\0\x03tag"));
        assert!(!trailing_id3(b"audioID3\x03\0\0\0\0\0\x04tag"));
        assert!(!trailing_id3(b"ID3\x03\0\0\0\0\0\x03tag"));
    }

    pub(crate) fn decode_tagged(path: &Path) -> Result<(AudioBuffer, String, String), AudioError> {
        initialize()?;
        let mut input =
            ffmpeg::format::input(path).map_err(|error| AudioError(error.to_string()))?;
        let stream = input
            .streams()
            .best(ffmpeg::media::Type::Audio)
            .ok_or_else(|| AudioError("no audio stream".to_owned()))?;
        let stream_index = stream.index();
        let tag = |key: &str| {
            input
                .metadata()
                .iter()
                .chain(stream.metadata().iter())
                .filter(|(k, _)| k.eq_ignore_ascii_case(key))
                .map(|(_, v)| normalized(v))
                .find(|v| !v.is_empty())
        };
        let stem = path.file_stem().unwrap_or_default().to_string_lossy();
        let folder = path
            .parent()
            .and_then(Path::file_name)
            .unwrap_or_default()
            .to_string_lossy();
        let (by, name) = stem.split_once(" - ").unwrap_or((&folder, &stem));
        let artist = tag("artist")
            .or_else(|| tag("album_artist"))
            .unwrap_or_else(|| normalized(by));
        let title = tag("title").unwrap_or_else(|| normalized(name));
        let context = ffmpeg::codec::context::Context::from_parameters(stream.parameters())
            .map_err(|error| AudioError(error.to_string()))?;
        let mut decoder = context
            .decoder()
            .audio()
            .map_err(|error| AudioError(error.to_string()))?;
        let source_channels = decoder.channels();
        // Some containers do not expose a final sample format until decoding starts.
        let mut resampler = None;

        let mut decoded = ffmpeg::frame::Audio::empty();
        let mut converted = ffmpeg::frame::Audio::empty();
        let mut channel_samples = Vec::new();
        let mut channel_layout = AnalysisChannelLayout::Unsupported;
        let mut invalid_packets = 0;
        for (stream, packet) in input.packets() {
            if stream.index() != stream_index {
                continue;
            }
            match decoder.send_packet(&packet) {
                // Some files carry artwork or tags after the last audio packet.
                Ok(()) if invalid_packets > 1 => {
                    return Err(AudioError(
                        "multiple invalid packets inside audio stream".into(),
                    ));
                }
                Ok(()) => (),
                Err(ffmpeg::Error::InvalidData) => {
                    invalid_packets += 1;
                    continue;
                }
                Err(error) => return Err(AudioError(format!("sending packet: {error}"))),
            }
            drain_decoder(
                &mut decoder,
                &mut resampler,
                &mut decoded,
                &mut converted,
                &mut channel_samples,
                &mut channel_layout,
            )?;
        }
        decoder
            .send_eof()
            .map_err(|error| AudioError(format!("flushing decoder: {error}")))?;
        drain_decoder(
            &mut decoder,
            &mut resampler,
            &mut decoded,
            &mut converted,
            &mut channel_samples,
            &mut channel_layout,
        )?;
        if let Some(resampler) = resampler.as_mut() {
            // Drain actual output until empty; a delay estimate is not an EOF signal.
            loop {
                converted = ffmpeg::frame::Audio::new(
                    resampler.output().format,
                    4096,
                    resampler.output().channel_layout,
                );
                resampler
                    .flush(&mut converted)
                    .map_err(|error| AudioError(format!("flushing resampler: {error}")))?;
                if converted.samples() == 0 {
                    break;
                }
                append_frame(&converted, &mut channel_samples);
            }
        }
        if channel_samples.is_empty() || channel_samples[0].is_empty() {
            return Err(AudioError("audio stream produced no samples".to_owned()));
        }
        if invalid_packets > 0 {
            let seconds = channel_samples[0].len() as f64 / ANALYSIS_SAMPLE_RATE as f64;
            if seconds < 10.
                || (seconds + 1. < input.duration() as f64 / 1_000_000.
                    && !std::fs::read(path).is_ok_and(|bytes| trailing_id3(&bytes)))
            {
                return Err(AudioError("incomplete audio after invalid packet".into()));
            }
            eprintln!(
                "{}: skipped {invalid_packets} invalid packet(s) ({seconds:.2}s decoded)",
                path.display()
            );
        }
        let samples = (0..channel_samples[0].len())
            .map(|index| {
                channel_samples
                    .iter()
                    .map(|channel| channel[index])
                    .sum::<f32>()
                    / channel_samples.len() as f32
            })
            .collect();
        Ok((
            AudioBuffer {
                sample_rate: ANALYSIS_SAMPLE_RATE,
                source_channels,
                samples,
                channel_samples,
                channel_layout,
            },
            artist,
            title,
        ))
    }
}
