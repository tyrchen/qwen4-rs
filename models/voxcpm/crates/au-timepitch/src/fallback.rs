//! Portable pure-Rust fallback time-stretch/resampler used on non-macOS platforms (e.g. Linux
//! CUDA hosts) where Apple `AudioToolbox.framework` is unavailable.

use crate::{AuTimePitchError, MAX_PITCH_SEMITONES, MAX_SPEED, MIN_PITCH_SEMITONES, MIN_SPEED};

/// Portable streaming time-scale processor for non-macOS hosts.
#[derive(Debug)]
pub struct AuTimePitch {
    speed: f32,
    passthrough: bool,
    buf: Vec<f32>,
    phase: f64,
}

impl AuTimePitch {
    /// Creates a new portable time-pitch processor validating the same parameter bounds as macOS
    /// `AUNewTimePitch`.
    ///
    /// # Errors
    /// Returns [`AuTimePitchError::InvalidParameter`] when `sample_rate`, `speed`, or
    /// `pitch_semitones` is out of range.
    pub fn new(
        sample_rate: u32,
        speed: f32,
        _preserve_pitch: bool,
        pitch_semitones: f32,
    ) -> Result<Self, AuTimePitchError> {
        if sample_rate == 0 {
            return Err(AuTimePitchError::InvalidParameter(
                "sample_rate must be > 0".into(),
            ));
        }
        if !speed.is_finite() || !(MIN_SPEED..=MAX_SPEED).contains(&speed) {
            return Err(AuTimePitchError::InvalidParameter(format!(
                "speed must be finite and in {MIN_SPEED}..={MAX_SPEED}, got {speed}"
            )));
        }
        if !pitch_semitones.is_finite()
            || !(MIN_PITCH_SEMITONES..=MAX_PITCH_SEMITONES).contains(&pitch_semitones)
        {
            return Err(AuTimePitchError::InvalidParameter(format!(
                "pitch_semitones must be finite and in \
                 {MIN_PITCH_SEMITONES}..={MAX_PITCH_SEMITONES}, got {pitch_semitones}"
            )));
        }
        let passthrough = (speed - 1.0).abs() < 1e-3 && pitch_semitones.abs() < 1e-3;
        Ok(Self {
            speed,
            passthrough,
            buf: Vec::new(),
            phase: 0.0,
        })
    }

    /// Returns `true` when neither time-stretching nor pitch shifting is active.
    #[must_use]
    pub const fn is_passthrough(&self) -> bool {
        self.passthrough
    }

    /// Pushes mono `f32` PCM samples and returns resampled output.
    ///
    /// # Errors
    /// Never fails on the portable fallback path.
    pub fn push(&mut self, chunk: &[f32]) -> Result<Vec<f32>, AuTimePitchError> {
        if chunk.is_empty() {
            return Ok(Vec::new());
        }
        if self.passthrough {
            return Ok(chunk.to_vec());
        }
        self.buf.extend_from_slice(chunk);
        let step = f64::from(self.speed);
        let mut out = Vec::new();
        while self.phase + 1.0 < self.buf.len() as f64 {
            let idx = self.phase as usize;
            let frac = (self.phase - idx as f64) as f32;
            let s0 = self.buf[idx];
            let s1 = self.buf[idx + 1];
            out.push(s0 + (s1 - s0) * frac);
            self.phase += step;
        }
        let consumed = self.phase.floor() as usize;
        if consumed > 0 && consumed < self.buf.len() {
            self.buf.drain(..consumed);
            self.phase -= consumed as f64;
        }
        Ok(out)
    }

    /// Flushes remaining buffered samples.
    ///
    /// # Errors
    /// Never fails on the portable fallback path.
    pub fn finish(&mut self) -> Result<Vec<f32>, AuTimePitchError> {
        if self.passthrough || self.buf.is_empty() {
            self.buf.clear();
            self.phase = 0.0;
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        let step = f64::from(self.speed);
        while self.phase < self.buf.len() as f64 {
            let idx = (self.phase as usize).min(self.buf.len() - 1);
            let next = (idx + 1).min(self.buf.len() - 1);
            let frac = (self.phase - idx as f64).clamp(0.0, 1.0) as f32;
            out.push(self.buf[idx] + (self.buf[next] - self.buf[idx]) * frac);
            self.phase += step;
        }
        self.buf.clear();
        self.phase = 0.0;
        Ok(out)
    }
}
