//! Streaming `<think>...</think>` and `<tool_call>...</tool_call>` parser for Fish Thinker
//! (`clade:RFC-134`, mirroring `fish_duplex/rawtext.py`).

use serde::{Deserialize, Serialize};

/// Parsed structured tool call emitted by Fish Thinker.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedToolCall {
    /// Tool/function name.
    pub name: String,
    /// JSON-serialized arguments object.
    pub arguments: serde_json::Value,
}

/// Incremental event emitted while streaming raw Thinker text chunks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ThinkerStreamEvent {
    /// Internal reasoning text inside `<think>...</think>` (never spoken by TTS).
    ThinkingDelta(String),
    /// Speakable response text safe to feed directly into the sentence chunker + VoxCPM2.
    SpeakDelta(String),
    /// Completed structured tool call extracted from `<tool_call>...</tool_call>`.
    ToolCall(ParsedToolCall),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParserMode {
    Speak,
    Thinking,
    ToolCall,
}

/// Incremental streaming parser that separates `<think>` blocks, `<tool_call>` JSON payloads,
/// and speakable assistant text with minimal buffering latency.
#[derive(Debug, Default)]
pub struct ThinkerStreamParser {
    mode: Option<ParserMode>,
    buf: String,
    tool_buf: String,
}

const OPEN_THINK: &str = "<think>";
const CLOSE_THINK: &str = "</think>";
const OPEN_TOOL: &str = "<tool_call>";
const CLOSE_TOOL: &str = "</tool_call>";

impl ThinkerStreamParser {
    /// Creates a fresh parser starting in speakable text mode.
    #[must_use]
    pub fn new() -> Self {
        Self {
            mode: Some(ParserMode::Speak),
            buf: String::new(),
            tool_buf: String::new(),
        }
    }

    /// Feeds the next decoded text delta and returns all ready [`ThinkerStreamEvent`]s.
    pub fn push(&mut self, delta: &str) -> Vec<ThinkerStreamEvent> {
        self.buf.push_str(delta);
        self.drain(false)
    }

    /// Flushes any trailing buffered text when generation finishes.
    pub fn finish(&mut self) -> Vec<ThinkerStreamEvent> {
        self.drain(true)
    }

    fn drain(&mut self, eof: bool) -> Vec<ThinkerStreamEvent> {
        let mut events = Vec::new();
        loop {
            let mode = self.mode.unwrap_or(ParserMode::Speak);
            match mode {
                ParserMode::Speak => {
                    if let Some((pos, tag, next_mode)) = find_earliest_open(&self.buf) {
                        if pos > 0 {
                            events.push(ThinkerStreamEvent::SpeakDelta(self.buf[..pos].to_owned()));
                        }
                        self.buf.drain(..pos + tag.len());
                        self.mode = Some(next_mode);
                        if next_mode == ParserMode::ToolCall {
                            self.tool_buf.clear();
                        }
                        continue;
                    }
                    let keep = if eof {
                        0
                    } else {
                        trailing_tag_prefix_len(&self.buf, &[OPEN_THINK, OPEN_TOOL])
                    };
                    let emit_len = self.buf.len().saturating_sub(keep);
                    if emit_len > 0 {
                        let out: String = self.buf.drain(..emit_len).collect();
                        events.push(ThinkerStreamEvent::SpeakDelta(out));
                    }
                    break;
                }
                ParserMode::Thinking => {
                    if let Some(pos) = self.buf.find(CLOSE_THINK) {
                        if pos > 0 {
                            events.push(ThinkerStreamEvent::ThinkingDelta(
                                self.buf[..pos].to_owned(),
                            ));
                        }
                        self.buf.drain(..pos + CLOSE_THINK.len());
                        self.mode = Some(ParserMode::Speak);
                        continue;
                    }
                    let keep = if eof {
                        0
                    } else {
                        trailing_tag_prefix_len(&self.buf, &[CLOSE_THINK])
                    };
                    let emit_len = self.buf.len().saturating_sub(keep);
                    if emit_len > 0 {
                        let out: String = self.buf.drain(..emit_len).collect();
                        events.push(ThinkerStreamEvent::ThinkingDelta(out));
                    }
                    break;
                }
                ParserMode::ToolCall => {
                    if let Some(pos) = self.buf.find(CLOSE_TOOL) {
                        self.tool_buf.push_str(&self.buf[..pos]);
                        self.buf.drain(..pos + CLOSE_TOOL.len());
                        self.mode = Some(ParserMode::Speak);
                        if let Some(call) = parse_tool_call_payload(&self.tool_buf) {
                            events.push(ThinkerStreamEvent::ToolCall(call));
                        }
                        self.tool_buf.clear();
                        continue;
                    }
                    let keep = if eof {
                        0
                    } else {
                        trailing_tag_prefix_len(&self.buf, &[CLOSE_TOOL])
                    };
                    let take_len = self.buf.len().saturating_sub(keep);
                    if take_len > 0 {
                        self.tool_buf.push_str(&self.buf[..take_len]);
                        self.buf.drain(..take_len);
                    }
                    if eof && !self.tool_buf.trim().is_empty() {
                        if let Some(call) = parse_tool_call_payload(&self.tool_buf) {
                            events.push(ThinkerStreamEvent::ToolCall(call));
                        }
                        self.tool_buf.clear();
                    }
                    break;
                }
            }
        }
        events
    }
}

fn find_earliest_open(s: &str) -> Option<(usize, &'static str, ParserMode)> {
    let t_pos = s
        .find(OPEN_THINK)
        .map(|p| (p, OPEN_THINK, ParserMode::Thinking));
    let c_pos = s
        .find(OPEN_TOOL)
        .map(|p| (p, OPEN_TOOL, ParserMode::ToolCall));
    match (t_pos, c_pos) {
        (Some(a), Some(b)) => Some(if a.0 <= b.0 { a } else { b }),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

fn trailing_tag_prefix_len(s: &str, tags: &[&str]) -> usize {
    let mut max_keep = 0_usize;
    for &tag in tags {
        let max_check = s.len().min(tag.len().saturating_sub(1));
        for len in 1..=max_check {
            if s.is_char_boundary(s.len() - len) && s.ends_with(&tag[..len]) {
                max_keep = max_keep.max(len);
            }
        }
    }
    max_keep
}

fn parse_tool_call_payload(raw: &str) -> Option<ParsedToolCall> {
    let trimmed = raw.trim();
    let v: serde_json::Value = serde_json::from_str(trimmed).ok()?;
    let name = v.get("name")?.as_str()?.to_owned();
    let arguments = v
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| serde_json::json!({}));
    Some(ParsedToolCall { name, arguments })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_separate_thinking_speakable_and_tool_calls_across_chunk_boundaries() {
        let mut p = ThinkerStreamParser::new();
        let chunks = [
            "<thi",
            "nk>Checking the weather",
            "</thi",
            "nk>Sure, let me check.",
            "<tool_",
            "call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"SF\"}}</tool_call>",
            " One moment.",
        ];
        let mut thinking = String::new();
        let mut speak = String::new();
        let mut calls = Vec::new();
        for ch in chunks {
            for ev in p.push(ch) {
                match ev {
                    ThinkerStreamEvent::ThinkingDelta(s) => thinking.push_str(&s),
                    ThinkerStreamEvent::SpeakDelta(s) => speak.push_str(&s),
                    ThinkerStreamEvent::ToolCall(c) => calls.push(c),
                }
            }
        }
        for ev in p.finish() {
            match ev {
                ThinkerStreamEvent::ThinkingDelta(s) => thinking.push_str(&s),
                ThinkerStreamEvent::SpeakDelta(s) => speak.push_str(&s),
                ThinkerStreamEvent::ToolCall(c) => calls.push(c),
            }
        }
        assert_eq!(thinking, "Checking the weather");
        assert_eq!(speak, "Sure, let me check. One moment.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments["city"], "SF");
    }
}
