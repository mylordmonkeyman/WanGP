# Direct window output experiment

Add `WAN2GP_LTX25_MSR_DIRECT=1` to the existing opt-in
`WAN2GP_LTX25_MSR_CHAIN=1` CLI benchmark. Default behavior is unchanged.

The original T2V video is still saved and decoded exactly as in the
qualified chain, so the motion maps, conditioning inputs and MSR schedule
are unchanged. The new output hook applies only to the bounded single
window MSR tasks. After normal video conversion to uint8 RGB, it bypasses
intermediate MP4 encoding, audio muxing, and re-decoding. Only retained
frames are converted to YUV420P. The existing overlap fusion and final
lossless MP4 encoder are reused, with original audio stream copied.

This removes a lossy CRF 8 H.264 round trip, so refined pixels are expected
to differ slightly from the prior output even if inference is identical.
It does NOT omit audio from the transformer computation. No scheduler,
precision, model, LoRA or frame budget changes. It keeps roughly 68–79 MB
of recovered YUV frames in RAM rather than full intermediate MP4 files.
The original clip, final clip, and benchmark JSON remain on disk.

The sink is removed in a finally block. Unmatched/duplicate windows,
unexpected geometry/FPS, unsupported postprocessing, or missing output
fail rather than silently fall back. Check exactly three
[LTX25_MSR_DIRECT] markers and one checkpoint load. GPU performance and
visual parity with the earlier chain remain to be qualified.

Compare `total_wall_seconds - source_wall_seconds` against 142.99 s
from the retained-model MP4-based chain. Capture time is included in the
MSR queue time. The old path remains available by omitting the direct flag.
