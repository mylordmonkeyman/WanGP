"""Bounded opt-in temporal chunking experiment for streamed MSR encoding."""

MIN_HEADROOM_BYTES = 6 << 30


def select_encode_chunk(request, *, capability, frames, width, height, available_bytes, streamed):
    """Return (chunk size, reason). Only the bounded SM70 workload is eligible."""
    if request not in ("4", "8"):
        raise ValueError("WAN2GP_LTX25_MSR_ENCODE_CHUNK must be 4 or 8")
    if request == "4":
        return 4, "default"
    if not streamed:
        return 4, "non_streamed"
    if capability != (7, 0):
        return 4, "not_sm70"
    if not (9 <= frames <= 81 and (frames - 1) % 8 == 0
            and width % 32 == height % 32 == 0
            and 0 < width * height <= 832 * 480):
        return 4, "geometry"
    if available_bytes < MIN_HEADROOM_BYTES:
        return 4, "headroom"
    return 8, "eligible"


def encode_chunks(frames, chunk_frames=4):
    if type(chunk_frames) is not int or chunk_frames not in (4, 8):
        raise ValueError("Only 4- or 8-frame streamed encoder chunks are supported")
    return [(0, 1)] + [(start, min(start + chunk_frames, frames))
                       for start in range(1, frames, chunk_frames)]
