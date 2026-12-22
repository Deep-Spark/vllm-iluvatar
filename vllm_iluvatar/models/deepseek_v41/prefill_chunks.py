"""Chunk sizes for the opt-in equal-rank DP8/EP8 prefill experiment."""


def prefill_chunks(tokens, large, small_mode):
    if tokens % 32 or not 1024 <= tokens <= 32768:
        return ()
    if small_mode == "legacy" and 4096 <= tokens <= 4608:
        return ()
    if tokens <= 4608:
        if tokens > 2560 and small_mode == "two":
            first = tokens // 512 * 256
            return (first, tokens - first)
        return (tokens,)
    if tokens <= 8192:
        return ()  # Keep the deployed 8K two-half implementation.
    # Repeat the 16K schedule for 32K, scaling boundaries on 32-token
    # tiles for tail batches. Every shard fits the configured IPC capacity.
    remaining = tokens
    result = []
    while remaining:
        length = min(remaining, 16384)
        boundary = previous = 0
        for width in large:
            boundary += width
            end = (length // 32 * boundary // 16384) * 32
            if end > previous:
                result.append(end - previous)
            previous = end
        remaining -= length
    return tuple(result)
