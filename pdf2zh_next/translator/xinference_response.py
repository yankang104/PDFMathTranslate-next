"""Decode Xinference chat choices in both direct and pooled transports."""


def decoder_cache_params() -> dict[str, int]:
    return {"xinference_decoder": 2}


def xinference_content(choice: dict) -> str:
    content = choice["message"]["content"] or ""
    # A generic finish_reason of 'stop' does not identify a delimiter.
    stop_sequence = choice.get("stop_sequence")
    if stop_sequence:
        content = content.rstrip().removesuffix(stop_sequence)
    content = content.strip()
    if not content:
        raise ValueError("Xinference returned no translation text")
    return content
