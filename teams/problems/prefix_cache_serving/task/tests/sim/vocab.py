"""The toy model's vocabulary: token id -> bytes. Some tokens are pieces of one UTF-8 character, so a
character can arrive over two or three tokens, and a lone piece is not valid UTF-8 on its own."""

TOKENS = [
    b" ", b"the", b" the", b"cache", b" cache", b"kv", b" kv", b"GPU", b" GPU", b"tok", b"en", b"s",
    b".", b",", b"\n", b"\n\n", b"E", b"N", b"D", b"EN", b"ND", b"END", b"caf", b"\xc3", b"\xa9", b"\xc3\xa9",
    b"\xe2", b"\x86", b"\x92", b"\xe2\x86", b"\x86\x92", b"\xf0\x9f", b"\x9a\x80", b"\xf0", b"\x9f\x9a",
    b"\x80", b"!", b"?", b"ok", b"no", b"<", b"/", b">", b"</", b"s>",
]
V = len(TOKENS)
