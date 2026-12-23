"""How results are printed and what files they are written to."""

ORDER = 80


def register(index, search) -> None:
    search.add_argument("--json", action="store_true")
    search.add_argument("--json-thumbs", action="store_true",
                        help="with --json, add a small base64 JPEG thumbnail to each hit")
    search.add_argument("--format", metavar="TEMPLATE",
                        help="print one line per hit from a template, e.g. \"{time} {video} {score}\". "
                             "Fields: time, seconds, video, path, score, source, text")
    search.add_argument("--html", help="write an HTML report with thumbnails to this path")
    search.add_argument("--export", metavar="DIR",
                        help="cut a +/-3s clip around each hit into DIR (needs ffmpeg)")
    search.add_argument("--no-links", action="store_true",
                        help="do not print clickable file links in terminal output")
    search.add_argument("--no-color", action="store_true",
                        help="print plain ASCII score bars and no emoji source tags (NO_COLOR does the same)")
    search.add_argument("--csv", metavar="PATH", help="also write the results as CSV to this path")
    search.add_argument("--srt", metavar="PATH",
                        help="also write the results as SRT chapter entries to this path")
