"""Which hits come back and in what order."""
from ._shared import parse_time

ORDER = 70


def register(index, search) -> None:
    search.add_argument("-k", type=int, default=5)
    search.add_argument("--mode", default="auto", choices=["auto", "visual", "speech", "text", "hybrid"])
    search.add_argument("--sort", default="score", choices=["score", "time"],
                        help="sort results by score (default) or time (chronological)")
    search.add_argument("--video", dest="videos", action="append", metavar="NAME_OR_GLOB",
                        help="restrict results to matching videos, e.g. --video lecture1.mp4 "
                             "or --video 'lecture*' (repeat)")
    search.add_argument("--speaker", dest="speakers", action="append", metavar="LABEL",
                        help="restrict results to one speaker, e.g. --speaker SPEAKER_00 (repeat); "
                             "the index must have been built with --transcribe --diarize")
    search.add_argument("--top-per-video", type=int, metavar="N", help="return at most N hits per video")
    search.add_argument("--window", type=float, default=3.0, metavar="SECONDS",
                        help="merge hits from the same video within SECONDS (default: 3)")
    search.add_argument("--from", dest="t_from", type=parse_time, metavar="TIME",
                        help="only show hits at/after TIME, e.g. 90 or 1:30")
    search.add_argument("--to", dest="t_to", type=parse_time, metavar="TIME",
                        help="only show hits at/before TIME, e.g. 300 or 5:00")
