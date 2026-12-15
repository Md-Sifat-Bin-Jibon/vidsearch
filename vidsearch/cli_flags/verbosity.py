"""How much VidSearch says about what it is doing. Applies to both commands."""

ORDER = 95


def register(index, search) -> None:
    for parser in (index, search):
        group = parser.add_mutually_exclusive_group()
        group.add_argument("-q", "--quiet", action="store_true", help="only show warnings and errors")
        group.add_argument("-v", "--verbose", action="store_true", help="also show debug details")
