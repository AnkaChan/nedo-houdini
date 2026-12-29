"""One real-time ride followed by a separate real-time view of the same brake."""

PULL = 648
FRAMES = PULL + 163
FPS = 60
STILL = FPS
PUSH = 90
LOCK = 360
RING = LOCK
RING_END = 600
INSET = 600
HAND_END = 864
HAND_BOX = (1100, 518, 1292, 626)
REPLAY = STILL + FRAMES - 1
PREROLL = 168
SPLIT = REPLAY + 120
LAST = REPLAY + FRAMES - 1 - (PULL - PREROLL)
LENGTH = 21 * FPS


def sample(i):
    """Both angles advance one 60 Hz simulation sample per frame."""
    if i < REPLAY:
        return max(0, i - STILL)
    return min(FRAMES - 1, PULL - PREROLL + i - REPLAY)


def cameras(i):
    if i < REPLAY:
        yield 0
        if RING <= i < RING_END:
            yield 4
        if INSET <= i < HAND_END:
            yield 1
    else:
        yield 2
        yield 3
