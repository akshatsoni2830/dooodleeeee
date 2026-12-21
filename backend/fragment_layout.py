"""Conservative grouping of adjacent Paddle line fragments."""
Box = tuple[int, int, int, int]


def _same_row(a: Box, b: Box) -> bool:
    ha, hb = a[3] - a[1], b[3] - b[1]
    if min(ha, hb) <= 0 or max(ha, hb) > 1.6 * min(ha, hb):
        return False
    return (min(a[3], b[3]) - max(a[1], b[1]) >= 0.72 * min(ha, hb)
            and abs(a[1] + a[3] - b[1] - b[3]) <= 0.44 * min(ha, hb))


def _candidate(a: Box, b: Box) -> bool:
    return _same_row(a, b) and 0 <= b[0] - a[2] <= 0.55 * min(a[3] - a[1], b[3] - b[1])


def merge_paddle_fragments(boxes: list[Box]) -> list[Box]:
    """Keep Paddle order and only union closely aligned left-to-right neighbors."""
    if len(boxes) < 2 or len(boxes) > 300 or any(r <= l or b <= t for l, t, r, b in boxes):
        return boxes
    # Repeated gaps on separate rows may be a gutter rather than word spaces.
    pairs = [(a, b) for a in boxes for b in boxes if _candidate(a, b) and a[2] < b[0]]

    def is_gutter(x: float, height: int) -> bool:
        if any(left < x < right for left, _, right, _ in boxes):
            return False
        centers = sorted((a[1] + a[3]) / 2 for a, b in pairs if a[2] < x < b[0])
        rows = 0
        last = float("-inf")
        for center in centers:
            if center - last >= height * 0.65:
                rows += 1
                last = center
        return rows >= 2

    groups = [[boxes[0]]]
    for box in boxes[1:]:
        group = groups[-1]
        previous = group[-1]
        height = previous[3] - previous[1]
        if (_candidate(previous, box)
                and all(_same_row(member, box) for member in group)
                and not is_gutter((previous[2] + box[0]) / 2, height)):
            group.append(box)
        else:
            groups.append([box])
    return [(min(b[0] for b in group), min(b[1] for b in group),
             max(b[2] for b in group), max(b[3] for b in group)) for group in groups]
