from itertools import islice


def _stamp_ns(message):
    stamp = message.header.stamp
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def _order_by_stamp(queue):
    previous = _stamp_ns(queue[0])
    for message in islice(queue, 1, None):
        current = _stamp_ns(message)
        if current < previous:
            ordered = sorted(queue, key=_stamp_ns)
            queue.clear()
            queue.extend(ordered)
            return
        previous = current


def take_synchronized_frame(joints, color, miivii, depth=None):
    """Consume one aligned set of messages; return None if a stream is empty."""
    queues = [joints, color, miivii]
    if depth is not None:
        queues.append(depth)
    if not all(queues):
        return None

    # The collectors append in callback order, which need not match header
    # timestamps. Reorder only inverted buffers before choosing the cutoff.
    for queue in queues:
        _order_by_stamp(queue)

    # Match the slowest stream's newest sample. Every queue contains at
    # least one message at or after this timestamp.
    frame_time = min(_stamp_ns(queue[-1]) for queue in queues)
    for queue in queues:
        while _stamp_ns(queue[0]) < frame_time:
            queue.popleft()

    return (
        joints.popleft(),
        color.popleft(),
        miivii.popleft(),
        depth.popleft() if depth is not None else None,
    )
