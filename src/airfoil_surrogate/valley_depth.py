def valley_depth(cl) -> float:
    cl = np.asarray(cl, float)
    if cl.size < 3:
        return 0.0
    left  = np.maximum.accumulate(cl)
    right = np.maximum.accumulate(cl[::-1])[::-1]
    return float(np.max(np.minimum(left, right) - cl))