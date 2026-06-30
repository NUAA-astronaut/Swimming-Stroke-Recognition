def loso_split(
    X,
    y,
    subjects,
    test_subject
):

    train_mask=subjects!=test_subject

    test_mask=subjects==test_subject

    return (
        X[train_mask],
        y[train_mask],
        X[test_mask],
        y[test_mask]
    )