def preprocess(df):

    df.drop_duplicates(inplace=True)

    selected_features = [
        'anxiety_level',
        'self_esteem',
        'mental_health_history',
        'depression',
        'sleep_quality',
        'academic_performance',
        'study_load',
        'future_career_concerns',
        'social_support',
        'peer_pressure'
    ]

    X = df[selected_features]

    y = df["stress_level"]

    return X, y