history_data = []

def save_history(username, prediction):

    history_data.append({
        "username": username,
        "prediction": prediction
    })


def get_history(username):

    return [
        h for h in history_data
        if h["username"] == username
    ]