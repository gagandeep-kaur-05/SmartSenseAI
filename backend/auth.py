users = {}

def signup(username, password):

    if username in users:
        return False

    users[username] = password

    return True


def login(username, password):

    if username in users and users[username] == password:
        return True

    return False