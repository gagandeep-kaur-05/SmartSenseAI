def chatbot_response(message):

    message = message.lower()

    if "stress" in message:

        return "Try meditation, proper sleep, and short study breaks."

    elif "anxiety" in message:

        return "Deep breathing and talking to trusted people can help reduce anxiety."

    elif "sleep" in message:

        return "Maintain a fixed sleep schedule and avoid screens before bed."

    elif "sad" in message:

        return "Remember that difficult phases pass. Stay connected with supportive people."

    else:

        return "I'm here to support your wellness journey 💚"