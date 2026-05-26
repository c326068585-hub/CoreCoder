def capitalize_words(text):
    """Capitalize the first letter of each word."""
    return " ".join(word.capitalize() for word in text.split())


# TODO: implement reverse_words(text) that reverses the order of words


if __name__ == "__main__":
    print(capitalize_words("hello world"))
    print(reverse_words("hello world"))
