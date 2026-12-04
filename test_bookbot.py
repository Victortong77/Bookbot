"""
test_bookbot.py
---------------
Runs BookBot through every intent and every type of malformed input and
counts runtime errors. Run with:  python test_bookbot.py
"""

from chatbot import BookBot
from recommender import BookRecommender, download_data

TEST_MESSAGES = [
    "hello", "help",
    "I liked Gone Girl and The Martian",      # like (two books) + proactive pick
    "more", "why 2", "why 9",                 # recommend, explain, bad number
    "books like The Hobbit",                  # similar
    "best fantasy books", "best underwater-basket books",   # genre, unknown genre
    "popular", "my list", "remove Gone Girl",
    "I liked Harrry Poter",                   # typo
    "the great gatsby",                       # bare title -> "did you mean"
    "asdfgh", "qwerty",                       # fallback 1 and 2
    "", "   ", "?!?!", "x" * 400, None,       # malformed input
    "reset", "recommend",                     # cold start after reset
    "thanks", "bye",
]


def main():
    rec = BookRecommender(data_dir=download_data()).fit()
    bot = BookBot(rec, seed=1)
    print("BookBot:", bot.opening(), "\n")
    errors = 0
    for msg in TEST_MESSAGES:
        shown = repr(msg) if msg is None or len(str(msg)) < 40 else repr(str(msg)[:20] + "...")
        try:
            print(f"You: {shown}\nBookBot: {bot.respond(msg)}\n")
        except Exception as exc:  # any exception here is a runtime error
            errors += 1
            print(f"You: {shown}\nERROR: {exc}\n")
    print(f"Tests: {len(TEST_MESSAGES)} messages, {errors} runtime errors.")


if __name__ == "__main__":
    main()
