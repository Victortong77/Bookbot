"""
chatbot.py
----------
BookBot: a conversational front end for the hybrid book recommender.

Foundation: the intent-matching design of RuleBot, my rule-based chatbot
from earlier in this course (input validation -> regex intents -> reply ->
fallback). New for this project:
  * intents for liking books, getting recommendations, asking "why",
    browsing a genre, and managing a reading list
  * session memory, so recommendations improve as the user shares more
  * proactive behavior: BookBot volunteers a suggestion as soon as it learns
    something new, instead of waiting to be asked
  * fallbacks that follow Microsoft's CUX Guide: rephrase, then options,
    and "did you mean" suggestions for book titles
"""

import random
import re

MAX_INPUT_LENGTH = 300

# Intent patterns, checked in order (first match wins).
INTENTS = [
    ("reset",     r"^(reset|start over|clear( my)?( list)?)\b"),
    ("help",      r"\b(help|what can you do|commands|menu)\b"),
    ("why",       r"^why\b(?:\s+(?:#|number\s*)?(?P<num>\d+)|\s+(?P<title>.+))?"),
    ("similar",   r"\b(?:similar to|books? like|more like)\s+(?P<title>.+)"),
    ("remove",    r"^(?:remove|forget|i didn'?t like|i did not like)\s+(?P<title>.+)"),
    ("like",      r"^(?:i\s+)?(?:really\s+)?(?:like|liked|love|loved|enjoyed|read|add)\s+(?P<titles>.+)"),
    ("genre",     r"\b(?:best|top|popular|good|recommend(?: me)?(?: some| a)?)\s+(?P<tag>[a-z][a-z\- ]+?)\s+(?:books?|novels?)\b"),
    ("popular",   r"\b(popular|top books|best books|bestsellers?|trending)\b"),
    ("recommend", r"\b(recommend|suggest|what should i read|more|another|surprise me)\b"),
    ("list",      r"\b(my (list|books)|what (have i|did i) (like|liked|read))\b"),
    ("greeting",  r"^(hi|hello|hey|good (morning|afternoon|evening))\b"),
    ("thanks",    r"^(thanks|thank you|thx)\b"),
    ("goodbye",   r"^(bye|goodbye|exit|quit)\b"),
]

FALLBACKS = [
    "Sorry, I didn't catch that. Could you say it another way? For example: 'I liked Gone Girl'.",
    "I'm still not sure what you mean. You can tell me a book you liked, ask for 'popular fantasy books', or type 'help'.",
]


def clean_input(text):
    """Return (cleaned_text, error_message)."""
    if text is None:
        return "", "I didn't receive anything. Tell me a book you liked!"
    text = str(text).strip()
    if not text:
        return "", "Your message was empty. Try 'I liked The Hunger Games'."
    if len(text) > MAX_INPUT_LENGTH:
        return "", f"That message is too long (max {MAX_INPUT_LENGTH} characters)."
    if not re.search(r"[A-Za-z0-9]", text):
        return "", "I only see symbols there. Could you use words?"
    return re.sub(r"\s+", " ", text), None


def classify(text):
    """Return (intent, match) for the first matching pattern, or (None, None)."""
    low = text.lower()
    for name, pattern in INTENTS:
        m = re.search(pattern, low)
        if m:
            return name, m
    return None, None


def split_titles(text):
    """'Dune, Emma and The Hobbit' -> ['Dune', 'Emma', 'The Hobbit']"""
    parts = re.split(r",|;|\band\b|&|\+", text)
    return [p.strip(" .!?\"'") for p in parts if p.strip(" .!?\"'")]


class BookBot:
    """One conversation with one user (keeps their reading list in memory)."""

    def __init__(self, recommender, seed=None):
        self.rec = recommender
        self.liked = []        # book indexes the user liked
        self.shown = set()     # books already recommended (so "more" gives new ones)
        self.last = []         # most recent recommendation list (for "why #2")
        self.misses = 0        # consecutive messages BookBot didn't understand
        self.random = random.Random(seed)

    # ---- helpers ----------------------------------------------------------
    def _format(self, recs, intro):
        self.last = recs
        self.shown.update(r["index"] for r in recs)
        lines = [intro]
        for k, r in enumerate(recs, 1):
            lines.append(f"  {k}. {r['book']}: {self.rec.explain(r)}")
        return "\n".join(lines)

    def _recommend(self, intro="Here are my picks for you:"):
        recs = self.rec.recommend(self.liked, n=5, exclude=self.shown)
        if not recs:
            return "I've run out of new ideas for now. Tell me another book you liked!"
        return self._format(recs, intro) + "\nWant more? Type 'more', or ask 'why 1' to see my reasoning."

    # ---- main entry point -------------------------------------------------
    def opening(self):
        """Proactive greeting: offer something useful before the user asks."""
        picks = self.rec.popular(n=3)
        self.shown.update(p["index"] for p in picks)
        names = "; ".join(p["book"] for p in picks)
        return ("Hi, I'm BookBot! Tell me a book you enjoyed and I'll find your next read. "
                f"Not sure where to start? Readers love these right now: {names}.")

    def respond(self, message):
        text, error = clean_input(message)
        if error:
            return error
        intent, m = classify(text)
        if intent is not None:
            self.misses = 0

        if intent == "greeting":
            return "Hello! Tell me a book you liked, for example 'I loved Pride and Prejudice'."
        if intent == "help":
            return ("Here's what I can do:\n"
                    "  - Learn your taste: 'I liked Gone Girl and The Martian'\n"
                    "  - Recommend books: 'recommend' or 'more'\n"
                    "  - Find similar books: 'books like The Hobbit'\n"
                    "  - Browse a genre: 'best mystery books'\n"
                    "  - Explain a pick: 'why 2'\n"
                    "  - Manage your list: 'my list', 'remove Gone Girl', 'reset'")
        if intent == "like":
            return self._handle_like(text[m.start("titles"):m.end("titles")])
        if intent == "remove":
            idx = self.rec.find_book(text[m.start("title"):m.end("title")])
            if idx is None or idx not in self.liked:
                return "That book isn't on your list. Type 'my list' to see it."
            self.liked.remove(idx)
            return f"Removed {self.rec.describe(idx)} from your list."
        if intent == "similar":
            idx = self.rec.find_book(text[m.start("title"):m.end("title")])
            if idx is None:
                return "I couldn't find that book. Check the title and try again?"
            recs = self.rec.recommend([idx], n=5, exclude=self.shown | set(self.liked))
            return self._format(recs, f"Books like {self.rec.describe(idx)}:")
        if intent == "genre":
            tag = m.group("tag").strip()
            recs = self.rec.popular(n=5, tag=tag, exclude=self.shown | set(self.liked))
            if not recs:
                return f"I don't know the genre '{tag}'. Try fantasy, mystery, romance, science-fiction, or history."
            return self._format(recs, f"Top-rated {tag} books:")
        if intent == "popular":
            recs = self.rec.popular(n=5, exclude=self.shown | set(self.liked))
            return self._format(recs, "The most loved books right now:")
        if intent == "recommend":
            if not self.liked:
                return ("I don't know your taste yet. Tell me one or two books you liked, "
                        "or ask for 'popular books' to start.")
            return self._recommend()
        if intent == "why":
            return self._handle_why(m)
        if intent == "list":
            if not self.liked:
                return "Your list is empty. Tell me a book you liked!"
            return "Books you've told me you liked:\n" + "\n".join(
                f"  - {self.rec.describe(i)}" for i in self.liked)
        if intent == "reset":
            self.__init__(self.rec)
            return "Done, I've cleared your list. What's a book you've enjoyed?"
        if intent == "thanks":
            return "Happy reading! Want another suggestion? Just type 'more'."
        if intent == "goodbye":
            return "Goodbye, and happy reading!"

        # No rule matched: maybe the user just typed a book title.
        idx = self.rec.find_book(text)
        if idx is not None:
            return (f"Did you mean {self.rec.describe(idx)}? "
                    f"Say 'I liked {self.rec.books.at[idx, 'title'].split(' (')[0]}' and I'll use it.")
        reply = FALLBACKS[min(self.misses, len(FALLBACKS) - 1)]
        self.misses += 1
        return reply

    def _handle_like(self, titles_text):
        found, missing = [], []
        for t in split_titles(titles_text):
            idx = self.rec.find_book(t)
            if idx is None:
                missing.append(t)
            elif idx not in self.liked:
                self.liked.append(idx)
                found.append(idx)
        parts = []
        if found:
            parts.append("Got it! Added " + "; ".join(self.rec.describe(i) for i in found) + ".")
        if missing:
            parts.append("I couldn't find: " + ", ".join(missing) + ". Check the spelling?")
        if found:
            # Proactive: don't wait to be asked; offer the best match right away.
            top = self.rec.recommend(self.liked, n=1, exclude=self.shown)
            if top:
                self.last = top
                self.shown.add(top[0]["index"])
                parts.append(f"Based on that, I think you'd enjoy {top[0]['book']}, "
                             f"{self.rec.explain(top[0])}. Type 'more' for more ideas.")
        return " ".join(parts) or "Which book did you like?"

    def _handle_why(self, m):
        if not self.last:
            return "Ask me for a recommendation first, then I can explain it."
        if m.group("num"):
            k = int(m.group("num"))
            if not 1 <= k <= len(self.last):
                return f"Pick a number from 1 to {len(self.last)}."
            r = self.last[k - 1]
        else:
            r = self.last[0]
        detail = (f"(tag similarity {r['content_score']:.2f}, reader-taste similarity {r['collab_score']:.2f})"
                  if r["because"] else "")
        return f"I suggested {r['book']} {self.rec.explain(r)}. {detail}".strip()


def chat(recommender):
    """Console version of BookBot."""
    bot = BookBot(recommender)
    print("BookBot:", bot.opening())
    while True:
        try:
            msg = input("You: ")
        except (EOFError, KeyboardInterrupt):
            print("\nBookBot: Goodbye!")
            break
        print("BookBot:", bot.respond(msg))
        if classify(clean_input(msg)[0])[0] == "goodbye":
            break


if __name__ == "__main__":
    from recommender import BookRecommender, download_data
    chat(BookRecommender(data_dir=download_data()).fit())
