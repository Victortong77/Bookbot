"""
app.py
------
Graphical interface for BookBot (Gradio). Two tabs:
  1. Chat with BookBot: the conversational, proactive recommender.
  2. Pick Books: choose favorites from a list, adjust the blend between
     "similar books" and "readers like you", and see results in a table.

Run: python app.py  (or run the last cells of the Colab notebook)
"""

import gradio as gr
import pandas as pd

from chatbot import BookBot
from recommender import BookRecommender, download_data

rec = BookRecommender(data_dir=download_data()).fit()

# Book choices for the dropdown: the 2,000 most-rated titles
TOP_TITLES = rec.books.sort_values("ratings_count", ascending=False)["title"].head(2000).tolist()


def new_session():
    """Each browser session gets its own BookBot (its own reading list)."""
    bot = BookBot(rec)
    return bot, [{"role": "assistant", "content": bot.opening()}]


def chat_step(message, history, bot):
    history = history + [{"role": "user", "content": message},
                         {"role": "assistant", "content": bot.respond(message)}]
    return "", history, bot


def pick_books(titles, blend, variety):
    if not titles:
        return pd.DataFrame({"Tip": ["Choose at least one book you liked."]})
    liked = [rec.title_lookup[t.lower()] for t in titles]
    recs = rec.recommend(liked, n=10, alpha=blend, variety=variety)
    return pd.DataFrame({
        "#": range(1, len(recs) + 1),
        "Recommended book": [r["book"] for r in recs],
        "Why": [rec.explain(r) for r in recs],
        "Similar tags": [round(r["content_score"], 2) for r in recs],
        "Similar readers": [round(r["collab_score"], 2) for r in recs],
    })


with gr.Blocks(title="BookBot") as demo:
    gr.Markdown("# BookBot: AI Book Recommendations\n"
                "A hybrid recommender (content-based + collaborative filtering) trained on "
                "6 million Goodreads ratings from the goodbooks-10k dataset.")
    with gr.Tab("Chat with BookBot"):
        bot_state = gr.State()
        chatbox = gr.Chatbot(height=420)
        msg = gr.Textbox(placeholder="Try: I liked The Hunger Games and Pride and Prejudice",
                         label="Your message")
        gr.Examples(["I liked Gone Girl and The Martian", "more", "why 1",
                     "books like The Hobbit", "best mystery books", "help"], inputs=msg)
        demo.load(new_session, outputs=[bot_state, chatbox])
        msg.submit(chat_step, [msg, chatbox, bot_state], [msg, chatbox, bot_state])
    with gr.Tab("Pick Books"):
        books_in = gr.Dropdown(TOP_TITLES, multiselect=True, label="Books you liked")
        blend = gr.Slider(0, 1, value=0.3, step=0.1,
                          label="Blend: 0 = similar books (tags), 1 = readers like you (ratings)")
        variety = gr.Checkbox(value=True, label="Variety (one book per series)")
        go = gr.Button("Recommend", variant="primary")
        table = gr.Dataframe(wrap=True)
        go.click(pick_books, [books_in, blend, variety], table)

if __name__ == "__main__":
    demo.launch(share=True)
