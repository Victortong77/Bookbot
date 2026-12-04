# BookBot – AI Book Recommendation System (MSAI-631)

BookBot recommends books through a **chatbot** and a **point-and-click GUI**. It is a
**hybrid recommender** trained on 6 million Goodreads ratings:

| Technique | What it does |
|---|---|
| Popularity (cold start) | Weighted rating for new users with no history |
| Content-based filtering | Books with similar reader tags (TF-IDF + cosine similarity) |
| Collaborative filtering | Matrix factorization (truncated SVD) of the user × book ratings |
| Hybrid | Blends both, plus a small popularity boost; explains every pick |

## Credits / foundation
- **Dataset:** goodbooks-10k by Zygmunt Zając (2017), https://github.com/zygmuntz/goodbooks-10k
  (10,000 books, ~6M ratings, reader tags). Downloaded automatically on first run.
- **Chatbot foundation:** my own *RuleBot* from the earlier "Prototype Simple Traditional
  Chatbot" project in this course. Its design (input validation → regex intents → reply →
  fallback) is reused in `chatbot.py` and extended for recommendations.
- **Methods:** content-based and collaborative filtering as described in Google's Machine
  Learning course on Recommendation Systems and Ricci et al. (2015); conversational
  fallbacks follow Microsoft's Conversational User Experience Guide.
- **Libraries:** pandas, NumPy, SciPy, scikit-learn, Gradio.

## What I changed / added
1. Hybrid of content-based + collaborative filtering with a tuned blend.
2. Explanations for every recommendation ("because you liked X, both: mystery, thriller").
3. Variety rules: one book per series, no spin-offs of books you already liked, and picks
   balanced across all the books you liked.
4. A conversational interface (BookBot) with session memory and **proactive** suggestions.
5. A GUI with a blend slider (similar books ↔ readers like you).
6. An offline evaluation (`evaluate.py`) comparing every method.

## Files
| File | Purpose |
|---|---|
| `recommender.py` | Data loading and the hybrid recommender |
| `chatbot.py` | BookBot conversational agent (console version included) |
| `app.py` | Gradio GUI with "Chat with BookBot" and "Pick Books" tabs |
| `evaluate.py` | Leave-one-out hit rate @10 for each method |
| `test_bookbot.py` | 25 test messages, including malformed input |
| `BookBot_Colab.ipynb` | Runs everything in Google Colab |
| `requirements.txt` | Python packages |

## Run
```
pip install -r requirements.txt
python test_bookbot.py     # tests
python evaluate.py         # accuracy comparison (~1 minute)
python chatbot.py          # chat in the terminal
python app.py              # GUI (prints a link)
```
Or open `BookBot_Colab.ipynb` in Google Colab and choose **Runtime → Run all**.

## Results (995 test readers, hit rate @10)
| Method | Hit rate |
|---|---|
| Random guessing | 0.1% |
| Popularity only | 3.3% |
| Content-based only | 5.8% |
| Collaborative only | 5.0% |
| Hybrid 50/50 | 7.3% |
| **Tuned hybrid (BookBot)** | **9.5%** |
