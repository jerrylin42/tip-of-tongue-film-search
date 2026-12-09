"""
app.py  --  the web interface (Gradio) for the tip-of-the-tongue film search.

SUMMARY
  A one-page app: type a messy description of a film you half remember, press Search, and get the 20 most likely
  films with a link to each Wikipedia article and how long the search took.
  This file only builds the page. All the searching is done by SearchEngine (search.py, in this folder), which is
  created once when the app starts and then reused for every search.

  How Gradio works: you describe the page with components (text box, button, table), write an ordinary Python
  function (run_search below) and wire them together: "when the button is clicked, call this function with the
  text box's contents and show what it returns in the table".
  The look (the gradient title bar, the centred search box, the spacing) is plain CSS in the CSS string below.

  Run (from the project root, after the setup steps in SETUP.md):   python -m src.app.app
  It prints a local address (usually http://127.0.0.1:7860): open it in a browser.

AI Attribution: Code and syntax from Claude under my specifications and design choices. I reviewed the code and double checked any outputs.
"""
import src.env_guard  # noqa: F401  (must come before torch/transformers)

import gradio as gr

from src.app.search import SearchEngine

# clickable examples under the search box, so a first-time user can try it without thinking of a film
EXAMPLES = [
    "Old black and white movie where a man realizes the people around him have been replaced by emotionless copies",
    "A kid gets left home alone over Christmas and sets traps for two burglars",
    "Movie where a shark terrorizes a beach town and the mayor refuses to close the beaches",
]

# The look of the page. The title font is loaded from Google Fonts; without internet the page falls back to Georgia.
CSS = """
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&display=swap');

/* let the title bar run edge to edge */
.gradio-container, .gradio-container .main { padding: 0 !important; max-width: none !important; }

/* the title bar: a colour on the left that fades out to nothing on the right */
#banner, #banner > * { padding: 0 !important; margin: 0 !important; border: none !important;
                       border-radius: 0 !important; background: transparent !important; box-shadow: none !important; }
#banner .bar {
    background: linear-gradient(90deg, #4338ca 0%, #6366f1 30%, rgba(99, 102, 241, 0) 100%);
    padding: 30px 56px;
}
#banner h1 {
    font-family: 'DM Serif Display', Georgia, serif;
    font-weight: 400; font-size: 2.5rem; letter-spacing: 0.01em;
    color: #ffffff; margin: 0;
}

/* everything below the bar sits in one centred column with lots of space around it */
#page { max-width: 1000px; margin: 0 auto; padding: 0 24px 100px; }
#search-area { max-width: 680px; margin: 110px auto 0; gap: 26px; }

/* the search box: one soft border, no double frame */
#box, #box > * { border: none !important; background: transparent !important; box-shadow: none !important; padding: 0 !important; }
#box textarea { font-size: 1.1rem; line-height: 1.6; padding: 18px 20px; border-radius: 12px;
                border: 1px solid #d4d4e8; box-shadow: 0 2px 14px rgba(67, 56, 202, 0.07); }
#box textarea:focus { border-color: #6366f1; box-shadow: 0 2px 18px rgba(99, 102, 241, 0.18); }

/* the button matches the title bar */
#go { max-width: 200px; margin: 0 auto; background: #4338ca !important; border: none !important; color: #fff !important; }
#go:hover { background: #4f46e5 !important; }

#status { text-align: center; opacity: 0.6; font-size: 0.9rem; }
#results { margin-top: 40px; }
#examples { max-width: 680px; margin: 60px auto 0; }
#results * { font-family: inherit !important; }
"""


def build_ui(engine):
    def run_search(description):
        """Called when the button is clicked. Returns (the results table, the status line)."""
        description = (description or "").strip()
        if not description:
            return gr.Dataframe(visible=False), "Type a description of the film first."
        results, seconds = engine.search(description)
        # each film's title becomes a clickable link to its Wikipedia article (Markdown link)
        rows = [[r["rank"], f"[{r['title']}]({r['url']})", r["year"], r["snippet"]] for r in results]
        return gr.Dataframe(value=rows, visible=True), f"Searched {engine.n_films:,} films in {seconds:.2f} s"

    with gr.Blocks(title="Tip of the Tongue", fill_width=True) as demo:
        gr.HTML('<div class="bar"><h1>Tip of the Tongue</h1></div>', elem_id="banner")
        with gr.Column(elem_id="page"):
            with gr.Column(elem_id="search-area"):
                box = gr.Textbox(show_label=False, lines=5, elem_id="box",
                                 placeholder="Describe the film you can't quite remember...")
                button = gr.Button("Search", variant="primary", elem_id="go")
                status = gr.Markdown(elem_id="status")
            # hidden until the first search, so the page starts out empty and uncluttered
            table = gr.Dataframe(headers=["#", "Film", "Year", "Start of the plot"],
                                 datatype=["number", "markdown", "str", "str"], wrap=True, interactive=False,
                                 column_widths=["6%", "26%", "8%", "60%"], max_height=2400, visible=False,
                                 elem_id="results")
            # examples sit below the results so the list is visible without scrolling past them
            with gr.Column(elem_id="examples"):
                gr.Examples(examples=[[e] for e in EXAMPLES], inputs=box, label="Or try one of these")
        # the wiring: button click -> run_search(box contents) -> fills the table and the status line
        button.click(run_search, inputs=box, outputs=[table, status])
    return demo


def main():
    engine = SearchEngine()          # loads everything once (takes a little while), then stays in memory
    build_ui(engine).launch(css=CSS, footer_links=[])


if __name__ == "__main__":
    main()
