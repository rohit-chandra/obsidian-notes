- Once we have collected or procured data to train LLM, we need to filter and clean the data by running it through a preprocessing pipeline. Data preprocessing is the most unglamorous and underappreciated part of the LLM training pipeline, yet perhaps the most important. Based on my experience, spending more effort and resources during this phase can lead to significant downstream performance gains.

 ![pasted image 20260816102735](attachments/pasted-image-20260816102735.png)
Fig: Data collection and preprocessing pipeline

## Data Filtering and Cleaning 
- **Raw HTML pre-training (HTLM)**: instead of stripping tags, some work (Aghajanyan et al.) pre-trains directly on *minified* HTML (CSS/iframes/headers/footers/forms removed), keeping tags like `<title>`/`<class>` as free metadata → boosts summarization. Not widely adopted yet. Meta built a custom HTML parser for Llama 3 and kept image `alt` text (useful for math content).
- **Boilerplate removal**: keep lines ending in punctuation; enforce min word/sentence thresholds; drop "lorem ipsum" and similar filler.
- **Non-English removal**: Libraries like langdetect/langid/fasttext/pycld2 (e.g., C4 keeps text with >0.99 English probability); also catches junk/artifact text as a side effect. Struggles with code-switched (multi-language) text.
- **Search engine optimization (SEO) for spam removal**: filter documents with repeated character sequences or a low ratio of closed-class (function) words like “of,” “at,” “the,” and “is.”
- **Pornographic/abusive text removal**: filter via bad-word keyword lists (e.g., "List of Dirty, Naughty, Obscene or Otherwise Bad Words").
- **Bottom line**: cleaning is heuristic-heavy, unglamorous, but high-leverage for downstream model quality.