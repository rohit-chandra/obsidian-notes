3 major factors that dictate how a tokenizer breaks down an input prompt.

1. at model design time, the creator of the model chooses a tokenization method. Popular methods include byte pair encoding (BPE) (widely used by GPT models) and WordPiece (used by BERT). These methods are similar in that they aim to optimize an efficient set of tokens to represent a text dataset, but they arrive at it in different ways.
2.  after choosing the method, we need to make a number of tokenizer design choices like vocabulary size and what special tokens to use.
3.  the tokenizer needs to be trained on a specific dataset to establish the best vocabulary it can use to represent that dataset. Even if we set the same methods and parameters, a tokenizer trained on an English text dataset will be different from another trained on a code dataset or a multilingual text dataset.


Fig. Tokenizers are also used to process the output of the model by converting the output token ID into the word or token associated with that ID.
![pasted image 20260815115415](attachments/pasted-image-20260815115415.png)

