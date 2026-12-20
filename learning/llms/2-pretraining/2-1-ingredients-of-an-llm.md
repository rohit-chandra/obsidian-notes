
**==Pre-training data: What’s it trained on?==**
-  _high-quality_ data is fed to the model.

**==Vocabulary and tokenizer: What’s it trained over?==**
- To build a model over a language, we first have to determine the vocabulary of the language we are modeling and rules to break down a stream of text into the right vocabulary units, referred to as tokenization.  Linguistically, humans process language in terms of meaning-bearing words and sentences. Language models process language in terms of tokens.

**==Learning objective: What is it being trained to do?==**
- By pre-training a language model, we aim to imbue the language model with general skills in syntax, semantics, reasoning, and so on, that hopefully will enable it to reliably solve any task you throw at it, even if it was not specifically trained on the task. Therefore the training objectives should be sufficiently general to capture all these skills.

**==Architecture: What’s its internal structure?==**
- The architecture of a model refers to the components of a model, how they connect and interact with each other, and how they process input. Each architecture has its own inductive bias, a set of assumptions made about the data and tasks it will be used for, biasing the model toward certain types of solutions.


![pasted image 20260815120732](attachments/pasted-image-20260815120732.png)
Fig. How all the ingredients come together to make an LLM


Once you train the with pretraining dataset you get a base model. Model providers have been augmenting the base model by fine-tuning it on much smaller datasets to steer them toward being more aligned with human needs and preferences. Some popular tuning modes are:
- ==**Supervised instruction fine-tuning (SFT)==,** so that the model is better at following human instructions
- ==**Reinforcement learning by human feedback (RLHF)**==, so that the model is better aligned with human preferences
- ==**Domain-adaptive or task-adaptive continued pre-training**,== so that the model is better attuned to specific domains and tasks

Based on the specific augmentation carried out, the resulting models are called _instruct models_, _chat models_, and so on.

![pasted image 20260815121107|454](attachments/pasted-image-20260815121107.png)
Fig. The relationship between base models and their derivatives


# # LLM Pre-Training Challenges

- Very technically challenging task and requires a lot of computational resources and exceptional technical skills
- Read the references 2 - 5


# Resources: 
1. [Designing Large Language Model Applications Book - Suhas Pai](https://learning.oreilly.com/library/view/designing-large-language/9781098150495/)
2. [Open Pretrained Transformers - Susan Zhang | Stanford MLSys #77](https://www.youtube.com/watch?v=p9IxoSkvZ-M)
3. [The Technology Behind BLOOM Training](https://huggingface.co/blog/bloom-megatron-deepspeed)
4. [Training a 70B model from scratch: open-source tools, evaluation datasets, and learnings](https://imbue.com/blog/70b-intro)
5. [GPT-4 Technical Report](https://arxiv.org/pdf/2303.08774)
6. 